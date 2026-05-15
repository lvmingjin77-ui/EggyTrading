from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from math import sqrt
from statistics import mean, pstdev
from typing import Dict, List, Mapping
from uuid import uuid4

from ..repositories.experiments import ExperimentRepository
from ..repositories.market_data import MarketDataRepository
from ..providers.local_research_cache_provider import LocalResearchCacheProvider
from ..schemas import (
    AgentDecisionRecord,
    BacktestRequest,
    BacktestResponse,
    DailyBar,
    EquityPoint,
    EventTag,
    InstrumentRecord,
    MarketContextSnapshot,
    MarketId,
    MetricSnapshot,
    OverlayBenchmarkComparison,
    PositionSnapshot,
    RebalanceExecutionRecord,
    RiskOverlayRecord,
    TradeRecord,
)
from .analytics import build_risk_report, build_robustness_report
from ..strategies.runtime import SignalContext, build_candidate_signals
from .decision_agent import DecisionAgentService
from .event_engine import EventEngine
from .market_context import MarketContextService
from .risk_engine import PortfolioRiskEngine
from .research_agent import ResearchAgentService


@dataclass
class Position:
    quantity: int = 0
    sellable_quantity: int = 0
    average_cost: float = 0.0


class BacktestService:
    DEFAULT_WARMUP_CALENDAR_DAYS = 180

    def __init__(
        self,
        market_data_repository: MarketDataRepository,
        experiment_repository: ExperimentRepository,
        research_agent_service: ResearchAgentService,
        decision_agent_service: DecisionAgentService,
        market_context_service: MarketContextService,
        portfolio_risk_engine: PortfolioRiskEngine,
        event_engine: EventEngine,
        local_research_cache_provider: LocalResearchCacheProvider | None = None,
    ) -> None:
        self.market_data_repository = market_data_repository
        self.experiment_repository = experiment_repository
        self.research_agent_service = research_agent_service
        self.decision_agent_service = decision_agent_service
        self.market_context_service = market_context_service
        self.portfolio_risk_engine = portfolio_risk_engine
        self.event_engine = event_engine
        self.local_research_cache_provider = local_research_cache_provider

    def run(self, request: BacktestRequest) -> BacktestResponse:
        load_start_date = self._bundle_load_start_date(request.start_date)
        dataset_bundle = self.market_data_repository.load_dataset_bundle(
            dataset_id=request.dataset_id,
            start_date=load_start_date,
            end_date=request.end_date,
        )
        dataset_bundle = self._augment_bundle_with_local_cache(dataset_bundle)
        response = self._run_on_bundle(request, dataset_bundle, shadow_mode=False)
        if request.enable_agent_overlay:
            baseline_request = request.model_copy(
                update={
                    "enable_agent_overlay": False,
                    "experiment_name": f"{request.experiment_name or request.strategy_id.value}-rule-baseline",
                }
            )
            baseline_response = self._run_on_bundle(baseline_request, dataset_bundle, shadow_mode=True)
            overlay_benchmark = self._build_overlay_benchmark(
                strategy_metrics=response.metrics,
                baseline_metrics=baseline_response.metrics,
            )
            response = response.model_copy(
                update={
                    "overlay_benchmark": overlay_benchmark,
                    "notes": [
                        *response.notes,
                        "第七阶段已附加规则基线对照，可直接评估 agent overlay 是否提升收益或降低风险。",
                        "第八阶段已补充停复牌、分红、业绩预告和披露计划等结构化数据，可继续向公告全文和政策事件扩展。",
                    ],
                }
            )
        self.experiment_repository.save_experiment(response)
        return response

    def _run_on_bundle(self, request: BacktestRequest, bundle, *, shadow_mode: bool) -> BacktestResponse:
        dates = bundle.trade_dates
        history = bundle.price_history
        benchmark_history = bundle.benchmark_history
        if not dates:
            raise ValueError(f"数据集 {request.dataset_id} 在指定区间没有交易日。")
        if not benchmark_history:
            raise ValueError(f"数据集 {request.dataset_id} 缺少基准指数行情。")

        symbol_prefix_lengths = self._build_symbol_prefix_lengths(dates, history)
        common_symbols = [symbol for symbol, length in symbol_prefix_lengths.items() if length > 0]
        if not common_symbols:
            raise ValueError("当前数据集没有可用于日频回测的股票序列。")

        active_start_index = 0
        if request.start_date is not None:
            active_indices = [index for index, trade_date in enumerate(dates) if trade_date >= request.start_date]
            if not active_indices:
                raise ValueError("指定回测起始日之后没有可用交易日。")
            active_start_index = active_indices[0]

        cash = request.initial_capital
        positions: Dict[str, Position] = {symbol: Position() for symbol in common_symbols}
        trades: List[TradeRecord] = []
        equity_curve: List[EquityPoint] = []
        notes = self._build_notes(request=request, shadow_mode=shadow_mode)
        if self.local_research_cache_provider and self.local_research_cache_provider.enabled:
            notes.append("已接入 hetero_trade_mas 本地研究缓存：fred macro、个股 news、SEC 事件和 insider flow。")

        benchmark_start = benchmark_history[active_start_index].close
        daily_returns: List[float] = []
        trade_profits: List[float] = []
        last_equity = request.initial_capital
        position_counts: List[int] = []
        peak_position_weight = 0.0
        liquidity_filtered_signals = 0
        listing_filtered_signals = 0
        limit_blocked_buys = 0
        limit_blocked_sells = 0
        one_price_blocked_buys = 0
        one_price_blocked_sells = 0
        weight_capped_orders = 0
        stock_pool_filtered_signals = 0
        liquidity_capped_buys = 0
        liquidity_capped_sells = 0
        forced_exit_count = 0
        event_blocked_buys = 0
        active_targets: List[str] = []
        active_target_weights: Dict[str, float] = {}
        agent_decisions: List[AgentDecisionRecord] = []
        market_contexts: List[MarketContextSnapshot] = []
        risk_overlays: List[RiskOverlayRecord] = []
        rebalance_executions: List[RebalanceExecutionRecord] = []
        event_tags: List[EventTag] = []
        trader_memory: Dict[str, object] = {}
        recent_experiments = self.experiment_repository.list_experiments(limit=5)

        for index, trade_date in enumerate(dates):
            if index < active_start_index:
                continue
            for position in positions.values():
                position.sellable_quantity = position.quantity

            cash_state = {"cash": cash}
            forced_exit_count += self._force_terminal_exits(
                execution_index=index,
                trade_date=trade_date,
                positions=positions,
                history=history,
                symbol_prefix_lengths=symbol_prefix_lengths,
                trades=trades,
                trade_profits=trade_profits,
                request=request,
                cash_ref=cash_state,
            )
            cash = cash_state["cash"]

            guard_exits = self._enforce_holding_guard(
                execution_index=index,
                trade_date=trade_date,
                positions=positions,
                history=history,
                symbol_prefix_lengths=symbol_prefix_lengths,
                trades=trades,
                trade_profits=trade_profits,
                request=request,
                cash_ref=cash_state,
                agent_decisions=agent_decisions,
                active_target_weights=active_target_weights,
            )
            if guard_exits:
                forced_exit_count += guard_exits
                for symbol in list(active_target_weights.keys()):
                    if positions.get(symbol) and positions[symbol].quantity == 0:
                        active_target_weights.pop(symbol, None)
                        if symbol in active_targets:
                            active_targets = [item for item in active_targets if item != symbol]
            cash = cash_state["cash"]

            decision_index = self._decision_index_for_execution(index)
            decision_trade_date = (
                dates[decision_index]
                if decision_index is not None and 0 <= decision_index < len(dates)
                else None
            )
            is_rebalance_day = self._should_rebalance_on_execution(index, request)
            targets = active_targets
            target_weights = active_target_weights
            blocked_symbols: Dict[str, str] = {}
            candidate_ineligible_reasons: Dict[str, str] = {}
            intended_target_weights: Dict[str, float] = dict(active_target_weights)
            feasible_target_weights: Dict[str, float] = dict(active_target_weights)
            if is_rebalance_day and decision_index is not None and decision_trade_date is not None:
                decision_symbols = [
                    symbol
                    for symbol in common_symbols
                    if self._has_tradable_bar(symbol, decision_index, symbol_prefix_lengths, history)
                ]
                if not decision_symbols:
                    active_targets = []
                    active_target_weights = {}
                    targets = active_targets
                    target_weights = active_target_weights
                    continue
                signal_result = build_candidate_signals(
                    request.strategy_id,
                    SignalContext(
                        history=history,
                        daily_basic_history=bundle.daily_basic_history,
                        financial_history=bundle.financial_history,
                        instruments=bundle.instruments,
                        current_index=decision_index,
                        symbols=decision_symbols,
                        candidate_limit=self._candidate_limit_for_rebalance(request),
                        max_positions=request.max_positions,
                        parameters=request.parameters,
                        symbol_whitelist=request.symbol_whitelist,
                        market_whitelist=request.market_whitelist,
                        industry_whitelist=request.industry_whitelist,
                        industry_blacklist=request.industry_blacklist,
                    ),
                )
                candidate_signals = signal_result.candidate_signals
                pool_stats = signal_result.pool_stats
                candidate_blocked_symbols = self._blocked_symbols_for_rebalance(
                    decision_trade_date=decision_trade_date,
                    execution_trade_date=trade_date,
                    bundle=bundle,
                    candidate_symbols=[item.symbol for item in candidate_signals],
                )
                candidate_signals, candidate_ineligible_reasons = self._filter_entry_eligible_candidates(
                    request=request,
                    bundle=bundle,
                    history=history,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                    candidate_signals=candidate_signals,
                    positions=positions,
                    decision_index=decision_index,
                    execution_index=index,
                    blocked_symbols=candidate_blocked_symbols,
                )
                market_context = self.market_context_service.build_snapshot(
                    trade_date=decision_trade_date,
                    current_index=decision_index,
                    benchmark_history=benchmark_history,
                    universe_symbols=decision_symbols,
                    price_history=history,
                    daily_basic_history=bundle.daily_basic_history,
                    candidate_signals=candidate_signals,
                )
                market_contexts.append(market_context)
                candidate_signals, candidate_event_tags = self.event_engine.enrich_candidate_signals(
                    trade_date=decision_trade_date,
                    candidate_signals=candidate_signals,
                    daily_basic_history=bundle.daily_basic_history,
                    financial_history=bundle.financial_history,
                    event_history=bundle.event_history,
                    market_context=market_context,
                    enable_sentiment_scoring=request.enable_event_sentiment_scoring,
                )
                event_tags.extend(candidate_event_tags)
                current_positions = self._build_live_positions(
                    positions,
                    history,
                    decision_index,
                    cash,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                )
                candidate_signals = self._expand_decision_candidates(
                    request=request,
                    candidate_signals=candidate_signals,
                    current_positions=current_positions,
                    bundle=bundle,
                    history=history,
                    decision_index=decision_index,
                )
                blocked_symbols = dict(candidate_blocked_symbols)
                analysis_context = self._build_agent_analysis_context(
                    trade_date=decision_trade_date,
                    current_index=decision_index,
                    bundle=bundle,
                    market_context=market_context,
                    candidate_signals=candidate_signals[: request.agent_max_candidates],
                    portfolio_state=self._build_agent_portfolio_state(
                        positions=positions,
                        history=history,
                        bundle=bundle,
                        index=decision_index,
                        cash=cash,
                        current_positions=current_positions,
                        candidate_symbols=[item.symbol for item in candidate_signals[: request.agent_max_candidates]],
                        symbol_prefix_lengths=symbol_prefix_lengths,
                    ),
                    execution_context={
                        "blocked_new_entries": blocked_symbols,
                        "candidate_count": len(candidate_signals[: request.agent_max_candidates]),
                        "max_position_weight": request.max_position_weight,
                        "max_gross_exposure": request.max_gross_exposure,
                        "min_turnover": request.min_turnover,
                        "trader_memory": trader_memory,
                        "_request": request,
                    },
                )
                decision = self.decision_agent_service.decide(
                    trade_date=decision_trade_date,
                    request=request,
                    market_context=market_context,
                    candidate_signals=candidate_signals,
                    recent_experiments=recent_experiments,
                    analysis_context=analysis_context,
                )
                agent_decisions.append(decision)
                if decision.trader_memory:
                    trader_memory = decision.trader_memory.model_dump(mode="json")
                intended_target_weights = dict(decision.target_weights)
                blocked_symbols = self._blocked_symbols_for_rebalance(
                    decision_trade_date=decision_trade_date,
                    execution_trade_date=trade_date,
                    bundle=bundle,
                    candidate_symbols=decision.target_weights.keys(),
                )
                allocator_budgeted = decision.target_weight_source in {"multi_agent_brain", "agent_brain_v2"}
                regime_label_for_risk = (
                    None
                    if allocator_budgeted
                    else decision.regime_label if request.enable_regime_risk_control else None
                )
                cash_bias_for_risk = (
                    None
                    if allocator_budgeted
                    else decision.cash_bias if request.enable_regime_risk_control else None
                )
                risk_overlay = self.portfolio_risk_engine.apply_overlay(
                    trade_date=decision_trade_date,
                    requested_weights=decision.target_weights,
                    instruments=bundle.instruments,
                    current_positions=current_positions,
                    max_gross_exposure=request.max_gross_exposure,
                    max_industry_weight=request.max_industry_weight,
                    max_estimated_turnover_ratio=request.max_estimated_turnover_ratio,
                    max_single_position_weight=request.max_position_weight,
                    disallowed_symbols=blocked_symbols,
                    regime_label=regime_label_for_risk,
                    cash_bias=cash_bias_for_risk,
                )
                risk_overlays.append(risk_overlay)
                targets = risk_overlay.selected_symbols
                target_weights = risk_overlay.adjusted_weights
                feasible_target_weights = dict(risk_overlay.adjusted_weights)
                active_targets = targets
                active_target_weights = target_weights
                event_blocked_buys += len(blocked_symbols)
                liquidity_filtered_signals += sum(
                    1 for reason in candidate_ineligible_reasons.values() if reason == "liquidity"
                )
                listing_filtered_signals += sum(
                    1 for reason in candidate_ineligible_reasons.values() if reason == "listing"
                )
                stock_pool_filtered_signals += (
                    pool_stats.symbol_filtered
                    + pool_stats.market_filtered
                    + pool_stats.industry_whitelist_filtered
                    + pool_stats.industry_blacklist_filtered
                    + pool_stats.invalid_bar_filtered
                )
            pre_trade_positions = self._build_live_positions(
                positions,
                history,
                index,
                cash,
                symbol_prefix_lengths=symbol_prefix_lengths,
            )
            pre_trade_weights = {item.symbol: item.weight for item in pre_trade_positions}
            eligible_targets: List[str] = []
            ineligible_targets: List[str] = []
            ineligible_reasons: Dict[str, str] = {}
            normalized_weight_map: Dict[str, float] = {}
            post_trade_positions = pre_trade_positions
            if is_rebalance_day:
                for symbol in targets:
                    ineligible_reason = self._entry_ineligibility_reason(
                        request=request,
                        bundle=bundle,
                        history=history,
                        symbol_prefix_lengths=symbol_prefix_lengths,
                        symbol=symbol,
                        positions=positions,
                        decision_index=decision_index,
                        execution_index=index,
                        blocked_symbols=blocked_symbols,
                    )
                    if ineligible_reason == "no_bar":
                        ineligible_targets.append(symbol)
                        ineligible_reasons[symbol] = ineligible_reason
                        continue
                    if ineligible_reason == "blocked":
                        ineligible_targets.append(symbol)
                        ineligible_reasons[symbol] = ineligible_reason
                        continue
                    if ineligible_reason == "listing":
                        listing_filtered_signals += 1
                        ineligible_targets.append(symbol)
                        ineligible_reasons[symbol] = ineligible_reason
                        continue
                    if ineligible_reason == "liquidity":
                        liquidity_filtered_signals += 1
                        ineligible_targets.append(symbol)
                        ineligible_reasons[symbol] = ineligible_reason
                        continue
                    if ineligible_reason is not None:
                        ineligible_targets.append(symbol)
                        ineligible_reasons[symbol] = ineligible_reason
                        continue
                    eligible_targets.append(symbol)

                normalized_weight_map = self._normalize_target_weights(eligible_targets, target_weights)
                current_equity_base = cash + sum(
                    positions[symbol].quantity * history[symbol][index].open
                    for symbol in common_symbols
                    if positions[symbol].quantity != 0
                    and self._has_tradable_bar(symbol, index, symbol_prefix_lengths, history)
                )
                desired_quantities = self._desired_quantities_for_targets(
                    eligible_targets=eligible_targets,
                    normalized_target_weights=normalized_weight_map,
                    positions=positions,
                    history=history,
                    index=index,
                    current_equity_base=current_equity_base,
                )
                liquidity_capped_sells, limit_blocked_sells, one_price_blocked_sells, cash = self._execute_rebalance_sells(
                    trade_date=trade_date,
                    request=request,
                    bundle=bundle,
                    positions=positions,
                    history=history,
                    index=index,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                    desired_quantities=desired_quantities,
                    cash=cash,
                    trades=trades,
                    trade_profits=trade_profits,
                    liquidity_capped_sells=liquidity_capped_sells,
                    limit_blocked_sells=limit_blocked_sells,
                    one_price_blocked_sells=one_price_blocked_sells,
                )
                liquidity_capped_buys, limit_blocked_buys, one_price_blocked_buys, weight_capped_orders, cash = self._execute_rebalance_buys(
                    trade_date=trade_date,
                    request=request,
                    bundle=bundle,
                    positions=positions,
                    history=history,
                    index=index,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                    desired_quantities=desired_quantities,
                    cash=cash,
                    trades=trades,
                    liquidity_capped_buys=liquidity_capped_buys,
                    limit_blocked_buys=limit_blocked_buys,
                    one_price_blocked_buys=one_price_blocked_buys,
                    weight_capped_orders=weight_capped_orders,
                )
                post_trade_positions = self._build_live_positions(
                    positions,
                    history,
                    index,
                    cash,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                )
            if is_rebalance_day and decision_index is not None and decision_trade_date is not None:
                rebalance_executions.append(
                    RebalanceExecutionRecord(
                        decision_date=decision_trade_date,
                        execution_date=trade_date,
                        pre_trade_weights={symbol: round(weight, 4) for symbol, weight in pre_trade_weights.items()},
                        intended_target_weights={
                            symbol: round(weight, 4) for symbol, weight in intended_target_weights.items()
                        },
                        feasible_target_weights={
                            symbol: round(weight, 4) for symbol, weight in feasible_target_weights.items()
                        },
                        eligible_target_weights={
                            symbol: round(weight, 4) for symbol, weight in normalized_weight_map.items()
                        },
                        executed_target_weights={item.symbol: round(item.weight, 4) for item in post_trade_positions},
                        blocked_symbols=sorted(set(blocked_symbols.keys())),
                        ineligible_symbols=sorted(set(ineligible_targets)),
                        ineligible_reasons=dict(sorted(ineligible_reasons.items())),
                        candidate_ineligible_reasons=dict(sorted(candidate_ineligible_reasons.items())),
                        notes=[
                            *(agent_decisions[-1].constructor_notes if agent_decisions else []),
                            *(risk_overlays[-1].notes if risk_overlays else []),
                        ],
                    )
                )

            market_value = sum(
                position.quantity * history[symbol][index].close
                for symbol, position in positions.items()
                if position.quantity != 0 and self._has_tradable_bar(symbol, index, symbol_prefix_lengths, history)
            )
            equity = cash + market_value
            live_weights = [
                abs(position.quantity * history[symbol][index].close) / equity
                for symbol, position in positions.items()
                if equity > 0
                and position.quantity != 0
                and self._has_tradable_bar(symbol, index, symbol_prefix_lengths, history)
            ]
            peak_position_weight = max(peak_position_weight, max(live_weights, default=0.0))
            position_counts.append(sum(1 for position in positions.values() if position.quantity != 0))
            if last_equity > 0:
                daily_returns.append(equity / last_equity - 1)
            last_equity = equity

            benchmark_equity = request.initial_capital * (benchmark_history[index].close / benchmark_start)
            peak = max([point.equity for point in equity_curve], default=equity)
            drawdown = equity / peak - 1 if peak else 0.0
            equity_curve.append(
                EquityPoint(
                    trade_date=trade_date,
                    equity=round(equity, 2),
                    benchmark_equity=round(benchmark_equity, 2),
                    drawdown=round(drawdown, 6),
                )
            )

        if liquidity_capped_buys:
            notes.append(f"研究级流动性约束触发了 {liquidity_capped_buys} 次买入缩量。")
        if liquidity_capped_sells:
            notes.append(f"研究级流动性约束触发了 {liquidity_capped_sells} 次卖出缩量。")
        if forced_exit_count:
            notes.append(f"共有 {forced_exit_count} 个仓位在失去连续行情后被按保守终止价强制退出。")
        if event_blocked_buys:
            notes.append(f"共有 {event_blocked_buys} 个候选在事件黑名单窗口内被禁止新开仓。")

        latest_positions = self._build_latest_positions(
            positions,
            history,
            len(dates) - 1,
            equity_curve[-1].equity,
            symbol_prefix_lengths=symbol_prefix_lengths,
            instruments=bundle.instruments,
        )
        metrics = self._compute_metrics(
            request=request,
            equity_curve=equity_curve,
            daily_returns=daily_returns,
            benchmark_curve=[point.benchmark_equity for point in equity_curve],
            trades=trades,
            trade_profits=trade_profits,
        )
        risk_report = build_risk_report(
            equity_curve=equity_curve,
            trades=trades,
            position_counts=position_counts,
            peak_position_weight=peak_position_weight,
            liquidity_filtered_signals=liquidity_filtered_signals + stock_pool_filtered_signals,
            listing_filtered_signals=listing_filtered_signals,
            limit_blocked_buys=limit_blocked_buys,
            limit_blocked_sells=limit_blocked_sells,
            one_price_blocked_buys=one_price_blocked_buys,
            one_price_blocked_sells=one_price_blocked_sells,
            weight_capped_orders=weight_capped_orders,
        )
        robustness_report = build_robustness_report(equity_curve)
        agent_insight = self.research_agent_service.analyze_backtest(
            request=request,
            metrics=metrics,
            risk_report=risk_report,
            robustness_report=robustness_report,
            latest_positions=latest_positions,
            notes=notes,
        )
        return BacktestResponse(
            experiment_id=f"exp_{uuid4().hex[:12]}",
            request=request,
            metrics=metrics,
            risk_report=risk_report,
            robustness_report=robustness_report,
            agent_insight=agent_insight,
            agent_decisions=agent_decisions,
            market_contexts=market_contexts,
            risk_overlays=risk_overlays,
            rebalance_executions=rebalance_executions,
            event_tags=event_tags,
            overlay_benchmark=None,
            equity_curve=equity_curve,
            trades=trades,
            latest_positions=latest_positions,
            notes=notes,
        )

    def _decision_index_for_execution(self, execution_index: int) -> int | None:
        return execution_index

    def _eligibility_index_for_execution(self, execution_index: int) -> int | None:
        return execution_index

    def _should_rebalance_on_execution(self, execution_index: int, request: BacktestRequest) -> bool:
        decision_index = self._decision_index_for_execution(execution_index)
        if decision_index is None:
            return False
        return decision_index == 0 or decision_index % request.rebalance_interval == 0

    def _build_symbol_prefix_lengths(
        self,
        dates: List[date],
        history: Dict[str, List[DailyBar]],
    ) -> Dict[str, int]:
        lengths: Dict[str, int] = {}
        for symbol, bars in history.items():
            is_full_series = len(bars) == len(dates) and all(
                idx < len(dates) and bar.trade_date == dates[idx] for idx, bar in enumerate(bars)
            )
            lengths[symbol] = len(dates) if is_full_series else 0
        return lengths

    def _has_tradable_bar(
        self,
        symbol: str,
        index: int | None,
        symbol_prefix_lengths: Mapping[str, int],
        history: Dict[str, List[DailyBar]],
    ) -> bool:
        if index is None or index < 0:
            return False
        prefix_length = symbol_prefix_lengths.get(symbol, 0)
        return prefix_length > index and len(history.get(symbol, [])) > index

    def _bar_for_index_or_latest(
        self,
        *,
        history: Dict[str, List[DailyBar]],
        symbol: str,
        index: int | None,
        symbol_prefix_lengths: Mapping[str, int],
    ) -> DailyBar | None:
        bars = history.get(symbol) or []
        if not bars:
            return None
        prefix_length = symbol_prefix_lengths.get(symbol, 0)
        if prefix_length <= 0:
            return None
        if index is None:
            return bars[min(len(bars) - 1, prefix_length - 1)]
        capped_index = min(index, prefix_length - 1, len(bars) - 1)
        if capped_index < 0:
            return None
        return bars[capped_index]

    def _force_terminal_exits(
        self,
        *,
        execution_index: int,
        trade_date: date,
        positions: Dict[str, Position],
        history: Dict[str, List[DailyBar]],
        symbol_prefix_lengths: Mapping[str, int],
        trades: List[TradeRecord],
        trade_profits: List[float],
        request: BacktestRequest,
        cash_ref: Dict[str, float],
    ) -> int:
        forced_count = 0
        for symbol, position in positions.items():
            if position.quantity <= 0 or self._has_tradable_bar(symbol, execution_index, symbol_prefix_lengths, history):
                continue
            last_bar = self._bar_for_index_or_latest(
                history=history,
                symbol=symbol,
                index=execution_index - 1,
                symbol_prefix_lengths=symbol_prefix_lengths,
            )
            if last_bar is None:
                continue
            trade_price = self._terminal_exit_price(last_bar)
            if trade_price <= 0:
                continue
            sell_qty = position.quantity
            notional = sell_qty * trade_price
            commission = notional * request.commission_rate
            stamp_duty = notional * request.stamp_duty_rate
            realized_profit = (trade_price - position.average_cost) * sell_qty - commission - stamp_duty
            cash_ref["cash"] += notional - commission - stamp_duty
            position.quantity = 0
            position.sellable_quantity = 0
            position.average_cost = 0.0
            trades.append(
                TradeRecord(
                    trade_date=trade_date,
                    symbol=symbol,
                    side="SELL",
                    quantity=sell_qty,
                    price=round(trade_price, 2),
                    notional=round(notional, 2),
                    commission=round(commission, 2),
                    stamp_duty=round(stamp_duty, 2),
                )
            )
            trade_profits.append(realized_profit)
            forced_count += 1
        return forced_count

    def _blocked_symbols_for_rebalance(
        self,
        *,
        decision_trade_date: date,
        execution_trade_date: date,
        bundle,
        candidate_symbols,
    ) -> Dict[str, str]:
        return {}

    def _filter_entry_eligible_candidates(
        self,
        *,
        request: BacktestRequest,
        bundle,
        history: Dict[str, List[DailyBar]],
        symbol_prefix_lengths: Mapping[str, int],
        candidate_signals: List,
        positions: Dict[str, Position],
        decision_index: int,
        execution_index: int,
        blocked_symbols: Dict[str, str],
    ) -> tuple[List, Dict[str, str]]:
        if not self._uses_a_share_execution_filter(request):
            return candidate_signals, {}

        eligible: List = []
        ineligible_reasons: Dict[str, str] = {}
        for signal in candidate_signals:
            reason = self._entry_ineligibility_reason(
                request=request,
                bundle=bundle,
                history=history,
                symbol_prefix_lengths=symbol_prefix_lengths,
                symbol=signal.symbol,
                positions=positions,
                decision_index=decision_index,
                execution_index=execution_index,
                blocked_symbols=blocked_symbols,
            )
            if reason is None:
                eligible.append(signal)
            else:
                ineligible_reasons[signal.symbol] = reason
        return self._assign_executable_baseline_ranks(eligible), ineligible_reasons

    def _assign_executable_baseline_ranks(self, candidate_signals: List):
        ranked = []
        total = max(1, len(candidate_signals))
        for rank, signal in enumerate(candidate_signals, start=1):
            percentile = 1.0 if total == 1 else 1.0 - (rank - 1) / (total - 1)
            ranked.append(
                signal.model_copy(
                    update={
                        "baseline_rank": rank,
                        "baseline_score_percentile": round(max(0.0, min(1.0, percentile)), 4),
                    }
                )
            )
        return ranked

    def _entry_ineligibility_reason(
        self,
        *,
        request: BacktestRequest,
        bundle,
        history: Dict[str, List[DailyBar]],
        symbol_prefix_lengths: Mapping[str, int],
        symbol: str,
        positions: Dict[str, Position],
        decision_index: int,
        execution_index: int,
        blocked_symbols: Dict[str, str],
    ) -> str | None:
        if not self._has_tradable_bar(symbol, execution_index, symbol_prefix_lengths, history):
            return "no_bar"
        if symbol in blocked_symbols:
            return "blocked"

        bar = history[symbol][execution_index]
        if bar.is_suspended or bar.is_st:
            return "tradability"

        position = positions.get(symbol)
        is_incumbent = position is not None and position.quantity != 0
        if is_incumbent:
            return None

        instrument = bundle.instruments.get(symbol)
        if instrument is None:
            return "no_bar"

        eligibility_index = self._eligibility_index_for_execution(execution_index)
        eligibility_trade_date = (
            bundle.trade_dates[eligibility_index]
            if eligibility_index is not None and 0 <= eligibility_index < len(bundle.trade_dates)
            else bundle.trade_dates[execution_index]
        )
        if self._listing_days(instrument.listed_date, eligibility_trade_date) < request.min_listing_days:
            return "listing"

        liquidity_bar = self._bar_for_index_or_latest(
            history=history,
            symbol=symbol,
            index=eligibility_index,
            symbol_prefix_lengths=symbol_prefix_lengths,
        )
        if liquidity_bar is None:
            return "no_bar"
        if liquidity_bar.turnover < request.min_turnover:
            return "liquidity"
        return None

    def _uses_a_share_execution_filter(self, request: BacktestRequest) -> bool:
        market_id = request.market_id if isinstance(request.market_id, MarketId) else MarketId(request.market_id)
        return market_id == MarketId.A_SHARE

    def _enforce_holding_guard(
        self,
        *,
        execution_index: int,
        trade_date: date,
        positions,
        history,
        symbol_prefix_lengths,
        trades,
        trade_profits,
        request: BacktestRequest,
        cash_ref: Dict[str, float],
        agent_decisions,
        active_target_weights: Dict[str, float],
    ) -> int:
        del execution_index, trade_date, positions, history, symbol_prefix_lengths
        del trades, trade_profits, request, cash_ref, agent_decisions, active_target_weights
        return 0

    def _terminal_exit_price(self, bar: DailyBar) -> float:
        return bar.close

    def _max_tradable_notional(self, bar: DailyBar) -> float:
        return float("inf")

    def _max_tradable_quantity(self, *, bar: DailyBar, trade_price: float, desired_quantity: int) -> int:
        if desired_quantity <= 0:
            return 0
        max_notional = self._max_tradable_notional(bar)
        if max_notional == float("inf"):
            return desired_quantity
        capped_quantity = int(max_notional / trade_price) if trade_price > 0 else 0
        if capped_quantity <= 0:
            return 0
        return min(desired_quantity, (capped_quantity // self._lot_size()) * self._lot_size())

    def _execution_market_impact_rate(self, *, bar: DailyBar, notional: float) -> float:
        if notional <= 0 or bar.turnover <= 0:
            return 0.0
        return 0.0

    def _build_agent_analysis_context(
        self,
        *,
        trade_date: date,
        current_index: int,
        bundle,
        market_context: MarketContextSnapshot,
        candidate_signals,
        portfolio_state: Dict[str, object] | None = None,
        execution_context: Dict[str, object] | None = None,
    ) -> Dict[str, object] | None:
        return None

    def _bundle_load_start_date(self, start_date: date | None) -> date | None:
        if start_date is None:
            return None
        return start_date - timedelta(days=self.DEFAULT_WARMUP_CALENDAR_DAYS)

    def _build_overlay_benchmark(
        self,
        *,
        strategy_metrics: MetricSnapshot,
        baseline_metrics: MetricSnapshot,
    ) -> OverlayBenchmarkComparison:
        total_return_delta = strategy_metrics.total_return - baseline_metrics.total_return
        annual_return_delta = strategy_metrics.annual_return - baseline_metrics.annual_return
        max_drawdown_delta = strategy_metrics.max_drawdown - baseline_metrics.max_drawdown
        sharpe_ratio_delta = strategy_metrics.sharpe_ratio - baseline_metrics.sharpe_ratio
        excess_return_delta = strategy_metrics.excess_return - baseline_metrics.excess_return
        trade_count_delta = strategy_metrics.trade_count - baseline_metrics.trade_count

        if total_return_delta > 0 and max_drawdown_delta >= 0:
            summary = "agent overlay 相比规则基线提升了收益，且没有带来更差的最大回撤。"
        elif total_return_delta > 0:
            summary = "agent overlay 提升了收益，但同时伴随更高回撤，需要继续权衡。"
        elif total_return_delta < 0 and max_drawdown_delta < 0:
            summary = "agent overlay 同时削弱了收益并放大了回撤，当前不如规则基线。"
        else:
            summary = "agent overlay 对收益和风险的影响有限，当前更像温和重排而非显著增强。"

        return OverlayBenchmarkComparison(
            baseline_metrics=baseline_metrics,
            total_return_delta=round(total_return_delta, 4),
            annual_return_delta=round(annual_return_delta, 4),
            max_drawdown_delta=round(max_drawdown_delta, 4),
            sharpe_ratio_delta=round(sharpe_ratio_delta, 4),
            excess_return_delta=round(excess_return_delta, 4),
            trade_count_delta=trade_count_delta,
            summary=summary,
        )

    def _build_latest_positions(
        self,
        positions: Dict[str, Position],
        history: Dict[str, List[DailyBar]],
        end_idx: int,
        total_equity: float,
        *,
        symbol_prefix_lengths: Mapping[str, int] | None = None,
        instruments: Mapping[str, InstrumentRecord] | None = None,
    ) -> List[PositionSnapshot]:
        results: List[PositionSnapshot] = []
        for symbol, position in positions.items():
            if position.quantity == 0:
                continue
            if symbol_prefix_lengths is None:
                bar = history[symbol][end_idx]
            else:
                bar = self._bar_for_index_or_latest(
                    history=history,
                    symbol=symbol,
                    index=end_idx,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                )
                if bar is None:
                    continue
            market_value = position.quantity * bar.close
            weight = market_value / total_equity if total_equity else 0.0
            inst = instruments.get(symbol) if instruments else None
            name = (inst.name or "").strip() if inst else ""
            industry = (inst.industry or "").strip() if inst else ""
            results.append(
                PositionSnapshot(
                    trade_date=bar.trade_date,
                    symbol=symbol,
                    name=name,
                    industry=industry,
                    quantity=position.quantity,
                    market_value=round(market_value, 2),
                    weight=round(weight, 4),
                )
            )
        results.sort(key=lambda item: item.market_value, reverse=True)
        return results

    def _build_live_positions(
        self,
        positions: Dict[str, Position],
        history: Dict[str, List[DailyBar]],
        index: int,
        cash: float,
        *,
        symbol_prefix_lengths: Mapping[str, int] | None = None,
    ) -> List[PositionSnapshot]:
        total_equity = cash + sum(
            position.quantity
            * (
                history[symbol][index].close
                if symbol_prefix_lengths is None
                else self._bar_for_index_or_latest(
                    history=history,
                    symbol=symbol,
                    index=index,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                ).close
            )
            for symbol, position in positions.items()
            if position.quantity != 0
            and (
                symbol_prefix_lengths is None
                or self._bar_for_index_or_latest(
                    history=history,
                    symbol=symbol,
                    index=index,
                    symbol_prefix_lengths=symbol_prefix_lengths,
                )
                is not None
            )
        )
        return self._build_latest_positions(
            positions,
            history,
            index,
            total_equity,
            symbol_prefix_lengths=symbol_prefix_lengths,
        )

    def _build_agent_portfolio_state(
        self,
        *,
        positions: Dict[str, Position],
        history: Dict[str, List[DailyBar]],
        bundle,
        index: int,
        cash: float,
        current_positions: List[PositionSnapshot],
        candidate_symbols: List[str],
        symbol_prefix_lengths: Mapping[str, int] | None = None,
    ) -> Dict[str, object]:
        total_equity = cash + sum(item.market_value for item in current_positions)
        candidate_set = set(candidate_symbols)
        position_items: List[Dict[str, object]] = []
        for item in current_positions:
            position = positions[item.symbol]
            bar = self._bar_for_index_or_latest(
                history=history,
                symbol=item.symbol,
                index=index,
                symbol_prefix_lengths=symbol_prefix_lengths,
            )
            if bar is None:
                continue
            unrealized_return = 0.0
            if position.average_cost > 0:
                unrealized_return = bar.close / position.average_cost - 1
            position_items.append(
                {
                    "symbol": item.symbol,
                    "industry": bundle.instruments[item.symbol].industry,
                    "quantity": item.quantity,
                    "weight": item.weight,
                    "market_value": item.market_value,
                    "average_cost": round(position.average_cost, 4),
                    "unrealized_return": round(unrealized_return, 4),
                    "in_candidate_set": item.symbol in candidate_set,
                }
            )
        return {
            "cash": round(cash, 2),
            "cash_weight": round(cash / total_equity, 4) if total_equity > 0 else 1.0,
            "gross_exposure": round(sum(item.weight for item in current_positions), 4),
            "positions": position_items,
        }

    def _normalize_target_weights(
        self,
        eligible_targets: List[str],
        target_weights: Dict[str, float],
    ) -> Dict[str, float]:
        result: Dict[str, float] = {}
        for s in eligible_targets:
            w = target_weights.get(s, 0.0)
            if w > 0:
                result[s] = round(w, 4)
            if w < 0:
                result[s] = round(w, 4)
        return result

    def _candidate_limit_for_rebalance(self, request: BacktestRequest) -> int:
        return max(request.max_positions, request.agent_max_candidates)

    def _expand_decision_candidates(
        self,
        *,
        request: BacktestRequest,
        candidate_signals,
        current_positions: List[PositionSnapshot],
        bundle,
        history: Dict[str, List[DailyBar]],
        decision_index: int,
    ):
        del request
        return candidate_signals

    def _desired_quantities_for_targets(
        self,
        *,
        eligible_targets: List[str],
        normalized_target_weights: Dict[str, float],
        positions: Dict[str, Position],
        history: Dict[str, List[DailyBar]],
        index: int,
        current_equity_base: float,
    ) -> Dict[str, int]:
        desired_quantities: Dict[str, int] = {}
        for symbol in set(eligible_targets) | {item for item, position in positions.items() if position.quantity != 0}:
            if symbol not in history or index >= len(history[symbol]):
                continue
            bar = history[symbol][index]
            target_weight = normalized_target_weights.get(symbol, 0.0)
            if target_weight == 0:
                desired_quantities[symbol] = 0
                continue
            desired_budget = current_equity_base * abs(target_weight)
            raw_qty = int(desired_budget / bar.open) if bar.open > 0 else 0
            rounded_qty = max(0, (raw_qty // self._lot_size()) * self._lot_size())
            desired_quantities[symbol] = rounded_qty if target_weight > 0 else -rounded_qty
        return desired_quantities

    def _execute_rebalance_sells(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        bundle,
        positions: Dict[str, Position],
        history: Dict[str, List[DailyBar]],
        index: int,
        symbol_prefix_lengths: Mapping[str, int],
        desired_quantities: Dict[str, int],
        cash: float,
        trades: List[TradeRecord],
        trade_profits: List[float],
        liquidity_capped_sells: int,
        limit_blocked_sells: int,
        one_price_blocked_sells: int,
    ) -> tuple[int, int, int, float]:
        for symbol, position in positions.items():
            if position.sellable_quantity <= 0:
                continue
            if not self._has_tradable_bar(symbol, index, symbol_prefix_lengths, history):
                continue
            desired_quantity = desired_quantities.get(symbol, 0)
            # 多头卖出只负责把现有 long 减到 max(desired, 0)；
            # 若目标是负仓位，后面的 SHORT 分支再单独开空，避免 SELL 一笔同时平多+开空。
            desired_long_quantity = max(desired_quantity, 0)
            excess_quantity = max(position.sellable_quantity - desired_long_quantity, 0)
            if excess_quantity <= 0:
                continue
            bar = history[symbol][index]
            if bar.is_suspended or bar.is_st:
                continue
            if request.use_one_price_board_guard and self._is_one_price_board(bar):
                one_price_blocked_sells += 1
                continue
            if request.use_limit_price_guard and index > 0 and self._hits_down_limit(
                bar=bar,
                previous_close=history[symbol][index - 1].close,
                symbol=symbol,
                market=bundle.instruments[symbol].market,
            ):
                limit_blocked_sells += 1
                continue
            sell_qty = (excess_quantity // self._lot_size()) * self._lot_size()
            execution_notional = sell_qty * bar.open
            trade_price = bar.open * (
                1 - request.slippage_rate - self._execution_market_impact_rate(bar=bar, notional=execution_notional)
            )
            if trade_price <= 0:
                continue
            sell_qty = min(
                sell_qty,
                self._max_tradable_quantity(bar=bar, trade_price=trade_price, desired_quantity=sell_qty),
            )
            if sell_qty <= 0:
                continue
            if sell_qty < excess_quantity:
                liquidity_capped_sells += 1
            notional = sell_qty * trade_price
            commission = notional * request.commission_rate
            stamp_duty = notional * request.stamp_duty_rate
            realized_profit = (trade_price - position.average_cost) * sell_qty - commission - stamp_duty
            cash += notional - commission - stamp_duty
            position.quantity -= sell_qty
            position.sellable_quantity -= sell_qty
            if position.quantity == 0:
                position.average_cost = 0.0
            trades.append(
                TradeRecord(
                    trade_date=trade_date,
                    symbol=symbol,
                    side="SELL",
                    quantity=sell_qty,
                    price=round(trade_price, 2),
                    notional=round(notional, 2),
                    commission=round(commission, 2),
                    stamp_duty=round(stamp_duty, 2),
                )
            )
            trade_profits.append(realized_profit)

        # --- Cover short positions (buy to close short) ---
        for symbol, position in positions.items():
            if position.quantity >= 0:
                continue  # not a short
            if not self._has_tradable_bar(symbol, index, symbol_prefix_lengths, history):
                continue
            desired_quantity = desired_quantities.get(symbol, 0)
            if desired_quantity <= position.quantity:
                continue  # no cover needed
            bar = history[symbol][index]
            if bar.is_suspended:
                continue
            cover_qty = min(desired_quantity - position.quantity, -position.quantity)  # shares to buy back
            cover_qty = (cover_qty // self._lot_size()) * self._lot_size()
            if cover_qty <= 0:
                continue
            trade_price = bar.open * (1 + request.slippage_rate)
            notional = cover_qty * trade_price
            commission = notional * request.commission_rate
            realized_profit = (position.average_cost - trade_price) * cover_qty - commission
            cash -= notional + commission
            position.quantity += cover_qty
            if position.quantity == 0:
                position.average_cost = 0.0
            trades.append(
                TradeRecord(
                    trade_date=trade_date,
                    symbol=symbol,
                    side="COVER",
                    quantity=cover_qty,
                    price=round(trade_price, 2),
                    notional=round(notional, 2),
                    commission=round(commission, 2),
                    stamp_duty=0.0,
                )
            )
            trade_profits.append(realized_profit)
        return liquidity_capped_sells, limit_blocked_sells, one_price_blocked_sells, cash

    def _execute_rebalance_buys(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        bundle,
        positions: Dict[str, Position],
        history: Dict[str, List[DailyBar]],
        index: int,
        symbol_prefix_lengths: Mapping[str, int],
        desired_quantities: Dict[str, int],
        cash: float,
        trades: List[TradeRecord],
        liquidity_capped_buys: int,
        limit_blocked_buys: int,
        one_price_blocked_buys: int,
        weight_capped_orders: int,
    ) -> tuple[int, int, int, int, float]:
        for symbol, desired_quantity in desired_quantities.items():
            if desired_quantity <= positions[symbol].quantity:
                continue
            if not self._has_tradable_bar(symbol, index, symbol_prefix_lengths, history):
                continue
            bar = history[symbol][index]
            if bar.is_suspended or bar.is_st:
                continue
            if request.use_one_price_board_guard and self._is_one_price_board(bar):
                one_price_blocked_buys += 1
                continue
            if request.use_limit_price_guard and index > 0 and self._hits_up_limit(
                bar=bar,
                previous_close=history[symbol][index - 1].close,
                symbol=symbol,
                market=bundle.instruments[symbol].market,
            ):
                limit_blocked_buys += 1
                continue
            incremental_quantity = desired_quantity - positions[symbol].quantity
            reference_notional = incremental_quantity * bar.open
            trade_price = bar.open * (
                1 + request.slippage_rate + self._execution_market_impact_rate(bar=bar, notional=reference_notional)
            )
            if trade_price <= 0:
                continue
            buy_qty = min(
                incremental_quantity,
                self._max_tradable_quantity(bar=bar, trade_price=trade_price, desired_quantity=incremental_quantity),
            )
            buy_qty = (buy_qty // self._lot_size()) * self._lot_size()
            if buy_qty <= 0:
                continue
            if buy_qty < incremental_quantity:
                liquidity_capped_buys += 1
            notional = buy_qty * trade_price
            commission = notional * request.commission_rate
            total_cost = notional + commission
            if total_cost > cash:
                affordable_qty = int(cash / (trade_price * (1 + request.commission_rate))) if trade_price > 0 else 0
                buy_qty = (affordable_qty // self._lot_size()) * self._lot_size()
                if buy_qty <= 0:
                    continue
                notional = buy_qty * trade_price
                commission = notional * request.commission_rate
                total_cost = notional + commission
                if total_cost > cash:
                    continue
                weight_capped_orders += 1
            cash -= total_cost
            existing_quantity = positions[symbol].quantity
            existing_cost = positions[symbol].average_cost
            positions[symbol].quantity += buy_qty
            if positions[symbol].quantity > 0:
                positions[symbol].average_cost = (
                    ((existing_quantity * existing_cost) + notional) / positions[symbol].quantity
                    if existing_quantity > 0 and existing_cost > 0
                    else trade_price
                )
            trades.append(
                TradeRecord(
                    trade_date=trade_date,
                    symbol=symbol,
                    side="BUY",
                    quantity=buy_qty,
                    price=round(trade_price, 2),
                    notional=round(notional, 2),
                    commission=round(commission, 2),
                    stamp_duty=0.0,
                )
            )

        # --- Open/increase short positions (sell short) ---
        for symbol, desired_quantity in desired_quantities.items():
            if desired_quantity >= 0:
                continue  # only handle short targets here
            if desired_quantity >= positions[symbol].quantity:
                continue  # no new short exposure needed
            if not self._has_tradable_bar(symbol, index, symbol_prefix_lengths, history):
                continue
            bar = history[symbol][index]
            if bar.is_suspended or bar.is_st:
                continue
            short_qty = positions[symbol].quantity - desired_quantity  # positive
            short_qty = (short_qty // self._lot_size()) * self._lot_size()
            if short_qty <= 0:
                continue
            trade_price = bar.open * (1 - request.slippage_rate)
            notional = short_qty * trade_price
            commission = notional * request.commission_rate
            # Short sell: receive cash; track entry price as average_cost
            existing_quantity = positions[symbol].quantity  # 0 or already negative
            existing_cost = positions[symbol].average_cost
            positions[symbol].quantity -= short_qty
            if positions[symbol].quantity < 0:
                new_abs_qty = -positions[symbol].quantity
                prev_abs_qty = -existing_quantity if existing_quantity < 0 else 0
                positions[symbol].average_cost = (
                    ((prev_abs_qty * existing_cost) + notional) / new_abs_qty
                    if prev_abs_qty > 0 and existing_cost > 0
                    else trade_price
                )
            cash += notional - commission
            trades.append(
                TradeRecord(
                    trade_date=trade_date,
                    symbol=symbol,
                    side="SHORT",
                    quantity=short_qty,
                    price=round(trade_price, 2),
                    notional=round(notional, 2),
                    commission=round(commission, 2),
                    stamp_duty=0.0,
                )
            )
        return liquidity_capped_buys, limit_blocked_buys, one_price_blocked_buys, weight_capped_orders, cash

    def _compute_metrics(
        self,
        request: BacktestRequest,
        equity_curve: List[EquityPoint],
        daily_returns: List[float],
        benchmark_curve: List[float],
        trades: List[TradeRecord],
        trade_profits: List[float],
    ) -> MetricSnapshot:
        total_return = equity_curve[-1].equity / request.initial_capital - 1
        total_days = max(len(equity_curve), 1)
        annual_return = (1 + total_return) ** (252 / total_days) - 1
        max_drawdown = min(point.drawdown for point in equity_curve)
        daily_mean = mean(daily_returns) if daily_returns else 0.0
        daily_std = pstdev(daily_returns) if len(daily_returns) > 1 else 0.0
        sharpe_ratio = (daily_mean / daily_std * sqrt(252)) if daily_std else 0.0
        winning_trades = sum(1 for profit in trade_profits if profit > 0)
        win_rate = winning_trades / len(trade_profits) if trade_profits else 0.0
        benchmark_return = benchmark_curve[-1] / benchmark_curve[0] - 1 if len(benchmark_curve) > 1 else 0.0
        excess_return = total_return - benchmark_return
        return MetricSnapshot(
            total_return=round(total_return, 4),
            annual_return=round(annual_return, 4),
            max_drawdown=round(max_drawdown, 4),
            sharpe_ratio=round(sharpe_ratio, 4),
            win_rate=round(win_rate, 4),
            benchmark_return=round(benchmark_return, 4),
            excess_return=round(excess_return, 4),
            trade_count=len(trades),
        )

    def _augment_bundle_with_local_cache(self, bundle):
        provider = self.local_research_cache_provider
        if provider is None or not provider.enabled or not bundle.trade_dates or not bundle.instruments:
            return bundle
        extra_event_history = provider.load_symbol_events(
            symbols=list(bundle.instruments.keys()),
            start_date=bundle.trade_dates[0],
            end_date=bundle.trade_dates[-1],
        )
        if not extra_event_history:
            return bundle
        merged_history = {
            symbol: {event_date: list(records) for event_date, records in history_by_date.items()}
            for symbol, history_by_date in bundle.event_history.items()
        }
        for symbol, history_by_date in extra_event_history.items():
            symbol_history = merged_history.setdefault(symbol, {})
            for event_date, records in history_by_date.items():
                existing = symbol_history.setdefault(event_date, [])
                existing_keys = {
                    (item.symbol, item.event_date, item.event_type, item.source, item.title)
                    for item in existing
                }
                for record in records:
                    key = (record.symbol, record.event_date, record.event_type, record.source, record.title)
                    if key not in existing_keys:
                        existing.append(record)
                        existing_keys.add(key)
        return replace(bundle, event_history=merged_history)

    def _listing_days(self, listed_date: date, trade_date: date) -> int:
        return max((trade_date - listed_date).days, 0)

    def _build_notes(self, *, request: BacktestRequest, shadow_mode: bool) -> List[str]:
        notes = [
            f"当前回测使用数据集：{request.dataset_id}",
            "第八阶段已启用更完整的数据层：financial indicators、suspension、dividend、forecast、disclosure event 都会参与研究链。",
            "A 股约束仍然生效：上市天数、流动性、涨跌停、一字板与仓位上限都会影响成交。",
        ]
        if shadow_mode:
            notes.append("当前结果是内部规则基线，不作为独立实验保存。")
        return notes

    def _lot_size(self) -> int:
        return 100

    def _is_one_price_board(self, bar: DailyBar) -> bool:
        return bar.open == bar.high == bar.low == bar.close

    def _price_limit_ratio(self, symbol: str, market: str, is_st: bool) -> float:
        if is_st:
            return 0.05
        if market == "创业板" or symbol.startswith(("300", "301")):
            return 0.2
        if market == "科创板" or symbol.startswith("688"):
            return 0.2
        return 0.1

    def _hits_up_limit(self, bar: DailyBar, previous_close: float, symbol: str, market: str) -> bool:
        limit_price = bar.up_limit
        if limit_price is None:
            if previous_close <= 0:
                return False
            limit_price = round(previous_close * (1 + self._price_limit_ratio(symbol, market, bar.is_st)), 2)
        return bar.open >= limit_price

    def _hits_down_limit(self, bar: DailyBar, previous_close: float, symbol: str, market: str) -> bool:
        limit_price = bar.down_limit
        if limit_price is None:
            if previous_close <= 0:
                return False
            limit_price = round(previous_close * (1 - self._price_limit_ratio(symbol, market, bar.is_st)), 2)
        return bar.open <= limit_price
