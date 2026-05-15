from __future__ import annotations

from datetime import date
from math import sqrt
from typing import Dict, List

from ..repositories.beliefs import BeliefRepository
from ..schemas import (
    BacktestRequest,
    BacktestResponse,
    CandidateSignal,
    MarketId,
    ReflectionBelief,
    TradeRecord,
)
from .backtest_service import BacktestService
from .us_bear_advocate import USBearAdvocateService
from .us_reflection_agent import USReflectionAgent
from .us_research_context import USResearchContextBuilder


_EXECUTION_PROFILES: Dict[str, Dict[str, float | bool]] = {
    # 严格模式：沿用老版本设置，保留 A 股风格印花税与 5% 终止惩罚，用于极端稳健性检验。
    "realistic": {
        "commission_rate": 0.0003,
        "stamp_duty_rate": 0.001,
        "slippage_rate": 0.0005,
        "market_impact": True,
        "terminal_discount": 0.05,
    },
    # 研究默认：去掉对美股不适用的印花税与 5% 终止惩罚，保留手续费/滑点/容量约束/市场冲击。
    "research": {
        "commission_rate": 0.0003,
        "stamp_duty_rate": 0.0,
        "slippage_rate": 0.0005,
        "market_impact": True,
        "terminal_discount": 0.0,
    },
    # 零摩擦：与 FinMem / FinAgent / TradingAgents 等不含成本的学术基线对齐，用于横评。
    "frictionless": {
        "commission_rate": 0.0,
        "stamp_duty_rate": 0.0,
        "slippage_rate": 0.0,
        "market_impact": False,
        "terminal_discount": 0.0,
    },
}


class USBacktestService(BacktestService):
    def __init__(
        self,
        *args,
        research_context_builder: USResearchContextBuilder,
        bear_advocate_service: USBearAdvocateService | None = None,
        reflection_agent: USReflectionAgent | None = None,
        belief_repository: BeliefRepository | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.research_context_builder = research_context_builder
        self.bear_advocate_service = bear_advocate_service
        self.reflection_agent = reflection_agent
        self.belief_repository = belief_repository
        self._active_profile: str = "research"

    def _resolve_execution_profile(self, request: BacktestRequest) -> BacktestRequest:
        """按 execution_profile 覆盖成本字段；同时记录 active profile 供 terminal/impact 复用。"""
        profile = (request.execution_profile or "research").lower()
        if profile not in _EXECUTION_PROFILES:
            profile = "research"
        self._active_profile = profile
        overrides = _EXECUTION_PROFILES[profile]
        return request.model_copy(
            update={
                "commission_rate": overrides["commission_rate"],
                "stamp_duty_rate": overrides["stamp_duty_rate"],
                "slippage_rate": overrides["slippage_rate"],
                "execution_profile": profile,
            }
        )

    def _profile_cfg(self) -> Dict[str, float | bool]:
        return _EXECUTION_PROFILES.get(self._active_profile, _EXECUTION_PROFILES["research"])

    def _build_notes(self, *, request: BacktestRequest, shadow_mode: bool) -> List[str]:
        profile = (request.execution_profile or "research").lower()
        profile_note = {
            "realistic": "执行档位=realistic：保留 0.1% 印花税 + 5% 终止惩罚 + 冲击成本 + 容量上限，用于极限稳健性检验。",
            "research": "执行档位=research（默认）：已移除对美股不适用的 0.1% 印花税与 5% 终止惩罚，保留手续费/滑点/容量/冲击。",
            "frictionless": "执行档位=frictionless：零成本（手续费=滑点=冲击=0），用于与 FinMem/FinAgent/TradingAgents 等未含成本的学术基线对齐。",
        }.get(profile, "执行档位=research（默认）")
        notes = [
            f"当前回测使用数据集：{request.dataset_id}",
            "当前结果运行在美股独立回测链路上，不会影响现有 A 股页面、数据源和实验。",
            "美股链路采用前一交易日收盘信息做决策，并在下一交易日开盘执行，以避免同日信息泄漏。",
            "回测会自动加载起始日前的预热历史，用于 20/60 日因子和市场状态，不会把预热区间计入绩效统计。",
            profile_note,
            "单 agent 在每个调仓日会先复核已有持仓，再评估新机会，最后输出交易意图并由组合层投影为目标仓位。",
        ]
        if shadow_mode:
            notes.append("当前结果是内部规则基线，不作为独立实验保存。")
        return notes

    def _decision_index_for_execution(self, execution_index: int) -> int | None:
        if execution_index <= 0:
            return None
        return execution_index - 1

    def _eligibility_index_for_execution(self, execution_index: int) -> int | None:
        return self._decision_index_for_execution(execution_index)

    def _build_symbol_prefix_lengths(self, dates: List[date], history) -> Dict[str, int]:
        lengths: Dict[str, int] = {}
        for symbol, bars in history.items():
            prefix_length = 0
            for index, bar in enumerate(bars):
                if index >= len(dates) or bar.trade_date != dates[index]:
                    break
                prefix_length += 1
            lengths[symbol] = prefix_length
        return lengths

    def _candidate_limit_for_rebalance(self, request: BacktestRequest) -> int:
        return max(request.agent_max_candidates + 3, request.max_positions + 2)

    def _expand_decision_candidates(
        self,
        *,
        request: BacktestRequest,
        candidate_signals: List[CandidateSignal],
        current_positions,
        bundle,
        history,
        decision_index: int,
    ) -> List[CandidateSignal]:
        limit = self._candidate_limit_for_rebalance(request)
        ordered: List[CandidateSignal] = list(candidate_signals[:limit])
        seen = {item.symbol for item in ordered}
        for item in current_positions:
            if item.symbol in seen or item.symbol not in bundle.instruments:
                continue
            if item.symbol not in history or decision_index >= len(history[item.symbol]):
                continue
            bar = history[item.symbol][decision_index]
            ordered.append(
                CandidateSignal(
                    symbol=item.symbol,
                    name=bundle.instruments[item.symbol].name,
                    industry=bundle.instruments[item.symbol].industry,
                    market=bundle.instruments[item.symbol].market,
                    latest_close=round(bar.close, 2),
                    latest_turnover=round(bar.turnover, 2),
                    total_score=max(item.weight, 0.0001),
                    factor_scores={"incumbent_weight": round(item.weight, 4)},
                    recent_event_count=0,
                    recent_event_types=[],
                    event_tags=["incumbent"],
                )
            )
            seen.add(item.symbol)
        ordered.sort(
            key=lambda item: (
                1 if "incumbent" in item.event_tags else 0,
                item.total_score,
            ),
            reverse=True,
        )
        return ordered[:limit]

    def _blocked_symbols_for_rebalance(
        self,
        *,
        decision_trade_date: date,
        execution_trade_date: date,
        bundle,
        candidate_symbols,
    ) -> Dict[str, str]:
        blocked: Dict[str, str] = {}
        trade_date_to_index = {item: index for index, item in enumerate(bundle.trade_dates)}
        execution_index = trade_date_to_index.get(execution_trade_date)
        if execution_index is None:
            return blocked
        for symbol in candidate_symbols:
            event_map = bundle.event_history.get(symbol) or {}
            for event_date, events in event_map.items():
                event_index = trade_date_to_index.get(event_date)
                if event_index is None or abs(event_index - execution_index) > 1:
                    continue
                if any(event.event_type == "earnings" for event in events):
                    blocked[symbol] = "财报黑名单窗口"
                    break
        return blocked

    def _terminal_exit_price(self, bar) -> float:
        discount = float(self._profile_cfg().get("terminal_discount", 0.0))
        return round(bar.close * (1.0 - discount), 4)

    def _max_tradable_notional(self, bar) -> float:
        if bar.turnover <= 0:
            return 0.0
        # 零摩擦档位也要放开容量上限，否则单票仍被 5% 成交额截断，与学术基线不可比。
        if self._active_profile == "frictionless":
            return float("inf")
        return bar.turnover * 0.05

    def _execution_market_impact_rate(self, *, bar, notional: float) -> float:
        if not bool(self._profile_cfg().get("market_impact", True)):
            return 0.0
        if notional <= 0 or bar.turnover <= 0:
            return 0.0
        participation = min(notional / bar.turnover, 1.0)
        return 0.01 * sqrt(participation)

    def _build_agent_analysis_context(
        self,
        *,
        trade_date: date,
        current_index: int,
        bundle,
        market_context,
        candidate_signals,
        portfolio_state=None,
        execution_context=None,
    ):
        execution_context = execution_context or {}
        request: BacktestRequest | None = execution_context.get("_request") if isinstance(execution_context, dict) else None
        anonymize_symbols = bool(request.anonymize_symbols) if request is not None else False
        relative_time_framing = bool(request.enable_relative_time_framing) if request is not None else False
        relevant_beliefs = self._load_relevant_beliefs(request=request, bundle=bundle, candidate_signals=candidate_signals)
        analysis_context = self.research_context_builder.build(
            trade_date=trade_date,
            current_index=current_index,
            bundle=bundle,
            candidate_signals=candidate_signals,
            portfolio_state=portfolio_state,
            execution_context=execution_context,
            relevant_beliefs=relevant_beliefs,
            anonymize_symbols=anonymize_symbols,
            relative_time_framing=relative_time_framing,
        )
        if request is not None and self.bear_advocate_service is not None and request.enable_bear_advocate:
            bear_cases = self.bear_advocate_service.build_bear_cases(
                trade_date=trade_date,
                request=request,
                analysis_context=analysis_context,
                candidate_signals=candidate_signals,
            )
            if bear_cases:
                analysis_context["bear_case_pack"] = bear_cases
        return analysis_context

    def _load_relevant_beliefs(
        self,
        *,
        request: BacktestRequest | None,
        bundle,
        candidate_signals: List[CandidateSignal],
    ) -> List[ReflectionBelief]:
        if request is None or not request.enable_belief_injection:
            return []
        if self.belief_repository is None or request.max_injected_beliefs <= 0:
            return []
        industries = sorted({signal.industry for signal in candidate_signals if signal.industry})
        market_id = request.market_id if isinstance(request.market_id, MarketId) else MarketId(request.market_id)
        try:
            return self.belief_repository.list_relevant(
                market_id=market_id,
                industries=industries or None,
                limit=request.max_injected_beliefs,
            )
        except Exception:
            return []

    def run(self, request: BacktestRequest) -> BacktestResponse:
        effective = self._resolve_execution_profile(request)
        response = super().run(effective)
        return self._post_process(request=effective, response=response)

    def _post_process(
        self,
        *,
        request: BacktestRequest,
        response: BacktestResponse,
    ) -> BacktestResponse:
        if (
            not request.enable_reflection
            or self.reflection_agent is None
            or self.belief_repository is None
        ):
            return response
        bundle = self.market_data_repository.load_dataset_bundle(
            dataset_id=request.dataset_id,
            start_date=self._bundle_load_start_date(request.start_date),
            end_date=request.end_date,
        )
        beliefs = self.reflection_agent.build_and_persist(
            request=request,
            bundle=bundle,
            trades=response.trades,
            decisions=response.agent_decisions,
            belief_repository=self.belief_repository,
        )
        notes = list(response.notes)
        if beliefs:
            notes.append(
                f"Post-hoc Reflection 已落地 {len(beliefs)} 条 belief，下一次回测会自动注入摘要。"
            )
        return response.model_copy(update={"reflection_beliefs": beliefs, "notes": notes})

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
        if not request.enable_holding_guard:
            return 0
        if execution_index <= 0 or not active_target_weights:
            return 0
        reference_decisions = {}
        for decision in agent_decisions:
            for review in decision.holding_reviews:
                reference_decisions[review.symbol] = (decision.rebalance_date, review)
        exits_executed = 0
        threshold = max(0.01, request.holding_guard_drawdown_threshold)
        lookback = max(5, request.holding_guard_break_lookback)
        for symbol, position in positions.items():
            if position.quantity <= 0:
                continue
            if symbol not in active_target_weights:
                continue
            if not self._has_tradable_bar(symbol, execution_index, symbol_prefix_lengths, history):
                continue
            bar = history[symbol][execution_index]
            if bar.is_suspended or bar.is_st:
                continue
            trigger_reason: str | None = None
            if position.average_cost > 0:
                unrealized = bar.open / position.average_cost - 1
                if unrealized <= -threshold:
                    trigger_reason = f"持仓浮亏 {unrealized*100:.1f}% 超过阈值 {threshold*100:.1f}%"
            if trigger_reason is None:
                base_index = max(0, execution_index - lookback)
                base_bar = history[symbol][base_index]
                if base_bar.close > 0:
                    window_return = bar.open / base_bar.close - 1
                    if window_return <= -max(threshold * 1.2, 0.1):
                        trigger_reason = (
                            f"过去 {lookback} 日累计回撤 {window_return*100:.1f}% 触发 holding guard"
                        )
            if trigger_reason is None:
                ref = reference_decisions.get(symbol)
                if ref is not None:
                    decision_date, review = ref
                    if review.invalidation:
                        if position.average_cost > 0 and bar.open / position.average_cost - 1 <= -threshold * 0.7:
                            trigger_reason = (
                                f"holding_review.invalidation 与近端回撤共振，强制退出({decision_date.isoformat()})"
                            )
            if trigger_reason is None:
                continue
            trade_price = bar.open * (1 - request.slippage_rate)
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
            exits_executed += 1
        return exits_executed

    def _lot_size(self) -> int:
        return 1

    def _is_one_price_board(self, bar) -> bool:
        return False

    def _price_limit_ratio(self, symbol: str, market: str, is_st: bool) -> float:
        return 0.0

    def _hits_up_limit(self, bar, previous_close: float, symbol: str, market: str) -> bool:
        return False

    def _hits_down_limit(self, bar, previous_close: float, symbol: str, market: str) -> bool:
        return False
