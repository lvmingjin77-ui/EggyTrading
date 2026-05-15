"""A 股多智能体回测服务：4 Bottom + 1 Top，替换旧单 agent 决策链路。"""

from __future__ import annotations

from datetime import date
from typing import Dict, List

from ..schemas import (
    AgentDecisionRecord,
    BacktestRequest,
    BacktestResponse,
    CandidateSignal,
    ExperimentSummary,
    MarketContextSnapshot,
    MarketId,
    TradeRecord,
)
from .agent.multi_brain import MultiAgentBrain
from .backtest_service import BacktestService
from .decision_agent import DecisionAgentService


class AShareMultiAgentDecisionService(DecisionAgentService):
    """把 BacktestService 的 decide 接口适配到 MultiAgentBrain。"""

    def __init__(self, *, llm_client, brain: MultiAgentBrain) -> None:
        super().__init__(llm_client)
        self.brain = brain

    def decide(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        market_context: MarketContextSnapshot,
        candidate_signals: List[CandidateSignal],
        recent_experiments: List[ExperimentSummary],
        analysis_context: Dict[str, object] | None = None,
    ) -> AgentDecisionRecord:
        if not candidate_signals:
            return AgentDecisionRecord(
                rebalance_date=trade_date,
                candidate_signals=[],
                selected_symbols=[],
                target_weights={},
                rejected_symbols=[],
                summary="当前调仓日没有可用候选股票。",
                confidence=0.0,
                used_fallback=False,
            )
        if not request.enable_agent_overlay:
            baseline = self._build_fallback_decision(
                trade_date=trade_date,
                request=request,
                candidate_signals=candidate_signals,
                reason="agent_disabled",
            )
            baseline.summary = "已关闭多智能体 overlay，本轮沿用规则排序结果。"
            return baseline
        if not self.llm_client.enabled:
            raise ValueError("A股多智能体策略要求真实 LLM 决策：未配置 LLM 凭据。")
        return self.brain.decide(
            trade_date=trade_date,
            request=request,
            market_context=market_context,
            candidate_signals=candidate_signals,
            recent_experiments=recent_experiments,
            analysis_context=analysis_context,
        )


class AShareMultiAgentBacktestService(BacktestService):
    """A 股专用多智能体回测服务，支持 run 生命周期与持仓守护。"""

    def __init__(self, *args, agent_brain: MultiAgentBrain, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.agent_brain = agent_brain
        self._bundle_cache = None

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
        del trade_date, market_context, candidate_signals
        return {
            "dataset_bundle": bundle,
            "current_index": current_index,
            "portfolio_state": portfolio_state or {},
            "execution_context": execution_context or {},
        }

    def _candidate_limit_for_rebalance(self, request: BacktestRequest) -> int:
        return max(request.max_positions * 12, min(160, request.agent_max_candidates * 10))

    def run(self, request: BacktestRequest) -> BacktestResponse:
        if not request.enable_agent_overlay:
            return BacktestService.run(self, request)

        market_id = request.market_id if isinstance(request.market_id, MarketId) else MarketId(request.market_id)
        purge_notes: List[str] = []
        if request.reset_agent_memory:
            n_belief = self.agent_brain.belief_repository.purge_market(market_id)
            n_episode = self.agent_brain.episode_repository.purge_market(market_id)
            purge_notes.append(
                f"已清空 agent memory（{market_id.value}）：belief={n_belief}, episode={n_episode}。"
            )

        self.agent_brain.begin_run(market_id=market_id, dataset_id=request.dataset_id)
        try:
            response = BacktestService.run(self, request)
            beliefs = self.agent_brain.end_run(
                trades=response.trades,
                agent_decisions=response.agent_decisions,
            )
        except Exception:
            self.agent_brain.end_run(trades=[], agent_decisions=[])
            raise

        notes = list(response.notes) + purge_notes
        if beliefs:
            notes.append(f"多智能体反思已沉淀 {len(beliefs)} 条 belief。")
        else:
            notes.append("多智能体反思：本轮未形成可升格 belief 的模式。")

        final_response = response.model_copy(update={"reflection_beliefs": list(beliefs), "notes": notes})
        # 覆盖 BacktestService.run 中的记录，持久化 reflection_beliefs 与扩展 notes。
        self.experiment_repository.save_experiment(final_response)
        return final_response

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
        if not request.enable_agent_overlay or not request.enable_holding_guard:
            return 0
        if execution_index <= 0 or not active_target_weights:
            return 0
        bundle = self._cached_bundle()
        if bundle is None:
            return 0

        current_positions = self._build_live_positions(
            positions,
            history,
            execution_index,
            cash_ref["cash"],
            symbol_prefix_lengths=symbol_prefix_lengths,
        )
        portfolio_state = self._build_agent_portfolio_state(
            positions=positions,
            history=history,
            bundle=bundle,
            index=execution_index,
            cash=cash_ref["cash"],
            current_positions=current_positions,
            candidate_symbols=list(active_target_weights.keys()),
            symbol_prefix_lengths=symbol_prefix_lengths,
        )
        guard_universe = [
            symbol
            for symbol in history.keys()
            if self._has_tradable_bar(symbol, execution_index, symbol_prefix_lengths, history)
        ]
        market_context = self.market_context_service.build_snapshot(
            trade_date=trade_date,
            current_index=execution_index,
            benchmark_history=bundle.benchmark_history,
            universe_symbols=guard_universe,
            price_history=history,
            daily_basic_history=bundle.daily_basic_history,
            candidate_signals=[],
        )
        triggers = self.agent_brain.check_guard(
            trade_date=trade_date,
            current_index=execution_index,
            bundle=bundle,
            candidate_signals=[],
            market_context=market_context,
            portfolio_state=portfolio_state,
        )
        if not triggers:
            return 0

        exits_executed = 0
        for trigger in triggers:
            if trigger.severity != "hard":
                continue
            symbol = trigger.symbol
            position = positions.get(symbol)
            if position is None or position.quantity <= 0:
                continue
            if symbol not in active_target_weights:
                continue
            if not self._has_tradable_bar(symbol, execution_index, symbol_prefix_lengths, history):
                continue
            bar = history[symbol][execution_index]
            if bar.is_suspended or bar.is_st:
                continue
            if request.use_one_price_board_guard and self._is_one_price_board(bar):
                continue
            if (
                request.use_limit_price_guard
                and execution_index > 0
                and self._hits_down_limit(
                    bar=bar,
                    previous_close=history[symbol][execution_index - 1].close,
                    symbol=symbol,
                    market=bundle.instruments[symbol].market,
                )
            ):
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
            self.agent_brain.notify_exit(symbol)

        del agent_decisions
        return exits_executed

    def _augment_bundle_with_local_cache(self, bundle):
        augmented = super()._augment_bundle_with_local_cache(bundle)
        self._bundle_cache = augmented
        return augmented

    def _cached_bundle(self):
        return self._bundle_cache
