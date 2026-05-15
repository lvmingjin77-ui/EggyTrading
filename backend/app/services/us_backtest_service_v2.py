"""V2 美股回测服务：沿用 USBacktestService 的执行/约束，仅替换 agent brain 与反思/守护。

老链路（USBacktestService + USDecisionAgentService 等）保留不动，旧实验可继续查看。
新实验由 route 按 strategy_id 分发到这里。
"""

from __future__ import annotations

from datetime import date
from typing import Dict, List

from ..schemas import (
    BacktestRequest,
    BacktestResponse,
    MarketId,
    TradeRecord,
)
from .agent.brain import AgentBrainV2
from .backtest_service import BacktestService
from .us_backtest_service import USBacktestService


class USBacktestServiceV2(USBacktestService):
    """复用 USBacktestService 的数据/执行/风险模块，替换决策大脑与持仓守护。"""

    def __init__(
        self,
        *args,
        agent_brain: AgentBrainV2,
        **kwargs,
    ) -> None:
        # 父类 decision_agent_service 位置：改为用 brain.decide 适配器
        kwargs.pop("decision_agent_service", None)
        super().__init__(
            *args,
            decision_agent_service=agent_brain,  # type: ignore[arg-type]
            **kwargs,
        )
        self.agent_brain = agent_brain

    # ------------------------------------------------------------------
    # 把 dataset_bundle / current_index 透传给 brain
    # ------------------------------------------------------------------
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
        context = super()._build_agent_analysis_context(
            trade_date=trade_date,
            current_index=current_index,
            bundle=bundle,
            market_context=market_context,
            candidate_signals=candidate_signals,
            portfolio_state=portfolio_state,
            execution_context=execution_context,
        )
        context = context or {}
        context.update(
            {
                "dataset_bundle": bundle,
                "current_index": current_index,
                "portfolio_state": portfolio_state or {},
            }
        )
        return context

    # ------------------------------------------------------------------
    # Run: begin / BacktestService.run / end-with-reflection
    # ------------------------------------------------------------------
    def run(self, request: BacktestRequest) -> BacktestResponse:
        # 与 USBacktestService.run 对齐：按 execution_profile 覆盖成本字段，
        # 下游 BacktestService.run / holding guard 统一用 effective request。
        request = self._resolve_execution_profile(request)
        market_id = request.market_id if isinstance(request.market_id, MarketId) else MarketId(request.market_id)
        purge_notes: List[str] = []
        if request.reset_agent_memory:
            # 清空跨回测累积的 belief/episode，避免注入上一次回测遗留的记忆导致轨迹漂移。
            n_belief = self.agent_brain.belief_repository.purge_market(market_id)
            n_episode = self.agent_brain.episode_repository.purge_market(market_id)
            purge_notes.append(
                f"已清空 agent memory（{market_id.value}）：belief={n_belief}, episode={n_episode}，当前回测从零学起。"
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
            notes.append(
                f"V2 反思已沉淀 {len(beliefs)} 条 pattern-level belief（Episode/Belief 两层都更新）。"
            )
        else:
            notes.append("V2 反思：本轮未累积足够 episode 以升格为 belief，仅写入 episode 记忆。")
        final_response = response.model_copy(update={"reflection_beliefs": list(beliefs), "notes": notes})
        # INSERT OR REPLACE 会覆盖 BacktestService.run 中已写入的记录，这样 reflection_beliefs 会被持久化。
        self.experiment_repository.save_experiment(final_response)
        return final_response

    # ------------------------------------------------------------------
    # 持仓守护：每天都会被 BacktestService 调用一次
    # ------------------------------------------------------------------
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
        try:
            bundle = self._cached_bundle(request)
        except Exception:
            return 0
        if bundle is None:
            return 0
        # 取组合快照给 observe 使用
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
        market_context = self.market_context_service.build_snapshot(
            trade_date=trade_date,
            current_index=execution_index,
            benchmark_history=bundle.benchmark_history,
            universe_symbols=list(history.keys()),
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
            # 只有 hard 触发（drawdown <= -12% 且 invalidation 多信号共振）才强制平仓。
            # soft 触发留给 LLM 在下一个 rebalance 日自己复核，避免"开仓即被踢"。
            if trigger.severity != "hard":
                continue
            symbol = trigger.symbol
            position = positions.get(symbol)
            if position is None or position.quantity <= 0:
                continue
            if not self._has_tradable_bar(symbol, execution_index, symbol_prefix_lengths, history):
                continue
            if symbol not in active_target_weights:
                continue
            bar = history[symbol][execution_index]
            if bar.is_suspended or bar.is_st:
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
            # 通知 brain 清理该 symbol 的 entry_date / last_thesis，
            # 否则后续重开仓会继承旧 entry_date 被 guard 立刻踢出。
            self.agent_brain.notify_exit(symbol)
        return exits_executed

    def _augment_bundle_with_local_cache(self, bundle):
        """复用父类逻辑的同时，把 bundle 引用缓存下来给 holding guard 使用。"""
        augmented = super()._augment_bundle_with_local_cache(bundle)
        self._bundle_cache = augmented
        return augmented

    def _cached_bundle(self, request):
        """begin_run 之后、第一次 _augment_bundle_with_local_cache 之前可能为空。"""
        del request
        return getattr(self, "_bundle_cache", None)
