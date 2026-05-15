"""AgentBrainV2：把 Observe / Retrieve / Plan / Act / Reflect 五步串起来。

对回测服务暴露和 DecisionAgentService.decide 完全一致的接口，方便与 BacktestService
主循环无缝对接。持有 MemoryStore，负责跨 rebalance 的 state（working buffer、
对每只持仓的最近 thesis、每只持仓的 entry_date）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Mapping, Optional
from uuid import uuid4

from ...repositories.beliefs import BeliefRepository
from ...schemas import (
    AgentDecisionRecord,
    BacktestRequest,
    CandidateSignal,
    DatasetBundle,
    ExperimentSummary,
    MarketContextSnapshot,
    MarketId,
    ReflectionBelief,
    TradeRecord,
)
from ..llm_client import LlmClient
from .act import ActService
from .contracts import (
    DailyObservation,
    GuardTrigger,
    PlanBundle,
    PlanDecision,
    PriorPlanReview,
)
from .memory import EpisodeRepository, MemoryStore
from .observe import ObserveService, _HoldingThesisView
from .plan import PlanService
from .reflect import ReflectService
from .retrieve import RetrieveService


@dataclass
class _RunState:
    run_id: str
    dataset_id: str
    memory: MemoryStore
    entry_dates: Dict[str, date] = field(default_factory=dict)
    last_observation: Optional[DailyObservation] = None
    last_thesis: Dict[str, _HoldingThesisView] = field(default_factory=dict)


class AgentBrainV2:
    """单 agent V2 大脑：五步法 + 三层记忆。"""

    def __init__(
        self,
        *,
        llm_client: LlmClient,
        belief_repository: BeliefRepository,
        episode_repository: EpisodeRepository,
        observe_service: Optional[ObserveService] = None,
        retrieve_service: Optional[RetrieveService] = None,
        plan_service: Optional[PlanService] = None,
        act_service: Optional[ActService] = None,
        reflect_service: Optional[ReflectService] = None,
    ) -> None:
        self.llm_client = llm_client
        self.belief_repository = belief_repository
        self.episode_repository = episode_repository
        self.observe_service = observe_service or ObserveService()
        self.retrieve_service = retrieve_service or RetrieveService()
        self.plan_service = plan_service or PlanService(llm_client)
        self.act_service = act_service or ActService()
        self.reflect_service = reflect_service or ReflectService()
        self._run: Optional[_RunState] = None

    # ------------------------------------------------------------------
    # Backtest 生命周期钩子
    # ------------------------------------------------------------------
    def begin_run(self, *, market_id: MarketId, dataset_id: str) -> None:
        run_id = f"run_{uuid4().hex[:10]}"
        memory = MemoryStore(
            belief_repository=self.belief_repository,
            episode_repository=self.episode_repository,
            market_id=market_id,
            dataset_id=dataset_id,
            run_id=run_id,
        )
        self._run = _RunState(run_id=run_id, dataset_id=dataset_id, memory=memory)

    def end_run(
        self,
        *,
        trades: List[TradeRecord],
        agent_decisions: List[AgentDecisionRecord],
    ) -> List[ReflectionBelief]:
        if self._run is None:
            return []
        plans = list(self._run.memory.iter_plans())
        beliefs = self.reflect_service.reflect(
            memory=self._run.memory,
            trades=trades,
            agent_decisions=agent_decisions,
            plan_bundles=plans,
        )
        self._run = None
        return beliefs

    # ------------------------------------------------------------------
    # 回测每日钩子：持仓守护
    # ------------------------------------------------------------------
    def notify_exit(self, symbol: str) -> None:
        """外部组件（回测执行器 / guard）强平一个持仓后通知 brain 清理状态。

        不清理的话 entry_dates 会残留旧值，导致下次重开仓被当成"超长持仓"
        被 guard 立刻再次踢出。
        """
        run = self._run
        if run is None:
            return
        run.entry_dates.pop(symbol, None)
        run.last_thesis.pop(symbol, None)

    def check_guard(
        self,
        *,
        trade_date: date,
        current_index: int,
        bundle: DatasetBundle,
        candidate_signals: List[CandidateSignal],
        market_context: MarketContextSnapshot,
        portfolio_state: Mapping[str, object],
    ) -> List[GuardTrigger]:
        run = self._run
        if run is None or run.memory.latest_plan() is None:
            return []
        observation = self.observe_service.observe(
            trade_date=trade_date,
            current_index=current_index,
            bundle=bundle,
            candidate_signals=candidate_signals,
            market_context=market_context,
            portfolio_state=portfolio_state,
            previous_observation=run.last_observation,
            entry_dates=run.entry_dates,
            last_thesis_by_symbol=run.last_thesis,
        )
        run.last_observation = observation
        latest_bundle = run.memory.latest_plan()
        assert latest_bundle is not None
        return self.act_service.compute_guard_triggers(
            trade_date=trade_date,
            observation=observation,
            latest_plan=latest_bundle.plan,
        )

    # ------------------------------------------------------------------
    # 与 DecisionAgentService 兼容的 decide 接口
    # ------------------------------------------------------------------
    def decide(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        market_context: MarketContextSnapshot,
        candidate_signals: List[CandidateSignal],
        recent_experiments: List[ExperimentSummary],  # noqa: ARG002 — interface parity
        analysis_context: Dict[str, Any] | None = None,
    ) -> AgentDecisionRecord:
        analysis_context = analysis_context or {}
        if self._run is None:
            self.begin_run(
                market_id=request.market_id if isinstance(request.market_id, MarketId) else MarketId(request.market_id),
                dataset_id=request.dataset_id,
            )
        assert self._run is not None
        run = self._run

        portfolio_state = analysis_context.get("portfolio_state") or {}
        bundle = analysis_context.get("dataset_bundle")
        current_index = analysis_context.get("current_index")
        if bundle is None or current_index is None:
            raise ValueError("AgentBrainV2 需要 analysis_context 中提供 dataset_bundle 与 current_index。")

        candidate_subset = candidate_signals[: request.agent_max_candidates]
        # 先构造当前观察，再利用它和 run.memory 的上一次 PlanBundle 做 diff，
        # 形成一段"上次说啥 × 现在怎样"的事后回放，注入到 observation.prior_plan_review。
        observation = self.observe_service.observe(
            trade_date=trade_date,
            current_index=current_index,
            bundle=bundle,
            candidate_signals=candidate_subset,
            market_context=market_context,
            portfolio_state=portfolio_state,
            previous_observation=run.last_observation,
            entry_dates=run.entry_dates,
            last_thesis_by_symbol=run.last_thesis,
        )
        review = _review_prior_plan(run.memory.latest_plan(), observation)
        if review is not None:
            observation = observation.model_copy(update={"prior_plan_review": review})
        retrieved = self.retrieve_service.retrieve(memory=run.memory, observation=observation)
        policy = _build_policy(request)

        samples = max(1, request.self_consistency_samples if request.enable_self_consistency else 1)
        plan: PlanDecision = self.plan_service.plan(
            trade_date=trade_date,
            observation=observation,
            retrieved=retrieved,
            policy=policy,
            model=request.agent_model,
            samples=samples,
            temperature=request.self_consistency_temperature,
            seed=request.llm_seed,
        )

        decision_record = self.act_service.translate(
            trade_date=trade_date,
            request=request,
            observation=observation,
            plan=plan,
            candidate_signals=candidate_signals,
            retrieved=retrieved,
        )

        # 更新 agent state
        run.memory.append_working(PlanBundle(plan=plan, observation=observation, retrieved=retrieved))
        run.last_observation = observation
        run.last_thesis = _extract_thesis_views(plan)
        currently_held = {h.symbol for h in observation.holdings}
        _update_entry_dates(run.entry_dates, decision_record, trade_date, currently_held)
        return decision_record


def _build_policy(request: BacktestRequest) -> Dict[str, Any]:
    return {
        "max_positions": request.max_positions,
        "max_position_weight": request.max_position_weight,
        "max_gross_exposure": request.max_gross_exposure,
        "rebalance_interval": request.rebalance_interval,
        "market_id": request.market_id.value if isinstance(request.market_id, MarketId) else str(request.market_id),
    }


def _extract_thesis_views(plan: PlanDecision) -> Dict[str, _HoldingThesisView]:
    views: Dict[str, _HoldingThesisView] = {}
    for dual in plan.per_symbol:
        if dual.final_stance in {"pass", "watch", "exit"}:
            continue
        views[dual.symbol] = _HoldingThesisView(
            thesis=dual.rationale or (dual.bull.key_evidence[0] if dual.bull.key_evidence else ""),
            invalidation=dual.invalidation_triggers,
        )
    return views


def _review_prior_plan(
    prior: Optional[PlanBundle],
    current: DailyObservation,
) -> Optional[PriorPlanReview]:
    """对每只上次 plan 涉及的 symbol 做一个事后 diff：
    `{prev_stance, prev_target, current_weight, unrealized, days_since_entry, outcome}`。
    LLM 看到上次把 AAPL 开到 0.48、现在却是 weight=0（因 guard 强平）+ 浮亏 -9% 时，
    下一次的决策会更慎重地评估"防御性标签下盲目追高"的代价。
    """
    if prior is None:
        return None
    holding_map = {item.symbol: item for item in current.holdings}
    days_since = max(0, (current.trade_date - prior.plan.trade_date).days)
    lines: List[Dict[str, Any]] = []
    for dual in prior.plan.per_symbol:
        holding = holding_map.get(dual.symbol)
        prev_weight = round(dual.target_weight, 4)
        line = {
            "symbol": dual.symbol,
            "prev_stance": dual.final_stance,
            "prev_target_weight": prev_weight,
            "prev_bull_conf": round(dual.bull.confidence, 3),
            "prev_bear_conf": round(dual.bear.confidence, 3),
        }
        if holding is not None:
            # 仍然在仓：给 LLM 最新浮盈/持仓天数
            line.update(
                {
                    "outcome": "still_holding",
                    "current_weight": round(holding.weight, 4),
                    "unrealized_return": round(holding.unrealized_return, 4),
                    "days_held": holding.days_held,
                    "drawdown_from_peak": round(holding.drawdown_from_peak, 4),
                }
            )
        else:
            # 已不在仓：区分"主动退出 / 被守护强平 / 本就是机会未开"
            if dual.final_stance in {"exit", "reduce"} and prev_weight == 0.0:
                outcome = "closed_by_plan"
            elif dual.final_stance in {"open", "add", "hold"} and prev_weight > 0.0:
                outcome = "forced_out"  # 上次说开/持仓，现在仓位不存在
            else:
                outcome = "never_entered"
            line["outcome"] = outcome
        lines.append(line)
    return PriorPlanReview(
        prior_trade_date=prior.plan.trade_date,
        days_since=days_since,
        prior_regime=prior.plan.regime_label,
        prior_cash_bias=round(prior.plan.cash_bias, 3),
        prior_summary=prior.plan.summary,
        lines=lines[:12],
    )


def _update_entry_dates(
    entry_dates: Dict[str, date],
    decision: AgentDecisionRecord,
    trade_date: date,
    currently_held: set[str],
) -> None:
    """按"当前是否实际持有"重置 entry_date，避免 guard 强平后 entry 残留。"""
    target_symbols = set(decision.target_weights.keys())
    for symbol in target_symbols:
        if symbol not in currently_held:
            # 当前未实际持仓：视为新开仓，重置 entry_date（覆盖任何残留）
            entry_dates[symbol] = trade_date
        else:
            # 已持仓且继续目标：保留原 entry_date；若尚未记录则补填
            entry_dates.setdefault(symbol, trade_date)
    # 退出的 symbol 清掉
    for intent in decision.trade_intents:
        if intent.action == "exit":
            entry_dates.pop(intent.symbol, None)
    # 本轮不再持有的 symbol（未在 target_weights 也不再 hold）：清掉残留
    stale = [
        symbol
        for symbol in list(entry_dates.keys())
        if symbol not in target_symbols and symbol not in currently_held
    ]
    for symbol in stale:
        entry_dates.pop(symbol, None)
