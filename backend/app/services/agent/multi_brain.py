"""MultiAgentBrain：Bottom Agents + 1 Top Agent 的多智能体大脑。

对外接口与 AgentBrainV2 完全一致（begin_run / end_run / decide / check_guard / notify_exit），
因此可以无缝接入现有的 USBacktestServiceV2 主循环——回测服务不需要关心底下有几个 agent。

内部流程（每个 rebalance 日）：
  1. 用 ObserveService 生成 Top 观察视图，并为每个 bottom agent 生成风格专属候选视图；
  2. 对每个 persona：
     - 用它自己的 MemoryStore 做 retrieve；
     - VirtualPortfolio.mark_to_market（按上一次 plan 的仓位滚到今天）；
     - PlanService.plan(..., persona=p)  → 独立 PlanDecision；
     - 进入结构化 support / challenge 博弈，得到修正后的 PlanDecision；
     - VirtualPortfolio.apply_plan（把修正后的仓位装进影子组合）；
     - 组装 BottomAgentSignal；
  3. 构造 CompressedMarketContext 交给 Top Agent；
  4. Top Agent 调用 LLM → 最终 PlanDecision；
  5. ActService.translate 产生真实 AgentDecisionRecord。

反思：只对 Top Agent 的 PlanDecision 做 reflect（因为只有它的仓位会被真实执行，
bottom 的 trade 都是虚拟的）。Bottom agent 的学习通过 VirtualPortfolio 的业绩体现，
这也是"隐性竞争"的闭环——Top Agent 会看到谁最近赚钱从而调高 influence。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Dict, List, Mapping, Optional
from uuid import uuid4

from ...repositories.beliefs import BeliefRepository
from ...schemas import (
    AgentDecisionRecord,
    BacktestRequest,
    CandidateSignal,
    DailyBar,
    DatasetBundle,
    ExperimentSummary,
    MarketContextSnapshot,
    MarketId,
    MultiAgentBottomView,
    MultiAgentTrace,
    ReflectionBelief,
    TopTraceView,
    TradeRecord,
    TraderMemorySnapshot,
)
from ..llm_client import LlmClient
from .act import ActService
from .brain import _extract_thesis_views, _review_prior_plan, _update_entry_dates
from .contracts import (
    BottomAgentSignal,
    CompressedMarketContext,
    DailyObservation,
    DualThesis,
    GuardTrigger,
    HoldingDigest,
    OpportunityDigest,
    PlanBundle,
    PlanDecision,
    RetrievedMemory,
    ThesisBranch,
    TopAgentDecisionTrace,
)
from .memory import EpisodeRepository, MemoryStore
from .observe import ObserveService, _HoldingThesisView
from .persona import DEFAULT_PERSONAS, AgentPersona
from .plan import PlanService
from .reflect import ReflectService
from .retrieve import RetrieveService
from .top_prompts import build_top_system_prompt, build_top_user_prompt
from .virtual_portfolio import VirtualPortfolio


@dataclass
class _BottomState:
    persona: AgentPersona
    memory: MemoryStore
    virtual: VirtualPortfolio


@dataclass
class _StrategicState:
    """Top Agent 的战略 plan（Plan-and-Execute 的 Plan 阶段产物）。

    horizon_trade_days：多股默认 20，单股模式缩短到 10。
    opportunity_seen: new_opportunity 的两次确认记录。
    """

    plan_id: str
    template: "PlanDecision"
    issued_on: date
    issued_current_index: int
    horizon_trade_days: int = 20
    opportunity_seen: "Dict[str, int]" = field(default_factory=dict)
    # majority_flip 二次确认：key 为 "L:symbol" / "S:symbol"，value 为首次触发时的 bundle index
    pending_majority_flip: Dict[str, int] = field(default_factory=dict)


@dataclass
class _MultiRunState:
    run_id: str
    dataset_id: str
    market_id: MarketId
    top_memory: MemoryStore
    bottoms: Dict[str, _BottomState]
    entry_dates: Dict[str, date] = field(default_factory=dict)
    last_observation: Optional[DailyObservation] = None
    last_thesis: Dict[str, _HoldingThesisView] = field(default_factory=dict)
    strategic: Optional[_StrategicState] = None
    recent_exit_indices: Dict[str, int] = field(default_factory=dict)


class MultiAgentBrain:
    """与 AgentBrainV2 接口对齐的多智能体大脑。"""

    def __init__(
        self,
        *,
        llm_client: LlmClient,
        belief_repository: BeliefRepository,
        episode_repository: EpisodeRepository,
        personas: Optional[List[AgentPersona]] = None,
        observe_service: Optional[ObserveService] = None,
        retrieve_service: Optional[RetrieveService] = None,
        plan_service: Optional[PlanService] = None,
        act_service: Optional[ActService] = None,
        reflect_service: Optional[ReflectService] = None,
        top_system_prompt_builder: Optional[Callable[[], str]] = None,
        top_user_prompt_builder: Optional[Callable[..., str]] = None,
        top_plan_adjuster: Optional[Callable[..., PlanDecision]] = None,
        strict_llm_outputs: bool = False,
    ) -> None:
        self.llm_client = llm_client
        self.belief_repository = belief_repository
        self.episode_repository = episode_repository
        self.personas = personas or list(DEFAULT_PERSONAS)
        self.observe_service = observe_service or ObserveService()
        self.retrieve_service = retrieve_service or RetrieveService()
        self.plan_service = plan_service or PlanService(llm_client)
        self.act_service = act_service or ActService()
        self.reflect_service = reflect_service or ReflectService()
        self.top_system_prompt_builder = top_system_prompt_builder or build_top_system_prompt
        self.top_user_prompt_builder = top_user_prompt_builder or build_top_user_prompt
        self.top_plan_adjuster = top_plan_adjuster
        self.strict_llm_outputs = strict_llm_outputs
        self._run: Optional[_MultiRunState] = None

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def begin_run(self, *, market_id: MarketId, dataset_id: str) -> None:
        run_id = f"multi_{uuid4().hex[:10]}"
        top_memory = MemoryStore(
            belief_repository=self.belief_repository,
            episode_repository=self.episode_repository,
            market_id=market_id,
            dataset_id=dataset_id,
            run_id=run_id,
        )
        bottoms: Dict[str, _BottomState] = {}
        for persona in self.personas:
            mem = MemoryStore(
                belief_repository=self.belief_repository,
                episode_repository=self.episode_repository,
                market_id=market_id,
                dataset_id=dataset_id,
                run_id=f"{run_id}:{persona.agent_id}",
                working_buffer=6,
            )
            bottoms[persona.agent_id] = _BottomState(
                persona=persona,
                memory=mem,
                virtual=VirtualPortfolio(agent_id=persona.agent_id),
            )
        self._run = _MultiRunState(
            run_id=run_id,
            dataset_id=dataset_id,
            market_id=market_id,
            top_memory=top_memory,
            bottoms=bottoms,
        )

    def end_run(
        self,
        *,
        trades: List[TradeRecord],
        agent_decisions: List[AgentDecisionRecord],
    ) -> List[ReflectionBelief]:
        if self._run is None:
            return []
        plans = list(self._run.top_memory.iter_plans())
        beliefs = self.reflect_service.reflect(
            memory=self._run.top_memory,
            trades=trades,
            agent_decisions=agent_decisions,
            plan_bundles=plans,
        )
        self._run = None
        return beliefs

    def notify_exit(self, symbol: str) -> None:
        run = self._run
        if run is None:
            return
        run.entry_dates.pop(symbol, None)
        run.last_thesis.pop(symbol, None)
        # 战略 plan 中若仍包含此 symbol，它已被 guard/execution 平掉，
        # 下次 execute 不应再试图 hold —— 直接剔除对应 dual，让下一轮走 replan。
        if run.strategic is not None:
            tpl = run.strategic.template
            kept = [dual for dual in tpl.per_symbol if dual.symbol != symbol]
            if len(kept) != len(tpl.per_symbol):
                run.strategic.template = tpl.model_copy(update={"per_symbol": kept})
                if not kept:
                    # 清空后直接作废整个 plan，强制下次 replan
                    run.strategic = None

    # ------------------------------------------------------------------
    # 持仓守护：guard 使用 Top Agent 最新 plan 的 invalidation
    # ------------------------------------------------------------------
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
        if run is None or run.top_memory.latest_plan() is None:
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
        latest_bundle = run.top_memory.latest_plan()
        assert latest_bundle is not None
        return self.act_service.compute_guard_triggers(
            trade_date=trade_date,
            observation=observation,
            latest_plan=latest_bundle.plan,
        )

    # ------------------------------------------------------------------
    # 核心：decide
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

        bundle: Optional[DatasetBundle] = analysis_context.get("dataset_bundle")
        current_index: Optional[int] = analysis_context.get("current_index")
        if bundle is None or current_index is None:
            raise ValueError("MultiAgentBrain 需要 analysis_context 中提供 dataset_bundle 与 current_index。")
        portfolio_state = analysis_context.get("portfolio_state") or {}
        candidate_pool = candidate_signals[: _candidate_pool_limit(request, len(self.personas))]
        persona_candidates = {
            persona.agent_id: _persona_candidate_subset(
                persona=persona,
                candidate_signals=candidate_pool,
                limit=request.agent_max_candidates,
                bundle=bundle,
                current_index=current_index,
            )
            for persona in self.personas
        }
        top_candidate_subset = _merge_candidate_views(
            persona_candidates=persona_candidates,
            baseline_candidates=candidate_pool,
            limit=max(request.agent_max_candidates, request.max_positions) * 2,
        )

        # ---- 1) 共享 observation（附带 prior_plan_review，给所有 bottom agents 与 top 都用）----
        observation = self.observe_service.observe(
            trade_date=trade_date,
            current_index=current_index,
            bundle=bundle,
            candidate_signals=top_candidate_subset,
            market_context=market_context,
            portfolio_state=portfolio_state,
            previous_observation=run.last_observation,
            entry_dates=run.entry_dates,
            last_thesis_by_symbol=run.last_thesis,
        )
        review = _review_prior_plan(run.top_memory.latest_plan(), observation)
        if review is not None:
            observation = observation.model_copy(update={"prior_plan_review": review})

        policy = _build_policy(request)
        policy["recent_exit_bars"] = _recent_exit_bars(run, current_index)
        benchmark_close = _benchmark_close(bundle, current_index)
        benchmark_daily_return = _benchmark_daily_return(bundle, current_index)
        bottom_benchmark_history = _bottom_benchmark_history(observation, bundle)

        # ---- 2) 每位 bottom agent 独立 plan ----
        raw_bottom_signals: List[BottomAgentSignal] = []
        bottom_plans: Dict[str, PlanDecision] = {}
        bottom_observations: Dict[str, DailyObservation] = {}
        bottom_retrieved: Dict[str, RetrievedMemory] = {}
        for index, persona in enumerate(self.personas):
            state = run.bottoms[persona.agent_id]
            # mark-to-market 影子组合（使用上次 decision 的仓位滚到今天）
            state.virtual.mark_to_market(
                trade_date=trade_date,
                price_history=bundle.price_history,
                current_index=current_index,
                benchmark_history=bottom_benchmark_history,
                benchmark_daily_return=benchmark_daily_return,
            )
            bottom_observation = self.observe_service.observe(
                trade_date=trade_date,
                current_index=current_index,
                bundle=bundle,
                candidate_signals=persona_candidates.get(persona.agent_id, []),
                market_context=market_context,
                portfolio_state=portfolio_state,
                previous_observation=run.last_observation,
                entry_dates=run.entry_dates,
                last_thesis_by_symbol=run.last_thesis,
            )
            if review is not None:
                bottom_observation = bottom_observation.model_copy(update={"prior_plan_review": review})
            retrieved = self.retrieve_service.retrieve(memory=state.memory, observation=bottom_observation)
            persona_seed = None if request.llm_seed is None else request.llm_seed + 10_000 * (index + 1)
            plan = self.plan_service.plan(
                trade_date=trade_date,
                observation=bottom_observation,
                retrieved=retrieved,
                policy=policy,
                model=request.agent_model,
                samples=1,
                temperature=request.self_consistency_temperature,
                seed=persona_seed,
                persona=persona,
            )
            plan = _calibrate_bottom_plan_confidence(plan, persona)
            if self.strict_llm_outputs and plan.used_fallback:
                raise ValueError(f"A股多智能体 bottom agent 失败：{persona.agent_id}: {plan.fallback_reason}")
            bottom_plans[persona.agent_id] = plan
            bottom_observations[persona.agent_id] = bottom_observation
            bottom_retrieved[persona.agent_id] = retrieved
            raw_bottom_signals.append(
                BottomAgentSignal(
                    agent_id=persona.agent_id,
                    agent_label=persona.label,
                    persona_summary=persona.summary,
                    regime_label=plan.regime_label,
                    cash_bias=round(plan.cash_bias, 3),
                    market_view=plan.market_view,
                    summary=plan.summary,
                    confidence=round(plan.confidence, 3),
                    per_symbol=list(plan.per_symbol),
                    virtual=state.virtual.snapshot(),
                    used_fallback=plan.used_fallback,
                )
            )
        bottom_signals = _apply_structured_bottom_game(raw_bottom_signals)
        for signal in bottom_signals:
            state = run.bottoms[signal.agent_id]
            plan = bottom_plans[signal.agent_id].model_copy(
                update={
                    "per_symbol": list(signal.per_symbol),
                    "summary": signal.summary,
                    "confidence": signal.confidence,
                    "cash_bias": signal.cash_bias,
                }
            )
            state.virtual.apply_plan(plan=plan, benchmark_close=benchmark_close)
            state.virtual.update_regime_accuracy(benchmark_close=benchmark_close)
            state.memory.append_working(
                PlanBundle(
                    plan=plan,
                    observation=bottom_observations[signal.agent_id],
                    retrieved=bottom_retrieved[signal.agent_id],
                )
            )
            signal.virtual = state.virtual.snapshot()

        # ---- 3) Top Agent 看见的压缩上下文 ----
        compressed = _compress_context(observation)

        # ---- 4) Top Agent：Plan-and-Execute 双阶段分发 ----
        top_retrieved = self.retrieve_service.retrieve(
            memory=run.top_memory, observation=observation
        )
        replan_trigger = _should_replan(
            strategic=run.strategic,
            current_index=current_index,
            observation=observation,
            bottom_signals=bottom_signals,
        )
        is_replan_phase = not (replan_trigger == "none" and run.strategic is not None)
        if replan_trigger == "none" and run.strategic is not None:
            # Execute 阶段：无 LLM 调用，基于 template + bottom 微调
            top_plan, top_trace = self._execute_template(
                trade_date=trade_date,
                strategic=run.strategic,
                observation=observation,
                bottom_signals=bottom_signals,
                policy=policy,
                current_index=current_index,
            )
        else:
            # Replan 阶段：LLM 制定新战略，写回 StrategicState
            top_plan, top_trace = self._replan_top(
                trade_date=trade_date,
                context=compressed,
                bottom_signals=bottom_signals,
                policy=policy,
                request=request,
                observation=observation,
                replan_trigger=replan_trigger,
            )
        if self.strict_llm_outputs and top_plan.used_fallback:
            raise ValueError(f"A股多智能体 top agent 失败：{top_plan.fallback_reason}")

        if self.top_plan_adjuster is not None:
            top_plan = self.top_plan_adjuster(
                plan=top_plan,
                observation=observation,
                bottom_signals=bottom_signals,
                policy=policy,
            )
        if is_replan_phase:
            run.strategic = _StrategicState(
                plan_id=f"sp_{uuid4().hex[:8]}",
                template=_snap_weights(top_plan, policy),
                issued_on=trade_date,
                issued_current_index=current_index,
                horizon_trade_days=_strategic_horizon(observation),
            )
            top_trace.phase = "replan"
            top_trace.strategic_plan_id = run.strategic.plan_id
            top_trace.strategic_issued_on = run.strategic.issued_on
            top_trace.strategic_days_remaining = run.strategic.horizon_trade_days
            top_trace.replan_trigger = replan_trigger

        # 代码层 credibility gate：Top LLM 可以解释，但不能让长期负 alpha 的 bottom 长期支配资金。
        top_trace.credibility_ranking = _rank_bottom_agents(bottom_signals)
        _assign_influence_weights(bottom_signals, top_trace.credibility_ranking)
        top_plan = _apply_credibility_overlay(
            plan=top_plan,
            observation=observation,
            bottom_signals=bottom_signals,
            ranking=top_trace.credibility_ranking,
            policy=policy,
        )
        if run.strategic is not None:
            run.strategic.template = _snap_weights(top_plan, policy)

        # ---- 5) Act → 真实 AgentDecisionRecord ----
        decision_record = self.act_service.translate(
            trade_date=trade_date,
            request=request,
            observation=observation,
            plan=top_plan,
            candidate_signals=candidate_signals,
            retrieved=top_retrieved,
        )
        # 把多 agent 的辅助信息塞进 record 里，便于前端/分析读取
        decision_record = decision_record.model_copy(
            update={
                "trader_memory": _build_trader_memory(bottom_signals, top_trace),
                "target_weight_source": "multi_agent_brain",
                "constructor_notes": list(decision_record.constructor_notes)
                + _describe_bottom_agents(bottom_signals, top_trace),
                "multi_agent_trace": _build_multi_agent_trace(bottom_signals, top_trace),
            }
        )

        # ---- 6) 更新 top_memory 与 state ----
        run.top_memory.append_working(
            PlanBundle(plan=top_plan, observation=observation, retrieved=top_retrieved)
        )
        run.last_observation = observation
        run.last_thesis = _extract_thesis_views(top_plan)
        currently_held = {h.symbol for h in observation.holdings}
        _update_recent_exits(run, decision_record, observation, current_index, request.rebalance_interval)
        _update_entry_dates(run.entry_dates, decision_record, trade_date, currently_held)
        return decision_record

    # ------------------------------------------------------------------
    # Top Agent 核心：Plan-and-Execute 双阶段
    # ------------------------------------------------------------------
    def _replan_top(
        self,
        *,
        trade_date: date,
        context: CompressedMarketContext,
        bottom_signals: List[BottomAgentSignal],
        policy: Dict[str, Any],
        request: BacktestRequest,
        observation: DailyObservation,
        replan_trigger: str,
    ) -> tuple[PlanDecision, TopAgentDecisionTrace]:
        """战略 Plan 阶段：Top LLM 基于完整 observation + bottom 意见制定 10 交易日战略。"""
        if not self.llm_client.enabled:
            plan = _fallback_top_plan(observation, bottom_signals, "llm_not_configured")
            return plan, TopAgentDecisionTrace(key_reasoning="LLM 未启用，按 alpha 最高 bottom 兜底。")

        system_prompt = self.top_system_prompt_builder()
        user_prompt = self.top_user_prompt_builder(
            context=context,
            observation=observation,
            bottom_signals=bottom_signals,
            policy=policy,
            replan_trigger=replan_trigger,
        )
        seed = (
            None
            if request.llm_seed is None
            else request.llm_seed + trade_date.toordinal()
        )
        temperature = 0.0 if seed is not None else max(0.0, request.self_consistency_temperature)
        try:
            response = self.llm_client.create_chat_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=request.agent_model,
                temperature=temperature,
                max_tokens=4800,
                response_format={"type": "json_object"},
                seed=seed,
            )
        except Exception as exc:
            plan = _fallback_top_plan(observation, bottom_signals, f"llm_error: {exc}")
            return plan, TopAgentDecisionTrace(key_reasoning=f"Top LLM 调用失败：{exc}")

        content = response.get("content", "")
        holding_symbols = {item.symbol for item in observation.holdings}
        opportunity_symbols = {item.symbol for item in observation.opportunities}
        try:
            plan = self.plan_service.parse_payload(
                trade_date=trade_date,
                content=content,
                holding_symbols=holding_symbols,
                opportunity_symbols=opportunity_symbols,
            )
        except Exception as exc:
            plan = _fallback_top_plan(observation, bottom_signals, f"parse_error: {exc}")
            return plan, TopAgentDecisionTrace(key_reasoning=f"Top 解析失败：{exc}")

        trace = _parse_top_trace(content, bottom_signals)
        return plan, trace

    def _execute_template(
        self,
        *,
        trade_date: date,
        strategic: _StrategicState,
        observation: DailyObservation,
        bottom_signals: List[BottomAgentSignal],
        policy: Dict[str, Any],
        current_index: int,
    ) -> tuple[PlanDecision, TopAgentDecisionTrace]:
        """执行阶段：无 LLM 调用，基于最近一次战略 plan 在 bottom 共识上做 ±15% 微调。

        - 对战略 plan 中的每个 dual.symbol：
          * ≥2 bottom bullish (open/add/hold) → weight *= 1.10（上限 policy.max_position_weight）；
          * ≥2 bottom bearish (reduce/exit)   → weight *= 0.85（下限 0.4 × 原权重）；
          * 其它情况保持不变。
        - 不允许 execute 阶段把非零权重调成 0（防"小分歧就清仓"的 whipsaw）。
        - cash_bias 同步微调，bound 在 [template.cash_bias - 0.15, template.cash_bias + 0.15]。
        """
        template = strategic.template
        allow_short = bool(policy.get("allow_short", True))
        bullish = {"open", "add", "hold"}
        bearish = {"reduce", "exit"}
        if allow_short:
            bullish.add("cover")
            bearish.add("short")
        stance_by_symbol: Dict[str, Dict[str, int]] = {}
        for sig in bottom_signals:
            for dual in sig.per_symbol:
                slot = stance_by_symbol.setdefault(dual.symbol, {"bull": 0, "bear": 0})
                if dual.final_stance in bullish:
                    slot["bull"] += 1
                elif dual.final_stance in bearish:
                    slot["bear"] += 1

        new_duals: List[DualThesis] = []
        bullish_tilted = 0
        bearish_tilted = 0
        max_pw = float(policy.get("max_position_weight", 1.0))
        for dual in template.per_symbol:
            if not allow_short and dual.target_weight < 0:
                new_duals.append(dual.model_copy(update={"final_stance": "exit", "target_weight": 0.0}))
                continue
            if dual.final_stance in {"exit", "watch", "pass"} or dual.target_weight == 0:
                new_duals.append(dual)
                continue
            slot = stance_by_symbol.get(dual.symbol, {"bull": 0, "bear": 0})
            new_weight = dual.target_weight
            new_stance = dual.final_stance
            is_short = allow_short and dual.target_weight < 0

            if not is_short:
                # 多头：bull tilt → 加仓，bear tilt → 减仓
                if slot["bull"] >= 2 and slot["bear"] == 0:
                    new_weight = min(max_pw, dual.target_weight * 1.10)
                    bullish_tilted += 1
                elif slot["bear"] >= 2 and slot["bull"] == 0:
                    new_weight = max(dual.target_weight * 0.40, dual.target_weight * 0.85)
                    bearish_tilted += 1
                abs_floor = max(dual.target_weight * 0.30, max_pw * 0.20)
                new_weight = max(new_weight, abs_floor)
            else:
                # 空头：bear tilt → 加空（更负），bull tilt → 减空（向 0 靠近）
                if slot["bear"] >= 2 and slot["bull"] == 0:
                    new_weight = max(-max_pw, dual.target_weight * 1.10)  # 更负 = 加空
                    bearish_tilted += 1
                elif slot["bull"] >= 2 and slot["bear"] == 0:
                    new_weight = min(dual.target_weight * 0.85, dual.target_weight * 0.40)  # 减空
                    bullish_tilted += 1
                # 空头绝对上限（防止空仓缩到太小）
                abs_ceil = min(dual.target_weight * 0.30, -max_pw * 0.20)
                new_weight = min(new_weight, abs_ceil)

            new_duals.append(
                DualThesis(
                    symbol=dual.symbol,
                    bull=dual.bull,
                    bear=dual.bear,
                    final_stance=new_stance,
                    final_confidence=dual.final_confidence,
                    target_weight=round(new_weight, 4),
                    horizon_days=max(3, dual.horizon_days),
                    invalidation_triggers=list(dual.invalidation_triggers),
                    rationale=f"[execute] 沿用 {strategic.plan_id} 战略：{dual.rationale}",
                )
            )

        # cash_bias 微调：bullish tilt 倾向降低现金，bearish 倾向抬高，最多 ±0.15
        cash_delta = 0.05 * (bearish_tilted - bullish_tilted)
        new_cash_bias = max(0.0, min(1.0, template.cash_bias + cash_delta))
        new_cash_bias = max(template.cash_bias - 0.15, min(template.cash_bias + 0.15, new_cash_bias))

        # elapsed 是"从 issued 到现在走了几个交易日"（精确到 bundle index diff）
        elapsed = max(0, current_index - strategic.issued_current_index)
        days_remaining = max(0, strategic.horizon_trade_days - elapsed)
        # 按 rebalance_interval≈5 估算"第几次 execute"
        execute_seq = max(1, elapsed // 5)

        exec_plan = template.model_copy(
            update={
                "trade_date": trade_date,
                "per_symbol": new_duals,
                "cash_bias": round(new_cash_bias, 4),
                "summary": (
                    f"[execute #{execute_seq}|{elapsed}d] 延续战略 {strategic.plan_id}："
                    f"bull_tilt={bullish_tilted} bear_tilt={bearish_tilted}"
                ),
                "used_fallback": False,
                "fallback_reason": None,
            }
        )
        trace = TopAgentDecisionTrace(
            phase="execute",
            strategic_plan_id=strategic.plan_id,
            strategic_issued_on=strategic.issued_on,
            strategic_days_remaining=days_remaining,
            replan_trigger="none",
            key_reasoning=(
                f"Execute：沿用 {strategic.plan_id}（已过 {elapsed}/{strategic.horizon_trade_days} 交易日），"
                f"bull_tilt={bullish_tilted}，bear_tilt={bearish_tilted}。"
            ),
        )
        return exec_plan, trace


# ======================================================================
# 辅助函数
# ======================================================================

def _snap_weights(plan: PlanDecision, policy: Dict[str, Any]) -> PlanDecision:
    """把 Top replan 的战略权重裁剪到执行契约内，不改变 Top 的仓位语义。"""
    max_pw = float(policy.get("max_position_weight", 1.0))
    allow_short = bool(policy.get("allow_short", True))
    new_duals = []
    for dual in plan.per_symbol:
        tw = dual.target_weight
        if dual.final_stance in {"exit", "watch", "pass", "cover"} or tw == 0:
            new_duals.append(dual.model_copy(update={"target_weight": 0.0}))
            continue
        if tw > 0:
            new_duals.append(dual.model_copy(update={"target_weight": round(min(tw, max_pw), 4)}))
        else:
            if allow_short and dual.final_stance == "short":
                new_duals.append(dual.model_copy(update={"target_weight": round(max(tw, -max_pw), 4)}))
            else:
                new_duals.append(dual.model_copy(update={"target_weight": 0.0, "final_stance": "exit"}))
    return plan.model_copy(update={"per_symbol": new_duals})


def _build_policy(request: BacktestRequest) -> Dict[str, Any]:
    market_id = request.market_id.value if isinstance(request.market_id, MarketId) else str(request.market_id)
    return {
        "max_positions": request.max_positions,
        "max_position_weight": request.max_position_weight,
        "max_gross_exposure": request.max_gross_exposure,
        "rebalance_interval": request.rebalance_interval,
        "market_id": market_id,
        "allow_short": market_id != MarketId.A_SHARE.value,
    }


def _recent_exit_bars(run: _MultiRunState, current_index: int) -> Dict[str, int]:
    return {
        symbol: max(0, current_index - exit_index)
        for symbol, exit_index in run.recent_exit_indices.items()
    }


def _update_recent_exits(
    run: _MultiRunState,
    decision: AgentDecisionRecord,
    observation: DailyObservation,
    current_index: int,
    rebalance_interval: int,
) -> None:
    held_symbols = {item.symbol for item in observation.holdings}
    target_symbols = set(decision.target_weights.keys())
    explicit_exits = {intent.symbol for intent in decision.trade_intents if intent.action in {"exit", "cover"}}
    dropped_holdings = held_symbols - target_symbols
    for symbol in explicit_exits | dropped_holdings:
        run.recent_exit_indices[symbol] = current_index
    for symbol in target_symbols:
        run.recent_exit_indices.pop(symbol, None)
    max_age = max(10, rebalance_interval * 3)
    expired = [
        symbol
        for symbol, exit_index in run.recent_exit_indices.items()
        if current_index - exit_index > max_age
    ]
    for symbol in expired:
        run.recent_exit_indices.pop(symbol, None)


def _candidate_pool_limit(request: BacktestRequest, persona_count: int) -> int:
    return max(request.max_positions, min(80, request.agent_max_candidates * max(1, persona_count)))


def _calibrate_bottom_plan_confidence(plan: PlanDecision, persona: AgentPersona) -> PlanDecision:
    """Normalize each bottom trader's confidence onto a comparable evidence scale."""
    new_duals = [_calibrate_dual_confidence(dual, persona) for dual in plan.per_symbol]
    material = [dual.final_confidence for dual in new_duals if dual.final_stance in {"open", "add", "hold", "reduce", "exit"}]
    confidence = plan.confidence
    if material:
        confidence = round(sum(material) / len(material), 4)
    return plan.model_copy(update={"per_symbol": new_duals, "confidence": confidence})


def _calibrate_dual_confidence(dual: DualThesis, persona: AgentPersona) -> DualThesis:
    positive = dual.final_stance in {"open", "add", "hold"}
    negative = dual.final_stance in {"reduce", "exit", "watch", "pass"}
    bull_conf = max(0.0, min(1.0, float(dual.bull.confidence)))
    bear_conf = max(0.0, min(1.0, float(dual.bear.confidence)))
    margin = bull_conf - bear_conf if positive else bear_conf - bull_conf if negative else 0.0
    evidence_count = (
        len(dual.bull.key_evidence)
        + len(dual.bear.key_evidence)
        + len(dual.invalidation_triggers)
    )
    evidence_density = min(1.0, evidence_count / 5)
    action_bonus = 0.05 if dual.target_weight > 0 and positive else 0.0
    invalidation_bonus = 0.05 if dual.invalidation_triggers else 0.0
    contradiction_penalty = 0.06 * min(2, len(dual.bull.contradicts) + len(dual.bear.contradicts))
    style_fit = _persona_style_fit(dual, persona)
    calibrated = (
        0.42
        + 0.32 * max(-0.2, min(1.0, margin))
        + 0.12 * evidence_density
        + action_bonus
        + invalidation_bonus
        + style_fit
        - contradiction_penalty
    )
    if positive and bull_conf <= bear_conf:
        calibrated = min(calibrated, 0.58)
    if negative and bear_conf <= bull_conf and not _dual_text_has_marker(dual):
        calibrated = min(calibrated, 0.58)
    if persona.agent_id == "catalyst" and positive and not _dual_has_strong_event_evidence(dual):
        calibrated = min(calibrated, 0.60)
    if _dual_text_has_marker(dual) and negative:
        calibrated = max(calibrated, 0.68)
    return dual.model_copy(update={"final_confidence": round(max(0.25, min(0.92, calibrated)), 4)})


def _persona_style_fit(dual: DualThesis, persona: AgentPersona) -> float:
    text = _dual_text(dual)
    if persona.agent_id == "trend":
        markers = ("momentum", "trend", "ma20", "ma50", "return_20d", "return_60d")
    elif persona.agent_id == "quality":
        markers = ("quality_state", "valuation_state", "roe", "cashflow", "估值", "质量")
    elif persona.agent_id == "catalyst":
        markers = ("event_readiness", "recent_event_score", "lead_event_type", "forecast", "earnings", "catalyst", "催化")
    elif persona.agent_id == "rebound":
        markers = ("return_5d", "return_20d", "close_vs_ma20", "baseline_score_percentile", "修复", "反弹")
    else:
        markers = ()
    hits = sum(1 for marker in markers if marker.lower() in text)
    return min(0.08, hits * 0.025)


def _dual_has_strong_event_evidence(dual: DualThesis) -> bool:
    text = _dual_text(dual)
    strong_markers = (
        "active_catalyst",
        "forecast",
        "express",
        "earnings",
        "material_contract",
        "regulation_policy",
        "recent_event_score",
        "lead_event_type",
    )
    weak_only = ("dividend" in text or "disclosure" in text) and not any(
        marker in text for marker in strong_markers[:6]
    )
    return any(marker in text for marker in strong_markers) and not weak_only


def _dual_text(dual: DualThesis) -> str:
    return " ".join(
        [
            dual.rationale,
            *dual.bull.key_evidence,
            *dual.bear.key_evidence,
            *dual.bull.contradicts,
            *dual.bear.contradicts,
            *dual.invalidation_triggers,
        ]
    ).lower()


def _persona_candidate_subset(
    *,
    persona: AgentPersona,
    candidate_signals: List[CandidateSignal],
    limit: int,
    bundle: DatasetBundle,
    current_index: int,
) -> List[CandidateSignal]:
    def score(signal: CandidateSignal) -> float:
        factors = signal.factor_scores or {}
        if persona.agent_id == "trend":
            return (
                1.3 * factors.get("momentum", 0.0)
                + 1.2 * factors.get("trend", 0.0)
                + 0.5 * factors.get("turnover", 0.0)
                + 0.2 * signal.baseline_score_percentile
            )
        if persona.agent_id == "quality":
            return (
                1.2 * factors.get("quality", 0.0)
                + 1.0 * factors.get("cashflow", 0.0)
                + 0.8 * factors.get("value", 0.0)
                + 0.5 * factors.get("low_vol", 0.0)
                + 0.2 * signal.baseline_score_percentile
            )
        if persona.agent_id == "catalyst":
            return (
                0.45 * min(4, signal.recent_event_count)
                + 0.8 * factors.get("growth", 0.0)
                + 0.5 * factors.get("momentum", 0.0)
                + 0.3 * factors.get("turnover", 0.0)
                + 0.2 * signal.baseline_score_percentile
            )
        if persona.agent_id == "rebound":
            return (
                1.0 * _repair_score(signal.symbol, bundle, current_index)
                + 0.8 * factors.get("value", 0.0)
                + 0.7 * factors.get("quality", 0.0)
                + 0.5 * factors.get("low_vol", 0.0)
                + 0.4 * signal.baseline_score_percentile
            )
        return signal.total_score

    ranked = sorted(
        candidate_signals,
        key=lambda item: (score(item), item.baseline_score_percentile, -float(item.baseline_rank or 10_000)),
        reverse=True,
    )
    return ranked[:limit]


def _merge_candidate_views(
    *,
    persona_candidates: Dict[str, List[CandidateSignal]],
    baseline_candidates: List[CandidateSignal],
    limit: int,
) -> List[CandidateSignal]:
    by_symbol = {item.symbol: item for item in baseline_candidates}
    ordered: List[CandidateSignal] = []
    seen: set[str] = set()
    for item in baseline_candidates[: max(1, limit // 2)]:
        ordered.append(item)
        seen.add(item.symbol)
    for rows in persona_candidates.values():
        for item in rows:
            if item.symbol in seen:
                continue
            ordered.append(by_symbol.get(item.symbol, item))
            seen.add(item.symbol)
            if len(ordered) >= limit:
                return ordered
    return ordered[:limit]


def _repair_score(symbol: str, bundle: DatasetBundle, current_index: int) -> float:
    history = bundle.price_history.get(symbol) or []
    if current_index >= len(history) or current_index <= 0:
        return 0.0
    ret_5 = _history_return(history, current_index, 5)
    ret_20 = _history_return(history, current_index, 20)
    ma20 = _average_history_close(history, current_index, 20)
    close = float(history[current_index].close)
    close_vs_ma20 = close / ma20 - 1 if ma20 > 0 else 0.0
    score = 0.0
    if ret_20 < 0 or close_vs_ma20 < 0:
        score += 0.45
    if ret_5 > 0:
        score += min(0.35, ret_5 * 4.0)
    if close_vs_ma20 > -0.03:
        score += 0.2
    return score


def _history_return(history: List[DailyBar], current_index: int, lookback: int) -> float:
    if current_index <= 0:
        return 0.0
    start = max(0, current_index - lookback)
    base = float(history[start].close)
    close = float(history[current_index].close)
    if base <= 0:
        return 0.0
    return close / base - 1


def _average_history_close(history: List[DailyBar], current_index: int, window: int) -> float:
    start = max(0, current_index - window + 1)
    values = [float(item.close) for item in history[start : current_index + 1] if item.close > 0]
    return sum(values) / len(values) if values else 0.0


def _apply_structured_bottom_game(signals: List[BottomAgentSignal]) -> List[BottomAgentSignal]:
    """Bottom 层的结构化意见竞争。

    先保留每个 bottom 的独立 proposal，再让其它风格的强反对票约束其仓位。
    这是策略层博弈，不是错误兜底：只基于 bottom 已经给出的 bull/bear 证据和置信度改写。
    """
    vote_map = _bottom_vote_map(signals)
    budget_map = _bottom_game_budget_map(signals)
    adjusted_signals: List[BottomAgentSignal] = []
    for signal in signals:
        changed: List[str] = []
        confirmed: List[str] = []
        new_duals: List[DualThesis] = []
        for dual in signal.per_symbol:
            if dual.final_stance not in {"open", "add"} or dual.target_weight <= 0:
                new_duals.append(dual)
                continue
            votes = vote_map.get(dual.symbol, {})
            support_agents = [aid for aid in votes.get("support_agents", []) if aid != signal.agent_id]
            hard_reject_agents = [aid for aid in votes.get("hard_reject_agents", []) if aid != signal.agent_id]
            risk_veto_agents = [aid for aid in votes.get("risk_veto_agents", []) if aid != signal.agent_id]
            support_count = len(support_agents) + 1
            support_budget = budget_map.get(signal.agent_id, 0.0) + sum(budget_map.get(aid, 0.0) for aid in support_agents)
            hard_reject_budget = sum(budget_map.get(aid, 0.0) for aid in hard_reject_agents)
            risk_veto_budget = sum(budget_map.get(aid, 0.0) for aid in risk_veto_agents)
            if risk_veto_agents and (
                support_count < 2 or risk_veto_budget >= support_budget * 1.08
            ):
                changed.append(f"{dual.symbol}:risk_veto")
                new_duals.append(
                    dual.model_copy(
                        update={
                            "final_stance": "watch",
                            "target_weight": 0.0,
                            "horizon_days": 0,
                            "rationale": f"game challenge risk_veto by {','.join(risk_veto_agents[:2])}",
                        }
                    )
                )
            elif hard_reject_agents and (
                len(hard_reject_agents) > support_count
                or hard_reject_budget >= support_budget * 1.12
            ):
                changed.append(f"{dual.symbol}:hard_reject")
                new_duals.append(
                    dual.model_copy(
                        update={
                            "final_stance": "watch",
                            "target_weight": 0.0,
                            "horizon_days": 0,
                            "rationale": f"game challenge hard_reject by {','.join(hard_reject_agents[:2])}",
                        }
                    )
                )
            elif support_agents and not hard_reject_agents and not risk_veto_agents:
                confirmed.append(dual.symbol)
                confirmation_bonus = min(0.08, 0.04 + 0.06 * sum(budget_map.get(aid, 0.0) for aid in support_agents))
                new_duals.append(
                    dual.model_copy(
                        update={
                            "final_confidence": round(min(1.0, dual.final_confidence + confirmation_bonus), 4),
                            "rationale": f"game confirmed by {','.join(support_agents[:2])}: {dual.rationale}"[:180],
                        }
                    )
                )
            else:
                new_duals.append(dual)
        summary = signal.summary
        game_bits: List[str] = []
        if changed:
            game_bits.append("blocked " + ",".join(changed[:3]))
        if confirmed:
            game_bits.append("confirmed " + ",".join(confirmed[:3]))
        if game_bits:
            summary = (summary + " | game: " + "; ".join(game_bits))[:180]
        adjusted_signals.append(signal.model_copy(update={"per_symbol": new_duals, "summary": summary}))
    return adjusted_signals


def _bottom_game_budget_map(signals: List[BottomAgentSignal]) -> Dict[str, float]:
    raw: Dict[str, float] = {}
    for signal in signals:
        virtual = signal.virtual
        score = (
            1.0
            + 2.0 * virtual.alpha_30d
            + 1.0 * virtual.alpha_7d
            + 0.5 * virtual.alpha_total
            + 0.15 * max(0.0, virtual.in_market_ratio)
        )
        raw[signal.agent_id] = max(0.20, min(1.80, score))
    total = sum(raw.values())
    if total <= 0:
        return {signal.agent_id: 1.0 / max(1, len(signals)) for signal in signals}
    return {agent_id: value / total for agent_id, value in raw.items()}


def _bottom_vote_map(signals: List[BottomAgentSignal]) -> Dict[str, Dict[str, List[str]]]:
    votes: Dict[str, Dict[str, List[str]]] = {}
    for signal in signals:
        for dual in signal.per_symbol:
            slot = votes.setdefault(
                dual.symbol,
                {"support_agents": [], "soft_reject_agents": [], "hard_reject_agents": [], "risk_veto_agents": []},
            )
            if dual.final_stance in {"open", "add", "hold"}:
                slot["support_agents"].append(signal.agent_id)
            elif dual.final_stance in {"watch", "pass", "reduce", "exit"}:
                if _is_game_hard_reject(signal.agent_id, dual):
                    slot["hard_reject_agents"].append(signal.agent_id)
                else:
                    slot["soft_reject_agents"].append(signal.agent_id)
            if _is_game_risk_veto(signal.agent_id, dual):
                slot["risk_veto_agents"].append(signal.agent_id)
    return votes


def _is_game_hard_reject(agent_id: str, dual: DualThesis) -> bool:
    if dual.final_stance not in {"watch", "pass", "reduce", "exit"}:
        return False
    return dual.final_confidence >= 0.65 or _is_game_risk_veto(agent_id, dual)


def _is_game_risk_veto(agent_id: str, dual: DualThesis) -> bool:
    if dual.final_stance not in {"watch", "pass", "reduce", "exit"}:
        return False
    if _dual_text_has_marker(dual):
        return True
    return agent_id == "quality" and dual.final_confidence >= 0.65


def _dual_text_has_marker(dual: DualThesis) -> bool:
    text = " ".join(
        [
            dual.rationale,
            *dual.bear.key_evidence,
            *dual.bull.contradicts,
            *dual.invalidation_triggers,
        ]
    ).lower()
    return any(
        marker in text
        for marker in (
            "quality_state=fragile_quality",
            "valuation_state=demanding",
            "crowding_risk=crowded",
            "event_readiness=thin_catalyst",
            "recent_event_score<=0",
            "recent_event_score <= 0",
        )
    )


def _strategic_horizon(observation: DailyObservation) -> int:
    return 10 if _is_single_symbol_mode(observation) else 20


def _is_single_symbol_mode(observation: DailyObservation) -> bool:
    symbols = {item.symbol for item in observation.holdings} | {
        item.symbol for item in observation.opportunities
    }
    return len(symbols) == 1


def _bottom_benchmark_history(observation: DailyObservation, bundle: DatasetBundle) -> List[DailyBar]:
    symbols = {item.symbol for item in observation.holdings} | {
        item.symbol for item in observation.opportunities
    }
    if len(symbols) == 1:
        symbol = next(iter(symbols))
        return bundle.price_history.get(symbol) or bundle.benchmark_history
    return bundle.benchmark_history


def _bottom_credibility_score(sig: BottomAgentSignal) -> float:
    """代码层可信度：用中长期 alpha 压过 LLM meta ranking，Regime 只保留风险预算角色。"""
    v = sig.virtual
    score = (
        1.8 * v.alpha_30d
        + 0.8 * v.alpha_7d
        + 0.7 * v.alpha_total
        + 0.35 * v.total_return
        + 0.2 * v.return_30d
    )
    if v.in_market_ratio < 0.2:
        score -= 0.05
    if v.total_return > 0:
        score += 0.03
    if v.alpha_total < -0.20 and v.alpha_30d < 0:
        score -= 0.08
    if sig.agent_id == "regime":
        # Regime 是风险预算器，不再作为个股方向交易员支配 Top。
        score -= 0.18
        score += 0.05 * max(0.0, v.regime_accuracy - 0.5)
    return round(score, 6)


def _rank_bottom_agents(bottom_signals: List[BottomAgentSignal]) -> List[str]:
    if not bottom_signals:
        return []
    directional = [sig for sig in bottom_signals if sig.agent_id != "regime"]
    regime = [sig for sig in bottom_signals if sig.agent_id == "regime"]
    ordered = sorted(directional, key=lambda sig: (_bottom_credibility_score(sig), sig.virtual.alpha_total), reverse=True)
    ordered.extend(sorted(regime, key=lambda sig: (_bottom_credibility_score(sig), sig.virtual.regime_accuracy), reverse=True))
    return [sig.agent_id for sig in ordered]


def _assign_influence_weights(bottom_signals: List[BottomAgentSignal], ranking: List[str]) -> None:
    """把 Regime 固定为小权重风险参考，其余资金影响力给方向型 bottom。"""
    signal_map = {sig.agent_id: sig for sig in bottom_signals}
    for sig in bottom_signals:
        sig.influence_weight = 0.0
    directional = [aid for aid in ranking if aid in signal_map and aid != "regime"]
    regime_present = "regime" in signal_map
    regime_weight = 0.12 if regime_present else 0.0
    remaining = 1.0 - regime_weight
    if directional:
        dir_sigs = [signal_map[aid] for aid in directional]
        # 全员虚拟 alpha_30d 为负时，排名噪声大 → 方向型影响力均分，避免「亏最少」支配 Top。
        if len(dir_sigs) >= 2 and all(sig.virtual.alpha_30d < 0 for sig in dir_sigs):
            share = remaining / len(directional)
            for aid in directional:
                signal_map[aid].influence_weight = round(share, 3)
        else:
            denom = sum(range(1, len(directional) + 1))
            for rank, aid in enumerate(directional):
                signal_map[aid].influence_weight = round(remaining * (len(directional) - rank) / denom, 3)
    if regime_present:
        signal_map["regime"].influence_weight = round(regime_weight, 3)


def _apply_credibility_overlay(
    *,
    plan: PlanDecision,
    observation: DailyObservation,
    bottom_signals: List[BottomAgentSignal],
    ranking: List[str],
    policy: Dict[str, Any],
) -> PlanDecision:
    """Top plan 的轻量代码层校准：不重写策略，只修正明显的信用错配与过度降仓。"""
    if not plan.per_symbol:
        return plan
    max_pw = float(policy.get("max_position_weight", 1.0))
    allow_short = bool(policy.get("allow_short", True))
    signal_map = {sig.agent_id: sig for sig in bottom_signals}
    top_directional = next((aid for aid in ranking if aid != "regime" and aid in signal_map), "")
    ranked_score = _bottom_credibility_score(signal_map[top_directional]) if top_directional else 0.0
    market = observation.market_trajectory
    constructive_market = (
        observation.regime_hint == "risk_on"
        or market.benchmark_20d > 0.03
        or market.benchmark_60d > 0.05
    )
    weak_market = observation.regime_hint == "defensive" and market.benchmark_20d < 0

    directional_signals = [sig for sig in bottom_signals if sig.agent_id != "regime"]
    all_directional_alpha_neg = bool(
        directional_signals
        and all(sig.virtual.alpha_30d < 0 for sig in directional_signals)
    )
    weak_rank_threshold = -0.18 if all_directional_alpha_neg else -0.12
    bullish = {"open", "add", "hold"}
    bearish = {"reduce", "exit", "short"}
    new_duals: List[DualThesis] = []
    notes: List[str] = []
    for dual in plan.per_symbol:
        symbol_votes = [
            d
            for sig in directional_signals
            for d in sig.per_symbol
            if d.symbol == dual.symbol
        ]
        bull_votes = sum(1 for d in symbol_votes if d.final_stance in bullish)
        bear_votes = sum(1 for d in symbol_votes if d.final_stance in bearish)
        has_directional_short = any(d.final_stance == "short" for d in symbol_votes)
        target = dual.target_weight
        stance = dual.final_stance

        if target > 0 and stance in bullish:
            # 牛市/反弹段，若方向型 bottom 没有明确看空，避免 Top 把有效多头压成低仓位。
            if constructive_market and bear_votes == 0 and bull_votes >= 1:
                floor = max_pw * (0.55 if bull_votes >= 2 else 0.42)
                if target < floor:
                    target = floor
                    notes.append(f"{dual.symbol}: credibility floor long->{target:.2f}")
            # 若 Top 第一名方向 agent 其实长期负 alpha，不允许它把 2 家看多压到很低。
            if bull_votes >= 2 and ranked_score < weak_rank_threshold and target < max_pw * 0.50:
                target = max_pw * 0.50
                notes.append(f"{dual.symbol}: weak top-ranked agent cannot underweight consensus")
        elif target < 0 and stance == "short":
            if not allow_short or not weak_market or not has_directional_short:
                target = 0.0
                stance = "exit"
                notes.append(f"{dual.symbol}: short blocked by credibility overlay")
            elif bull_votes > bear_votes:
                target = 0.0
                stance = "exit"
                notes.append(f"{dual.symbol}: short covered by bullish directional votes")

        new_duals.append(dual.model_copy(update={"target_weight": round(target, 4), "final_stance": stance}))

    if not notes:
        return plan
    return plan.model_copy(
        update={
            "per_symbol": new_duals,
            "summary": f"{plan.summary} | credibility_overlay: {'; '.join(notes[:2])}"[:180],
        }
    )


def _benchmark_close(bundle: DatasetBundle, current_index: int) -> float:
    history = bundle.benchmark_history
    if not history or current_index >= len(history):
        return 0.0
    return float(history[current_index].close)


def _benchmark_daily_return(bundle: DatasetBundle, current_index: int) -> float:
    history = bundle.benchmark_history
    if not history or current_index <= 0 or current_index >= len(history):
        return 0.0
    prev_close = float(history[current_index - 1].close)
    curr_close = float(history[current_index].close)
    if prev_close <= 0 or curr_close <= 0:
        return 0.0
    return (curr_close - prev_close) / prev_close


def _compress_context(observation: DailyObservation) -> CompressedMarketContext:
    holdings = [
        HoldingDigest(
            symbol=item.symbol,
            industry=item.industry,
            weight=round(item.weight, 4),
            days_held=item.days_held,
            unrealized_return=round(item.unrealized_return, 4),
            drawdown_from_peak=round(item.drawdown_from_peak, 4),
            trend_tag=item.trend_tag,
        )
        for item in observation.holdings
    ]
    opportunities = [
        OpportunityDigest(
            symbol=item.symbol,
            industry=item.industry,
            rank_score=round(item.rank_score, 3),
            trend_tag=item.trend_tag,
            event_readiness=item.event_readiness,
        )
        for item in observation.opportunities
    ]
    return CompressedMarketContext(
        trade_date=observation.trade_date,
        regime_hint=observation.regime_hint,
        market_trajectory=observation.market_trajectory,
        portfolio=observation.portfolio,
        holdings=holdings,
        opportunities=opportunities,
        prior_plan_review=observation.prior_plan_review,
    )


def _should_replan(
    *,
    strategic: Optional[_StrategicState],
    current_index: int,
    observation: DailyObservation,
    bottom_signals: List[BottomAgentSignal],
) -> str:
    """判定本日是否需要 Top 重新制定战略，返回触发原因（'none'=无需 replan）。

    触发条件（按优先级）：
      1. cold_start：首次；
      2. expired：超过 horizon（单股模式为 10 个交易日）；
      3. majority_flip（加权版 + 二次确认）：template 持仓上，按 alpha_30d 加权后空方票数 > 多方票数
         时先记入 pending；**下一调仓日**若该标的仍满足翻转，才触发 replan（减少震荡 whipsaw）。
         risk_veto_flip 仍为单次敏感。
      4. new_opportunity：≥2 家 bottom 连续 2 次 rebalance 看多 template 未持仓的标的；
         单股空仓战略下，≥2 家当日看多即触发，避免现金 plan 长时间错过唯一资产。
         （注意：invalidation 已移除——drawdown 保护由 backtest 的 holding_guard 负责，
          让 P&E 专注于机会管理而非双重风控。）
    """
    if strategic is None:
        return "cold_start"
    elapsed = current_index - strategic.issued_current_index
    if elapsed >= strategic.horizon_trade_days:
        return "expired"

    single_symbol_mode = _is_single_symbol_mode(observation)
    bullish = {"open", "add", "hold", "cover"}
    bearish = {"reduce", "exit", "short"}
    template_held = {
        dual.symbol for dual in strategic.template.per_symbol
        if dual.target_weight != 0 and dual.final_stance not in {"exit", "watch", "pass"}
    }
    template_long = {
        dual.symbol for dual in strategic.template.per_symbol
        if dual.target_weight > 0 and dual.final_stance in bullish
    }
    template_short = {
        dual.symbol for dual in strategic.template.per_symbol
        if dual.target_weight < 0 and dual.final_stance == "short"
    }

    # majority_flip（alpha 加权）+ 二次确认：
    # 需在**连续两个调仓日**均出现同向加权翻转时才 replan，减少震荡市 whipsaw。
    # risk_veto_flip 仍保持单次敏感（质量/风险否决应较快响应）。
    if bottom_signals and template_held and strategic is not None:
        ranked_ids = _rank_bottom_agents(bottom_signals)
        directional_ids = [aid for aid in ranked_ids if aid != "regime"]
        vote_weights = {
            aid: (len(directional_ids) - rank)
            for rank, aid in enumerate(directional_ids)
        }
        if any(sig.agent_id == "regime" for sig in bottom_signals):
            vote_weights["regime"] = 1

        held_keys = {f"L:{s}" for s in template_long} | {f"S:{s}" for s in template_short}
        for key in list(strategic.pending_majority_flip.keys()):
            if key not in held_keys:
                del strategic.pending_majority_flip[key]

        majority_flip_confirm = False
        for symbol in template_long:
            bull_votes = bear_votes = 0
            risk_veto_count = 0
            for sig in bottom_signals:
                w = vote_weights.get(sig.agent_id, 1)
                for dual in sig.per_symbol:
                    if dual.symbol == symbol:
                        if dual.final_stance in bullish:
                            bull_votes += w
                        elif dual.final_stance in bearish:
                            bear_votes += w
                        if _is_game_risk_veto(sig.agent_id, dual):
                            risk_veto_count += 1
            if risk_veto_count > 0 and bull_votes < 2:
                strategic.pending_majority_flip.pop(f"L:{symbol}", None)
                return "risk_veto_flip"
            flip_key = f"L:{symbol}"
            if bear_votes > bull_votes:
                first_idx = strategic.pending_majority_flip.get(flip_key)
                if first_idx is None:
                    strategic.pending_majority_flip[flip_key] = current_index
                elif current_index > first_idx:
                    majority_flip_confirm = True
                    break
            else:
                strategic.pending_majority_flip.pop(flip_key, None)

        if not majority_flip_confirm:
            for symbol in template_short:
                bull_votes = bear_votes = 0
                for sig in bottom_signals:
                    w = vote_weights.get(sig.agent_id, 1)
                    for dual in sig.per_symbol:
                        if dual.symbol == symbol:
                            if dual.final_stance in bullish:
                                bull_votes += w
                            elif dual.final_stance in bearish:
                                bear_votes += w
                flip_key = f"S:{symbol}"
                if bull_votes > bear_votes:
                    first_idx = strategic.pending_majority_flip.get(flip_key)
                    if first_idx is None:
                        strategic.pending_majority_flip[flip_key] = current_index
                    elif current_index > first_idx:
                        majority_flip_confirm = True
                        break
                else:
                    strategic.pending_majority_flip.pop(flip_key, None)

        if majority_flip_confirm:
            strategic.pending_majority_flip.clear()
            return "majority_flip"

    # new_opportunity：连续 2 次 rebalance ≥2 家看多/看空未持仓标的，再触发 replan
    new_sym_bullish: Dict[str, int] = {}
    new_sym_bearish: Dict[str, int] = {}
    for sig in bottom_signals:
        for dual in sig.per_symbol:
            if dual.symbol not in template_held and dual.final_stance in bullish:
                new_sym_bullish[dual.symbol] = new_sym_bullish.get(dual.symbol, 0) + 1
            if dual.symbol not in template_held and dual.final_stance == "short":
                new_sym_bearish[dual.symbol] = new_sym_bearish.get(dual.symbol, 0) + 1
    hot_syms = {sym for sym, cnt in new_sym_bullish.items() if cnt >= 2}
    hot_syms |= {sym for sym, cnt in new_sym_bearish.items() if cnt >= 1 and single_symbol_mode}
    if hot_syms:
        if single_symbol_mode and not template_held:
            return "new_opportunity"
        for sym in hot_syms:
            if sym in strategic.opportunity_seen and (current_index - strategic.opportunity_seen[sym]) <= 10:
                return "new_opportunity"
            if sym not in strategic.opportunity_seen:
                strategic.opportunity_seen[sym] = current_index
    else:
        for s in [k for k in list(strategic.opportunity_seen) if k not in hot_syms]:
            del strategic.opportunity_seen[s]
    return "none"


def _parse_top_trace(content: str, bottom_signals: List[BottomAgentSignal]) -> TopAgentDecisionTrace:
    """从 top LLM JSON 的 meta 段解析推理留痕；缺失时按 alpha_30d 降序兜底。

    改用 alpha_30d（相对基准的 30 日超额）作为 credibility 主排序键——
    绝对收益会奖励"空仓派"，alpha 会惩罚空仓派。这与 VirtualPortfolio 的治根改动对齐。
    """
    import json

    try:
        payload = json.loads(_strip_fence(content))
    except Exception:
        payload = {}
    meta = payload.get("meta") or {}
    ranking = [str(item) for item in (meta.get("credibility_ranking") or []) if str(item)]
    if not ranking:
        ranking = _rank_bottom_agents(bottom_signals)
    return TopAgentDecisionTrace(
        credibility_ranking=ranking[:5],
        consensus_symbols=[str(item) for item in (meta.get("consensus_symbols") or [])][:8],
        divergence_symbols=[str(item) for item in (meta.get("divergence_symbols") or [])][:8],
        key_reasoning=str(meta.get("key_reasoning") or "").strip()[:180],
    )


def _fallback_top_plan(
    observation: DailyObservation,
    bottom_signals: List[BottomAgentSignal],
    reason: str,
) -> PlanDecision:
    """Top LLM 失败时：优先选"最近 7 天虚拟收益最高"的 bottom 作为代理 plan。"""
    if bottom_signals:
        ranking = _rank_bottom_agents(bottom_signals)
        best = next((sig for aid in ranking for sig in bottom_signals if sig.agent_id == aid), bottom_signals[0])
        return PlanDecision(
            trade_date=observation.trade_date,
            regime_label=best.regime_label or "selective",
            market_view=best.market_view,
            cash_bias=best.cash_bias,
            per_symbol=list(best.per_symbol),
            summary=f"[Top 回退→{best.agent_label}] {best.summary}",
            confidence=round(best.confidence * 0.7, 4),
            used_fallback=True,
            fallback_reason=reason,
        )
    # 最坏情况：直接全 hold/pass
    per_symbol = [
        DualThesis(
            symbol=item.symbol,
            bull=ThesisBranch(stance="bull", confidence=0.0),
            bear=ThesisBranch(stance="bear", confidence=0.0),
            final_stance="hold",
            final_confidence=0.3,
            target_weight=round(item.weight, 4),
            horizon_days=10,
            invalidation_triggers=item.prior_invalidation or [],
            rationale="top fallback hold",
        )
        for item in observation.holdings
    ]
    return PlanDecision(
        trade_date=observation.trade_date,
        regime_label="selective",
        market_view="全体 agent 失败，维持现状。",
        cash_bias=0.5,
        per_symbol=per_symbol,
        summary=f"Top 回退（{reason}）",
        confidence=0.1,
        used_fallback=True,
        fallback_reason=reason,
    )


def _build_trader_memory(
    bottom_signals: List[BottomAgentSignal],
    trace: TopAgentDecisionTrace,
) -> TraderMemorySnapshot:
    lessons = [
        f"{sig.agent_label}: cred={_bottom_credibility_score(sig):+.3f}, "
        f"alpha30={sig.virtual.alpha_30d:+.2%}, "
        f"7d={sig.virtual.return_7d:+.2%}, regime_acc={sig.virtual.regime_accuracy:.2f}, "
        f"stance_diversity={len({d.final_stance for d in sig.per_symbol})}"
        for sig in bottom_signals
    ]
    if trace.key_reasoning:
        lessons.append(f"[TOP] {trace.key_reasoning}")
    return TraderMemorySnapshot(
        focus_symbols=trace.consensus_symbols[:6],
        open_theses={sig.agent_id: sig.summary for sig in bottom_signals if sig.summary},
        lessons=lessons[:8],
        caution_flags=trace.divergence_symbols[:6],
    )


def _build_multi_agent_trace(
    signals: List[BottomAgentSignal],
    trace: TopAgentDecisionTrace,
) -> MultiAgentTrace:
    ranking = {aid: rank for rank, aid in enumerate(trace.credibility_ranking)}
    views: List[MultiAgentBottomView] = []
    for sig in signals:
        stance_counts: Dict[str, int] = {}
        for dual in sig.per_symbol:
            stance_counts[dual.final_stance] = stance_counts.get(dual.final_stance, 0) + 1
        top_picks = [
            {
                "symbol": dual.symbol,
                "final_stance": dual.final_stance,
                "final_confidence": round(dual.final_confidence, 3),
                "target_weight": round(dual.target_weight, 4),
                "horizon_days": int(dual.horizon_days),
                "rationale": (dual.rationale or "")[:140],
            }
            for dual in sorted(
                sig.per_symbol, key=lambda d: (-abs(d.target_weight), -d.final_confidence)
            )[:4]
        ]
        views.append(
            MultiAgentBottomView(
                agent_id=sig.agent_id,
                agent_label=sig.agent_label,
                persona_summary=sig.persona_summary,
                regime_label=sig.regime_label,
                cash_bias=float(sig.cash_bias),
                confidence=float(sig.confidence),
                market_view=sig.market_view,
                summary=sig.summary,
                virtual_total_return=float(sig.virtual.total_return),
                virtual_return_7d=float(sig.virtual.return_7d),
                virtual_return_30d=float(sig.virtual.return_30d),
                virtual_sharpe_7d=float(sig.virtual.sharpe_7d),
                virtual_max_drawdown=float(sig.virtual.max_drawdown),
                virtual_alpha_total=float(sig.virtual.alpha_total),
                virtual_alpha_7d=float(sig.virtual.alpha_7d),
                virtual_alpha_30d=float(sig.virtual.alpha_30d),
                in_market_ratio=float(sig.virtual.in_market_ratio),
                regime_accuracy=float(sig.virtual.regime_accuracy),
                position_count=int(sig.virtual.position_count),
                influence_weight=float(sig.influence_weight),
                used_fallback=bool(sig.used_fallback),
                stance_distribution=stance_counts,
                top_picks=top_picks,
            )
        )
    # 按可信度排序（没排进 ranking 的放最后）
    views.sort(key=lambda v: ranking.get(v.agent_id, 99))
    top_trace_view = TopTraceView(
        phase=trace.phase,
        strategic_plan_id=trace.strategic_plan_id,
        strategic_issued_on=trace.strategic_issued_on,
        strategic_days_remaining=trace.strategic_days_remaining,
        replan_trigger=trace.replan_trigger,
        key_reasoning=trace.key_reasoning[:200],
    )
    return MultiAgentTrace(
        credibility_ranking=list(trace.credibility_ranking),
        consensus_symbols=list(trace.consensus_symbols),
        divergence_symbols=list(trace.divergence_symbols),
        key_reasoning=trace.key_reasoning,
        bottom_signals=views,
        top_trace=top_trace_view,
    )


def _describe_bottom_agents(
    signals: List[BottomAgentSignal],
    trace: TopAgentDecisionTrace,
) -> List[str]:
    lines: List[str] = []
    ranking_set = {aid: rank for rank, aid in enumerate(trace.credibility_ranking)}
    for sig in signals:
        rank = ranking_set.get(sig.agent_id, len(signals))
        stances = ",".join(sorted({dual.final_stance for dual in sig.per_symbol})) or "—"
        lines.append(
            f"[#{rank + 1} {sig.agent_label}] regime={sig.regime_label}, "
            f"cash_bias={sig.cash_bias:.2f}, cred={_bottom_credibility_score(sig):+.3f}, "
            f"alpha30={sig.virtual.alpha_30d:+.2%}, 7d={sig.virtual.return_7d:+.2%}, "
            f"regime_acc={sig.virtual.regime_accuracy:.2f}, stances={stances}"
        )
    if trace.key_reasoning:
        lines.append(f"[TOP] {trace.key_reasoning}")
    return lines


def _strip_fence(content: str) -> str:
    """与 plan.py 内部 _strip_json_fence 相同；此处独立复制避免跨模块私有依赖。"""
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped
