"""ActService：把 PlanDecision 翻译成执行侧需要的 TradeIntent + target_weights + 持仓守护触发。

这里负责所有"纯规则"的硬约束：
- 汇总每个 symbol 的意图
- 限制最大持仓数 / 单票上限 / 总敞口（配合 cash_bias）
- 为持仓生成每日 GuardTrigger：基于 Plan 明确写出的 invalidation + 观察中已经命中的事实
"""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Tuple

from ...schemas import (
    AgentDecisionRecord,
    BacktestRequest,
    CandidateSignal,
    HoldingReview,
    OpportunityDossier,
    TradeIntent,
)
from .contracts import (
    DailyObservation,
    DualThesis,
    GuardTrigger,
    PlanDecision,
    RetrievedMemory,
)


class ActService:
    def __init__(self, *, allow_short: bool = True, rebalance_threshold: float = 0.01) -> None:
        self.allow_short = allow_short
        self.rebalance_threshold = max(0.0, rebalance_threshold)

    def translate(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        observation: DailyObservation,
        plan: PlanDecision,
        candidate_signals: List[CandidateSignal],
        retrieved: RetrievedMemory,
    ) -> AgentDecisionRecord:
        holding_symbols = {item.symbol for item in observation.holdings}
        opportunity_symbols = {item.symbol for item in observation.opportunities}

        trade_intents: List[TradeIntent] = []
        target_weights: Dict[str, float] = {}
        selected_symbols: List[str] = []
        rejected_symbols: List[str] = []
        holding_reviews: List[HoldingReview] = []
        opportunity_dossiers: List[OpportunityDossier] = []
        actionable_symbols: List[str] = []

        plan_map = {dual.symbol: dual for dual in plan.per_symbol}

        # Step 1: holdings first
        for holding in observation.holdings:
            dual = plan_map.get(holding.symbol)
            if dual is None:
                continue
            intent_action, target_weight, priority = self._intent_for_holding(holding, dual, request)
            if intent_action is not None:
                trade_intents.append(
                    TradeIntent(
                        symbol=holding.symbol,
                        action=intent_action,
                        target_weight=round(target_weight, 4),
                        confidence=round(dual.final_confidence, 4),
                        thesis=_compose_thesis(dual),
                        invalidation=" | ".join(dual.invalidation_triggers)[:240],
                        horizon_days=dual.horizon_days,
                        rationale=dual.rationale,
                        priority=priority,
                    )
                )
                actionable_symbols.append(holding.symbol)
            if dual.final_stance not in {"exit", "cover"} and target_weight > 0:
                target_weights[holding.symbol] = round(target_weight, 4)
                selected_symbols.append(holding.symbol)
            holding_reviews.append(
                HoldingReview(
                    symbol=holding.symbol,
                    action=_map_to_review_action(dual.final_stance),
                    thesis_status=_map_to_thesis_status(dual),
                    confidence=round(dual.final_confidence, 4),
                    summary=dual.rationale,
                    thesis=_compose_thesis(dual),
                    risks=dual.bear.key_evidence[:3],
                    invalidation=" | ".join(dual.invalidation_triggers)[:240],
                    horizon_days=dual.horizon_days,
                    target_weight=round(target_weight, 4) if dual.final_stance not in {"exit", "cover"} else 0.0,
                    priority=priority,
                )
            )

        # Step 2: opportunities
        opportunity_plans = [
            (dual, holding_for) for dual in plan.per_symbol
            for holding_for in [dual.symbol in opportunity_symbols]
            if holding_for
        ]
        # 按 final_confidence 降序、bear 抑制程度升序
        opportunity_plans.sort(
            key=lambda pair: (-pair[0].final_confidence, pair[0].bear.confidence)
        )
        remaining_slots = max(0, request.max_positions - len(selected_symbols))
        for dual, _flag in opportunity_plans:
            if dual.symbol not in opportunity_symbols:
                continue
            action, target_weight, priority = self._intent_for_opportunity(dual, request, remaining_slots)
            if action in {"open_long", "open_short"}:
                if action == "open_long" and target_weight <= 0:
                    continue
                if action == "open_short" and target_weight >= 0:
                    continue
                trade_intents.append(
                    TradeIntent(
                        symbol=dual.symbol,
                        action=action,
                        target_weight=round(target_weight, 4),
                        confidence=round(dual.final_confidence, 4),
                        thesis=_compose_thesis(dual),
                        invalidation=" | ".join(dual.invalidation_triggers)[:240],
                        horizon_days=dual.horizon_days,
                        rationale=dual.rationale,
                        priority=priority,
                    )
                )
                target_weights[dual.symbol] = round(target_weight, 4)
                selected_symbols.append(dual.symbol)
                actionable_symbols.append(dual.symbol)
                if action == "open_long":
                    remaining_slots -= 1
            elif action == "pass":
                rejected_symbols.append(dual.symbol)
            opportunity_dossiers.append(
                OpportunityDossier(
                    symbol=dual.symbol,
                    action=_map_to_opportunity_action(dual.final_stance),
                    confidence=round(dual.final_confidence, 4),
                    summary=dual.rationale,
                    thesis=_compose_thesis(dual),
                    edge_source=(dual.bull.key_evidence[0] if dual.bull.key_evidence else ""),
                    catalyst=_guess_catalyst(observation, dual.symbol),
                    risk_bucket=_guess_risk_bucket(observation, dual.symbol),
                    style_fit="",
                    why_now=(dual.bull.key_evidence[0] if dual.bull.key_evidence else ""),
                    why_not_cash=(dual.bear.key_evidence[0] if dual.bear.key_evidence else ""),
                    risks=dual.bear.key_evidence[:3],
                    invalidation=" | ".join(dual.invalidation_triggers)[:240],
                    horizon_days=dual.horizon_days,
                    target_weight=round(target_weight, 4),
                )
            )

        # Step 3: enforce global constraints
        target_weights, capped_notes = _apply_global_constraints(
            target_weights=target_weights,
            max_position_weight=request.max_position_weight,
            max_gross_exposure=request.max_gross_exposure,
            cash_bias=plan.cash_bias,
        )

        ordered_selected = [sym for sym in selected_symbols if sym in target_weights]
        gross = sum(abs(w) for w in target_weights.values())
        portfolio_cash_weight = round(max(0.0, 1.0 - sum(w for w in target_weights.values() if w > 0)), 4)

        candidate_payload = _candidate_subset(observation, candidate_signals)
        return AgentDecisionRecord(
            rebalance_date=trade_date,
            candidate_signals=candidate_payload,
            selected_symbols=ordered_selected,
            target_weights=target_weights,
            actionable_symbols=actionable_symbols,
            rejected_symbols=rejected_symbols,
            summary=plan.summary or _summarize(plan, ordered_selected),
            confidence=round(plan.confidence, 4),
            used_fallback=plan.used_fallback,
            market_view=plan.market_view,
            regime_label=plan.regime_label,
            portfolio_cash_weight=portfolio_cash_weight,
            cash_bias=round(plan.cash_bias, 4),
            holding_horizon_days=_median_horizon(plan),
            replacement_order=[],
            exit_order=[intent.symbol for intent in trade_intents if intent.action == "exit"],
            holding_reviews=holding_reviews,
            opportunity_dossiers=opportunity_dossiers,
            trade_intents=trade_intents,
            research_cards=[],
            constructor_notes=capped_notes,
            target_weight_source="agent_brain_v2",
            fallback_reason=plan.fallback_reason,
            belief_snapshots=[
                f"belief::{belief.pattern}::{belief.lesson[:60]}"
                for belief in retrieved.reflective[:4]
            ],
        )

    # ------------------------------------------------------------------
    def compute_guard_triggers(
        self,
        *,
        trade_date: date,
        observation: DailyObservation,
        latest_plan: PlanDecision,
    ) -> List[GuardTrigger]:
        """Guard 定位：保护尾部 + 把 soft 信号交回 LLM，**不做自作主张的择时**。

        - 只有"持仓浮亏深且趋势没有反转迹象"才升级为 hard 立刻强平；
        - 局部触底（return_5d 已转正 + ma20_slope 拐头）时即便浮亏也退一步给 LLM 复核；
        - 其余 invalidation_hit 场景只记 soft，由下一次 rebalance 由 LLM 判断。
        """
        plan_map = {dual.symbol: dual for dual in latest_plan.per_symbol}
        triggers: List[GuardTrigger] = []
        for holding in observation.holdings:
            if holding.days_held < 5:
                continue
            dual = plan_map.get(holding.symbol)
            invalidation = dual.invalidation_triggers if dual else holding.prior_invalidation
            if not invalidation or not holding.invalidation_hit:
                continue
            severity = _guard_severity(holding)
            triggers.append(
                GuardTrigger(
                    symbol=holding.symbol,
                    reason=holding.invalidation_hit_reason or "invalidation matched",
                    severity=severity,
                    triggered_at=trade_date,
                )
            )
        return triggers

    # ------------------------------------------------------------------
    def _intent_for_holding(
        self,
        holding,
        dual: DualThesis,
        request: BacktestRequest,
    ) -> Tuple[str | None, float, int]:
        cap = request.max_position_weight
        is_short_holding = holding.weight < 0
        if not self.allow_short and dual.final_stance in {"short", "cover"}:
            return "exit", 0.0, 1
        if dual.final_stance == "cover":
            return "cover", 0.0, 1
        if dual.final_stance == "short":
            raw = dual.target_weight if dual.target_weight < 0 else min(holding.weight, -0.05)
            target = max(raw, -cap)
            if is_short_holding and abs(target - holding.weight) <= 0.01:
                return None, round(holding.weight, 4), 5
            return "open_short", round(target, 4), 3
        if dual.final_stance == "hold":
            return None, round(min(holding.weight, cap), 4), 5
        if dual.final_stance == "add":
            target = min(max(dual.target_weight, holding.weight), cap)
            threshold = self._holding_rebalance_threshold(holding.weight, cap)
            if target <= holding.weight + threshold:
                return None, round(holding.weight, 4), 5
            return "add", round(target, 4), 3
        if dual.final_stance == "reduce":
            target = max(0.01, min(dual.target_weight, holding.weight * 0.7))
            threshold = self._holding_rebalance_threshold(holding.weight, cap)
            if target >= holding.weight - threshold:
                return None, round(holding.weight, 4), 5
            return "trim", round(target, 4), 2
        if dual.final_stance == "exit":
            return "exit", 0.0, 1
        return None, round(min(holding.weight, cap), 4), 5

    def _intent_for_opportunity(
        self,
        dual: DualThesis,
        request: BacktestRequest,
        remaining_slots: int,
    ) -> Tuple[str, float, int]:
        cap = request.max_position_weight
        if dual.final_stance in {"watch", "pass"}:
            return "pass", 0.0, 7
        if dual.final_stance == "short":
            if not self.allow_short:
                return "pass", 0.0, 7
            # Short position: target_weight must be negative
            raw_weight = dual.target_weight if dual.target_weight < 0 else -max(0.08, dual.final_confidence * cap)
            target = max(raw_weight, -cap)  # cap short exposure per symbol
            return "open_short", round(target, 4), 4
        if remaining_slots <= 0:
            return "pass", 0.0, 7
        raw_weight = dual.target_weight if dual.target_weight > 0 else max(0.08, dual.final_confidence * cap)
        target = min(raw_weight, cap)
        if target <= 0:
            return "pass", 0.0, 7
        return "open_long", round(target, 4), 4

    def _holding_rebalance_threshold(self, current_weight: float, cap: float) -> float:
        proportional_band = 0.12 * max(abs(current_weight), min(cap, 0.30))
        return max(self.rebalance_threshold, min(0.04, proportional_band))


# ======================================================================
# 小工具
# ======================================================================

def _compose_thesis(dual: DualThesis) -> str:
    bull_bits = "；".join(dual.bull.key_evidence[:2])
    bear_bits = "；".join(dual.bear.key_evidence[:2])
    if bull_bits and bear_bits:
        return f"Bull: {bull_bits}  Bear: {bear_bits}"[:320]
    if bull_bits:
        return f"Bull: {bull_bits}"[:320]
    if bear_bits:
        return f"Bear: {bear_bits}"[:320]
    return dual.rationale[:320]


def _map_to_review_action(stance: str) -> str:
    mapping = {
        "hold": "hold",
        "add": "add",
        "reduce": "trim",
        "exit": "exit",
        "cover": "exit",
        "short": "add",
        "watch": "hold",
        "pass": "hold",
    }
    return mapping.get(stance, "hold")


def _map_to_opportunity_action(stance: str) -> str:
    mapping = {"open": "open_long", "add": "open_long", "short": "open_short", "watch": "watch", "pass": "reject"}
    return mapping.get(stance, "reject")


def _map_to_thesis_status(dual: DualThesis) -> str:
    if dual.final_stance == "exit":
        return "broken"
    if dual.final_stance == "cover":
        return "broken"
    if dual.final_stance == "short":
        return "strengthened"
    if dual.final_stance == "reduce":
        return "weakened"
    if dual.final_stance == "add":
        return "strengthened"
    return "unchanged"


def _apply_global_constraints(
    *,
    target_weights: Dict[str, float],
    max_position_weight: float,
    max_gross_exposure: float,
    cash_bias: float,
) -> Tuple[Dict[str, float], List[str]]:
    del cash_bias
    notes: List[str] = []
    if not target_weights:
        return {}, notes
    longs = {sym: min(w, max_position_weight) for sym, w in target_weights.items() if w > 0}
    shorts = {sym: max(w, -max_position_weight) for sym, w in target_weights.items() if w < 0}
    effective_cap = max_gross_exposure
    gross_long = sum(longs.values())
    if gross_long > effective_cap:
        scale = effective_cap / gross_long
        longs = {sym: round(w * scale, 4) for sym, w in longs.items()}
        notes.append(f"多头敞口 {gross_long:.2f} 超过上限 {effective_cap:.2f}，等比例缩放。")
    # Short exposure capped at same effective_cap (gross short ≤ gross long limit)
    gross_short = sum(abs(w) for w in shorts.values())
    if gross_short > effective_cap:
        scale = effective_cap / gross_short
        shorts = {sym: round(w * scale, 4) for sym, w in shorts.items()}
        notes.append(f"空头敞口 {gross_short:.2f} 超过上限 {effective_cap:.2f}，等比例缩放。")
    result = {sym: w for sym, w in longs.items() if w > 0.005}
    result.update({sym: w for sym, w in shorts.items() if w < -0.005})
    return result, notes


def _candidate_subset(
    observation: DailyObservation,
    candidate_signals: List[CandidateSignal],
) -> List[CandidateSignal]:
    symbols = {item.symbol for item in observation.holdings} | {
        item.symbol for item in observation.opportunities
    }
    return [signal for signal in candidate_signals if signal.symbol in symbols]


def _median_horizon(plan: PlanDecision) -> int:
    values = [dual.horizon_days for dual in plan.per_symbol if dual.horizon_days > 0]
    if not values:
        return 0
    values.sort()
    return values[len(values) // 2]


def _guess_catalyst(observation: DailyObservation, symbol: str) -> str:
    for event in observation.new_events:
        if event.symbol == symbol:
            return f"{event.event_type}@{event.event_relative_day}"
    return ""


def _guess_risk_bucket(observation: DailyObservation, symbol: str) -> str:
    for opp in observation.opportunities:
        if opp.symbol == symbol:
            if opp.crowding_risk == "crowded":
                return "crowding"
            if opp.quality_state == "fragile_quality":
                return "quality"
            if opp.valuation_state == "demanding":
                return "valuation"
    return ""


def _guard_severity(holding) -> str:
    """综合浮亏深度与"是否出现触底反转"决定升级为 hard 还是保持 soft。

    - 浮亏 ≤ -12% 且短线尚未止跌（return_5d 仍为负 / ma20_slope 仍向下）→ hard。
    - 浮亏 ≤ -15% 无论如何都 hard（深度尾部保护）。
    - 其余一律 soft：让 LLM 在下一次 rebalance 根据完整上下文自己决定。
    """
    momentum = holding.momentum
    if holding.unrealized_return <= -0.15:
        return "hard"
    if holding.unrealized_return <= -0.10:
        rebounding = momentum.return_5d > 0.0 and momentum.ma20_slope_20d >= -0.01
        return "soft" if rebounding else "hard"
    return "soft"


def _summarize(plan: PlanDecision, selected_symbols: List[str]) -> str:
    if not selected_symbols:
        return f"{plan.regime_label} 下保持现金。"
    return f"{plan.regime_label} 下目标组合：{', '.join(selected_symbols)}"
