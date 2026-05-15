"""Deterministic A-share allocator for Top Agent proposals.

The LLM proposes an overlay view.  Executable weights are built from a
rule-baseline core plus bounded multi-agent deltas.  This keeps the reusable
quant signal as the default portfolio and lets agents add value through
overweight, underweight, veto, and tightly capped satellite decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .contracts import (
    BottomAgentSignal,
    DailyObservation,
    DualThesis,
    HoldingObservation,
    OpportunityObservation,
    PlanDecision,
    ThesisBranch,
)


SUPPORT_STANCES = {"open", "add", "hold"}
SOFT_REJECT_STANCES = {"watch", "pass"}
HARD_REJECT_STANCES = {"reduce", "exit"}
POSITIVE_STANCES = {"open", "add", "hold", "reduce"}
RISK_VETO_MARKERS = (
    "quality_state=fragile_quality",
    "valuation_state=demanding",
    "crowding_risk=crowded",
    "event_readiness=thin_catalyst",
    "recent_event_score<=0",
    "recent_event_score <= 0",
)

_NO_BASELINE_RANK = 10_000


@dataclass
class _SymbolEvidence:
    symbol: str
    top_dual: Optional[DualThesis] = None
    bottom_duals: Dict[str, DualThesis] = field(default_factory=dict)
    holding: Optional[HoldingObservation] = None
    opportunity: Optional[OpportunityObservation] = None
    support_agents: List[str] = field(default_factory=list)
    soft_reject_agents: List[str] = field(default_factory=list)
    hard_reject_agents: List[str] = field(default_factory=list)
    risk_veto_agents: List[str] = field(default_factory=list)
    support_score: float = 0.0
    soft_reject_score: float = 0.0
    hard_reject_score: float = 0.0
    risk_veto_score: float = 0.0
    baseline_rank: int = _NO_BASELINE_RANK
    baseline_score_percentile: float = 0.0
    baseline_score: float = 0.0
    top_score: float = 0.0
    continuity_score: float = 0.0
    overlay_score: float = 0.0
    evidence_score: float = 0.0

    @property
    def is_holding(self) -> bool:
        return self.holding is not None

    @property
    def holding_weight(self) -> float:
        return float(self.holding.weight) if self.holding is not None else 0.0


def apply_a_share_top_constraints(
    *,
    plan: PlanDecision,
    observation: DailyObservation,
    bottom_signals: List[BottomAgentSignal],
    policy: Dict[str, Any],
) -> PlanDecision:
    max_positions = max(1, int(policy.get("max_positions") or 1))
    max_weight = max(0.0, float(policy.get("max_position_weight") or 0.0))
    max_gross = max(0.0, float(policy.get("max_gross_exposure") or 0.0))
    if max_weight <= 0 or max_gross <= 0:
        return _zero_weight_plan(plan, observation, "invalid_risk_budget")

    reliabilities = _agent_reliabilities(bottom_signals, observation.regime_hint)
    evidence = _build_evidence_ledger(
        plan=plan,
        observation=observation,
        bottom_signals=bottom_signals,
        reliabilities=reliabilities,
        max_positions=max_positions,
    )
    recent_exit_bars = _recent_exit_bars(policy)
    target_gross = _target_gross_budget(
        observation=observation,
        evidence_rows=evidence.values(),
        max_gross=max_gross,
    )
    core = _baseline_core(
        evidence.values(),
        max_positions=max_positions,
        recent_exit_bars=recent_exit_bars,
    )
    weights, caps = _core_overlay_weights(
        core=core,
        target_gross=target_gross,
        max_weight=max_weight,
    )
    satellites = _satellite_replacements(
        evidence_rows=evidence.values(),
        core_symbols=set(weights),
        core=core,
        max_positions=max_positions,
        recent_exit_bars=recent_exit_bars,
    )
    _add_satellite_weights(
        weights=weights,
        caps=caps,
        satellites=satellites,
        target_gross=target_gross,
        max_weight=max_weight,
    )
    weights = _project_to_budget(weights=weights, caps=caps, target_gross=target_gross)

    new_duals: List[DualThesis] = []
    emitted: set[str] = set()
    for symbol, weight in weights.items():
        ev = evidence[symbol]
        new_duals.append(_selected_dual(ev, weight))
        emitted.add(symbol)

    for ev in _holding_exits(evidence.values(), selected_symbols=emitted):
        new_duals.append(_exit_dual(ev))
        emitted.add(ev.symbol)

    for ev in _blocked_top_duals(evidence.values(), selected_symbols=emitted):
        new_duals.append(_blocked_dual(ev))
        emitted.add(ev.symbol)

    cash_bias = round(max(0.0, min(1.0, 1.0 - sum(weights.values()))), 4)
    summary_bits = _summary_bits(core=core, satellites=satellites, weights=weights, target_gross=target_gross)
    return plan.model_copy(
        update={
            "per_symbol": new_duals,
            "cash_bias": cash_bias,
            "summary": (plan.summary + " | " if plan.summary else "") + "; ".join(summary_bits)[:140],
            "confidence": round(_portfolio_confidence(weights, evidence.values(), plan.confidence), 4),
        }
    )


def _zero_weight_plan(plan: PlanDecision, observation: DailyObservation, reason: str) -> PlanDecision:
    exits = [
        DualThesis(
            symbol=item.symbol,
            bull=ThesisBranch(stance="bull", confidence=0.0, key_evidence=[]),
            bear=ThesisBranch(stance="bear", confidence=1.0, key_evidence=[reason]),
            final_stance="exit",
            final_confidence=1.0,
            target_weight=0.0,
            horizon_days=0,
            invalidation_triggers=[reason],
            rationale=f"top_arbitration:{reason}",
        )
        for item in observation.holdings
    ]
    return plan.model_copy(update={"per_symbol": exits, "cash_bias": 1.0})


def _agent_reliabilities(
    bottom_signals: List[BottomAgentSignal],
    regime_hint: str,
) -> Dict[str, float]:
    base = _regime_style_weights(regime_hint)
    raw: Dict[str, float] = {}
    for sig in bottom_signals:
        virtual = sig.virtual
        live = virtual.updated_at is not None and (virtual.in_market_ratio > 0 or virtual.position_count > 0)
        multiplier = 1.0
        if live:
            multiplier = 1.0 + 2.0 * virtual.alpha_30d + virtual.alpha_7d + 0.5 * virtual.alpha_total
            multiplier = max(0.55, min(1.45, multiplier))
        raw[sig.agent_id] = max(0.01, base.get(sig.agent_id, 0.15) * multiplier)
    total = sum(raw.values())
    if total <= 0:
        return {sig.agent_id: 1.0 / max(1, len(bottom_signals)) for sig in bottom_signals}
    return {agent_id: value / total for agent_id, value in raw.items()}


def _regime_style_weights(regime_hint: str) -> Dict[str, float]:
    if regime_hint == "risk_on":
        return {"trend": 0.36, "quality": 0.26, "catalyst": 0.22, "rebound": 0.16}
    if regime_hint == "defensive":
        return {"quality": 0.42, "rebound": 0.26, "catalyst": 0.18, "trend": 0.14}
    return {"quality": 0.33, "trend": 0.24, "catalyst": 0.23, "rebound": 0.20}


def _build_evidence_ledger(
    *,
    plan: PlanDecision,
    observation: DailyObservation,
    bottom_signals: List[BottomAgentSignal],
    reliabilities: Mapping[str, float],
    max_positions: int,
) -> Dict[str, _SymbolEvidence]:
    rows: Dict[str, _SymbolEvidence] = {}

    for item in observation.holdings:
        ev = rows.setdefault(item.symbol, _SymbolEvidence(symbol=item.symbol))
        ev.holding = item
        _attach_baseline(ev, item, max_positions=max_positions)
    for item in observation.opportunities:
        ev = rows.setdefault(item.symbol, _SymbolEvidence(symbol=item.symbol))
        ev.opportunity = item
        _attach_baseline(ev, item, max_positions=max_positions)
    for dual in plan.per_symbol:
        ev = rows.setdefault(dual.symbol, _SymbolEvidence(symbol=dual.symbol))
        ev.top_dual = dual
        ev.top_score = _top_score(dual)
    for sig in bottom_signals:
        reliability = reliabilities.get(sig.agent_id, 0.0)
        for dual in sig.per_symbol:
            ev = rows.setdefault(dual.symbol, _SymbolEvidence(symbol=dual.symbol))
            ev.bottom_duals[sig.agent_id] = dual
            confidence = max(0.0, min(1.0, float(dual.final_confidence)))
            weighted = reliability * confidence
            if dual.final_stance in SUPPORT_STANCES and dual.target_weight > 0:
                ev.support_agents.append(sig.agent_id)
                ev.support_score += weighted
            elif dual.final_stance in HARD_REJECT_STANCES:
                ev.hard_reject_agents.append(sig.agent_id)
                ev.hard_reject_score += weighted
            elif dual.final_stance in SOFT_REJECT_STANCES and (confidence >= 0.65 or _is_risk_veto(sig.agent_id, dual)):
                ev.soft_reject_agents.append(sig.agent_id)
                ev.soft_reject_score += weighted * 0.7
            if _is_risk_veto(sig.agent_id, dual):
                ev.risk_veto_agents.append(sig.agent_id)
                ev.risk_veto_score += weighted * 1.15

    for ev in rows.values():
        ev.continuity_score = _holding_continuity_score(ev)
        ev.overlay_score = (
            ev.support_score
            + ev.top_score
            + 0.5 * ev.continuity_score
            - 0.60 * ev.soft_reject_score
            - 0.95 * ev.hard_reject_score
            - 1.25 * ev.risk_veto_score
        )
        ev.evidence_score = ev.baseline_score + ev.overlay_score
    return rows


def _attach_baseline(
    ev: _SymbolEvidence,
    item: HoldingObservation | OpportunityObservation,
    *,
    max_positions: int,
) -> None:
    rank = int(getattr(item, "baseline_rank", 0) or 0)
    if rank <= 0:
        return
    percentile = max(0.0, min(1.0, float(getattr(item, "baseline_score_percentile", 0.0) or 0.0)))
    ev.baseline_rank = rank
    ev.baseline_score_percentile = percentile
    ev.baseline_score = _baseline_score(rank=rank, percentile=percentile, max_positions=max_positions)


def _target_gross_budget(
    *,
    observation: DailyObservation,
    evidence_rows: Iterable[_SymbolEvidence],
    max_gross: float,
) -> float:
    rows = list(evidence_rows)
    tradable = [row for row in rows if row.baseline_rank < _NO_BASELINE_RANK or row.support_agents or row.is_holding]
    if not tradable:
        return 0.0

    market = observation.market_trajectory
    stress = 0.0
    if market.benchmark_5d < -0.02:
        stress += min(0.10, abs(market.benchmark_5d) * 1.2)
    if market.benchmark_20d < -0.04:
        stress += min(0.14, abs(market.benchmark_20d) * 0.8)
    if market.breadth and market.breadth < 0.45:
        stress += min(0.10, (0.45 - market.breadth) * 0.35)
    if market.benchmark_volatility_20d > 0:
        stress += min(0.08, market.benchmark_volatility_20d * 1.5)

    conflicted = [row for row in tradable if row.soft_reject_agents or row.hard_reject_agents or row.risk_veto_agents]
    consensus = [row for row in tradable if len(_support_modalities(row)) >= 2]
    conflict_penalty = min(0.16, 0.10 * len(conflicted) / max(1, len(tradable)))
    veto_penalty = min(0.14, 0.08 * sum(1 for row in tradable if row.risk_veto_agents) / max(1, len(tradable)))
    consensus_bonus = min(0.08, 0.05 * len(consensus) / max(1, len(tradable)))
    budget = max_gross + consensus_bonus - stress - conflict_penalty - veto_penalty
    return round(max(0.0, min(max_gross, budget)), 4)


def _baseline_core(
    rows: Iterable[_SymbolEvidence],
    *,
    max_positions: int,
    recent_exit_bars: Mapping[str, int],
) -> List[_SymbolEvidence]:
    ranked = sorted(
        (row for row in rows if _is_core_candidate(row, max_positions=max_positions)),
        key=lambda row: (row.baseline_rank, -row.baseline_score_percentile, row.symbol),
    )
    core: List[_SymbolEvidence] = []
    for ev in ranked:
        if len(core) >= max_positions:
            break
        if _cooldown_blocks_entry(ev, recent_exit_bars):
            continue
        if _risk_blocks_positive_weight(ev):
            continue
        core.append(ev)
    return core


def _is_core_candidate(ev: _SymbolEvidence, *, max_positions: int) -> bool:
    del max_positions
    return 0 < ev.baseline_rank < _NO_BASELINE_RANK


def _core_overlay_weights(
    *,
    core: List[_SymbolEvidence],
    target_gross: float,
    max_weight: float,
) -> tuple[Dict[str, float], Dict[str, float]]:
    if not core or target_gross <= 0:
        return {}, {}
    base_weight = min(max_weight, target_gross / len(core))
    weights: Dict[str, float] = {}
    caps: Dict[str, float] = {}
    for ev in core:
        multiplier = 1.0
        if ev.soft_reject_agents:
            multiplier -= min(0.25, ev.soft_reject_score)
        if ev.hard_reject_agents:
            multiplier -= min(0.45, ev.hard_reject_score)
        if len(_support_modalities(ev)) >= 2:
            multiplier += min(0.20, ev.support_score)
        elif ev.support_agents:
            multiplier += min(0.10, ev.support_score * 0.5)
        if ev.top_score > 0:
            multiplier += min(0.08, ev.top_score)
        if ev.is_holding and not ev.hard_reject_agents and not ev.risk_veto_agents:
            multiplier += min(0.08, ev.continuity_score)
        weight = max(0.0, min(max_weight, base_weight * max(0.35, multiplier)))
        cap = max_weight
        if ev.hard_reject_agents:
            cap = min(cap, base_weight * 0.60)
        elif ev.soft_reject_agents:
            cap = min(cap, base_weight * 0.85)
        weights[ev.symbol] = round(weight, 6)
        caps[ev.symbol] = round(max(0.0, cap), 6)
    return weights, caps


def _satellite_replacements(
    *,
    evidence_rows: Iterable[_SymbolEvidence],
    core_symbols: set[str],
    core: List[_SymbolEvidence],
    max_positions: int,
    recent_exit_bars: Mapping[str, int],
) -> List[_SymbolEvidence]:
    slots = max(0, max_positions - len(core_symbols))
    if slots <= 0:
        return []
    weakest_core_edge = min((_replacement_edge(ev) for ev in core), default=0.0)
    candidates: List[_SymbolEvidence] = []
    for ev in evidence_rows:
        if ev.symbol in core_symbols:
            continue
        if _cooldown_blocks_entry(ev, recent_exit_bars):
            continue
        if _risk_blocks_positive_weight(ev):
            continue
        if not ev.is_holding and not _has_entry_evidence(ev):
            continue
        if not ev.is_holding and _replacement_edge(ev) < weakest_core_edge + 0.03:
            continue
        if not ev.is_holding and len(_support_modalities(ev)) < 2 and ev.baseline_score < 0.10:
            continue
        candidates.append(ev)
    candidates.sort(key=lambda ev: (_replacement_edge(ev), ev.baseline_score, -ev.baseline_rank), reverse=True)
    return candidates[:slots]


def _add_satellite_weights(
    *,
    weights: Dict[str, float],
    caps: Dict[str, float],
    satellites: List[_SymbolEvidence],
    target_gross: float,
    max_weight: float,
) -> None:
    if not satellites:
        return
    residual = max(0.0, target_gross - sum(weights.values()))
    if residual <= 0:
        return
    residual = min(residual, target_gross * 0.15)
    score_total = sum(max(0.01, _replacement_edge(ev)) for ev in satellites)
    for ev in satellites:
        if ev.symbol in weights:
            continue
        share = max(0.01, _replacement_edge(ev)) / score_total if score_total > 0 else 1.0 / len(satellites)
        cap = min(max_weight, max_weight * (0.60 if ev.is_holding else 0.40))
        weights[ev.symbol] = round(min(cap, residual * share), 6)
        caps[ev.symbol] = round(cap, 6)


def _project_to_budget(
    *,
    weights: Dict[str, float],
    caps: Dict[str, float],
    target_gross: float,
) -> Dict[str, float]:
    weights = {symbol: max(0.0, min(weight, caps.get(symbol, weight))) for symbol, weight in weights.items()}
    weights = {symbol: weight for symbol, weight in weights.items() if weight > 0.005}
    if not weights or target_gross <= 0:
        return {}
    total = sum(weights.values())
    if total > target_gross:
        scale = target_gross / total
        return {symbol: round(weight * scale, 4) for symbol, weight in weights.items() if weight * scale > 0.005}

    residual = target_gross - total
    while residual > 1e-6:
        room = {symbol: caps.get(symbol, weights[symbol]) - weights[symbol] for symbol in weights}
        room = {symbol: value for symbol, value in room.items() if value > 1e-6}
        if not room:
            break
        basis = sum(weights[symbol] for symbol in room)
        progress = 0.0
        for symbol, capacity in room.items():
            add = residual / len(room) if basis <= 0 else residual * weights[symbol] / basis
            add = min(add, capacity)
            if add <= 1e-6:
                continue
            weights[symbol] += add
            residual -= add
            progress += add
        if progress <= 1e-6:
            break
    return {symbol: round(weight, 4) for symbol, weight in weights.items() if weight > 0.005}


def _baseline_score(*, rank: int, percentile: float, max_positions: int) -> float:
    denominator = max(1, max_positions * 2)
    rank_component = max(0.0, 1.0 - (rank - 1) / denominator)
    return 0.40 * max(0.0, min(1.0, percentile)) * rank_component


def _top_score(dual: DualThesis) -> float:
    confidence = max(0.0, min(1.0, float(dual.final_confidence)))
    if dual.final_stance in POSITIVE_STANCES and dual.target_weight > 0:
        return 0.08 * confidence
    if dual.final_stance in {"exit", "pass"}:
        return -0.08 * confidence
    if dual.final_stance == "watch":
        return -0.04 * confidence
    return 0.0


def _holding_continuity_score(ev: _SymbolEvidence) -> float:
    if ev.holding is None or ev.risk_veto_agents:
        return 0.0
    realized = max(-0.04, min(0.08, float(ev.holding.unrealized_return)))
    age = min(0.05, max(0.0, ev.holding.days_held / 1200))
    return max(0.0, 0.10 + realized + age)


def _replacement_edge(ev: _SymbolEvidence) -> float:
    return (
        0.55 * ev.baseline_score
        + ev.support_score
        + ev.top_score
        + 0.45 * ev.continuity_score
        - 0.60 * ev.soft_reject_score
        - 0.90 * ev.hard_reject_score
        - 1.20 * ev.risk_veto_score
    )


def _support_modalities(ev: _SymbolEvidence) -> set[str]:
    modalities = set()
    if ev.baseline_score > 0:
        modalities.add("baseline")
    for agent_id in ev.support_agents:
        if agent_id in {"trend", "rebound"}:
            modalities.add("price")
        elif agent_id == "quality":
            modalities.add("fundamental")
        elif agent_id == "catalyst":
            modalities.add("event")
        else:
            modalities.add(agent_id)
    return modalities


def _has_entry_evidence(ev: _SymbolEvidence) -> bool:
    if ev.baseline_score >= 0.10:
        return True
    return len(_support_modalities(ev)) >= 2 and _replacement_edge(ev) > 0


def _risk_blocks_positive_weight(ev: _SymbolEvidence) -> bool:
    if ev.risk_veto_agents:
        non_veto_support = [agent for agent in ev.support_agents if agent not in ev.risk_veto_agents]
        if len(set(non_veto_support)) < 2 or ev.risk_veto_score >= ev.support_score:
            return True
    if ev.hard_reject_agents and ev.hard_reject_score >= ev.support_score and len(_support_modalities(ev)) < 2:
        return True
    return False


def _cooldown_blocks_entry(ev: _SymbolEvidence, recent_exit_bars: Mapping[str, int]) -> bool:
    if ev.is_holding:
        return False
    bars_since_exit = recent_exit_bars.get(ev.symbol)
    if bars_since_exit is None or bars_since_exit > 10:
        return False
    return len(_support_modalities(ev)) < 2 or _replacement_edge(ev) < 0.35


def _recent_exit_bars(policy: Mapping[str, Any]) -> Dict[str, int]:
    return {
        str(symbol): int(age)
        for symbol, age in (policy.get("recent_exit_bars") or {}).items()
        if int(age) >= 0
    }


def _selected_dual(ev: _SymbolEvidence, weight: float) -> DualThesis:
    base = _base_dual(ev)
    return base.model_copy(
        update={
            "final_stance": _positive_stance(ev, weight),
            "final_confidence": _evidence_confidence(ev, base),
            "target_weight": round(weight, 4),
            "horizon_days": max(3, base.horizon_days or _default_horizon(ev)),
            "invalidation_triggers": _merged_invalidation(ev, base),
            "rationale": _rationale(ev, "selected"),
        }
    )


def _base_dual(ev: _SymbolEvidence) -> DualThesis:
    if ev.top_dual and ev.top_dual.final_stance in POSITIVE_STANCES and ev.top_dual.target_weight > 0:
        return ev.top_dual
    support_duals = [
        dual
        for dual in ev.bottom_duals.values()
        if dual.final_stance in SUPPORT_STANCES and dual.target_weight > 0
    ]
    if support_duals:
        return max(support_duals, key=lambda dual: (dual.final_confidence, dual.target_weight))
    if ev.top_dual is not None:
        return ev.top_dual
    return _generated_dual(ev, stance="watch", confidence=0.45, target_weight=0.0)


def _positive_stance(ev: _SymbolEvidence, weight: float) -> str:
    if ev.holding is None:
        return "open"
    if weight > ev.holding_weight + 0.015:
        return "add"
    if weight < ev.holding_weight - 0.015:
        return "reduce"
    return "hold"


def _default_horizon(ev: _SymbolEvidence) -> int:
    if "catalyst" in ev.support_agents:
        return 10
    if "rebound" in ev.support_agents:
        return 8
    if "trend" in ev.support_agents:
        return 15
    return 30


def _merged_invalidation(ev: _SymbolEvidence, base: DualThesis) -> List[str]:
    triggers = list(base.invalidation_triggers)
    source = ev.opportunity or ev.holding
    if source is not None:
        if hasattr(source, "quality_state"):
            triggers.append(f"quality_state={getattr(source, 'quality_state')}")
        if hasattr(source, "valuation_state"):
            triggers.append(f"valuation_state={getattr(source, 'valuation_state')}")
        if hasattr(source, "crowding_risk"):
            triggers.append(f"crowding_risk={getattr(source, 'crowding_risk')}")
    if ev.holding is not None and ev.holding.prior_invalidation:
        triggers.extend(ev.holding.prior_invalidation)
    deduped: List[str] = []
    for item in triggers:
        if item and item not in deduped:
            deduped.append(item)
    return deduped[:5]


def _evidence_confidence(ev: _SymbolEvidence, base: DualThesis) -> float:
    score_component = max(0.0, min(0.35, ev.evidence_score / 2.0))
    confidence = max(float(base.final_confidence), 0.45 + score_component)
    if ev.risk_veto_agents or ev.hard_reject_agents:
        confidence = min(confidence, 0.72)
    return round(max(0.0, min(0.95, confidence)), 4)


def _holding_exits(
    evidence_rows: Iterable[_SymbolEvidence],
    *,
    selected_symbols: set[str],
) -> List[_SymbolEvidence]:
    return [ev for ev in evidence_rows if ev.is_holding and ev.symbol not in selected_symbols]


def _exit_dual(ev: _SymbolEvidence) -> DualThesis:
    base = ev.top_dual or _base_dual(ev)
    return base.model_copy(
        update={
            "final_stance": "exit",
            "final_confidence": _evidence_confidence(ev, base),
            "target_weight": 0.0,
            "horizon_days": 0,
            "invalidation_triggers": _merged_invalidation(ev, base),
            "rationale": _rationale(ev, "exit"),
        }
    )


def _blocked_top_duals(
    evidence_rows: Iterable[_SymbolEvidence],
    *,
    selected_symbols: set[str],
) -> List[_SymbolEvidence]:
    blocked: List[_SymbolEvidence] = []
    for ev in evidence_rows:
        if ev.symbol in selected_symbols or ev.is_holding or ev.top_dual is None:
            continue
        if ev.top_dual.final_stance in POSITIVE_STANCES and ev.top_dual.target_weight > 0:
            blocked.append(ev)
    return blocked


def _blocked_dual(ev: _SymbolEvidence) -> DualThesis:
    base = ev.top_dual or _generated_dual(ev, stance="watch", confidence=0.55, target_weight=0.0)
    return base.model_copy(
        update={
            "final_stance": "watch" if ev.evidence_score > 0 else "pass",
            "target_weight": 0.0,
            "horizon_days": 0,
            "rationale": _rationale(ev, "blocked"),
        }
    )


def _generated_dual(
    ev: _SymbolEvidence,
    *,
    stance: str,
    confidence: float,
    target_weight: float,
) -> DualThesis:
    dual = DualThesis(
        symbol=ev.symbol,
        bull=ThesisBranch(stance="bull", confidence=confidence, key_evidence=_support_evidence(ev)),
        bear=ThesisBranch(stance="bear", confidence=confidence, key_evidence=_reject_evidence(ev)),
        final_stance=stance,
        final_confidence=confidence,
        target_weight=target_weight,
        horizon_days=_default_horizon(ev) if target_weight > 0 else 0,
        rationale=_rationale(ev, "generated"),
    )
    return dual.model_copy(update={"invalidation_triggers": _merged_invalidation(ev, dual)})


def _support_evidence(ev: _SymbolEvidence) -> List[str]:
    rows = [f"support_agents={','.join(ev.support_agents)}"] if ev.support_agents else []
    if ev.baseline_score > 0:
        rows.append(f"baseline_score={ev.baseline_score:.3f}")
    if ev.continuity_score > 0:
        rows.append(f"continuity_score={ev.continuity_score:.3f}")
    return rows[:4]


def _reject_evidence(ev: _SymbolEvidence) -> List[str]:
    rows: List[str] = []
    if ev.hard_reject_agents:
        rows.append(f"hard_reject_agents={','.join(ev.hard_reject_agents)}")
    if ev.risk_veto_agents:
        rows.append(f"risk_veto_agents={','.join(ev.risk_veto_agents)}")
    if ev.soft_reject_agents:
        rows.append(f"soft_reject_agents={','.join(ev.soft_reject_agents)}")
    return rows[:4]


def _rationale(ev: _SymbolEvidence, action: str) -> str:
    bits = [
        f"baseline_overlay_{action}",
        f"baseline_rank={ev.baseline_rank if ev.baseline_rank < _NO_BASELINE_RANK else '-'}",
        f"edge={_replacement_edge(ev):+.3f}",
        f"support={','.join(ev.support_agents) or '-'}",
    ]
    if ev.risk_veto_agents:
        bits.append(f"veto={','.join(ev.risk_veto_agents)}")
    elif ev.hard_reject_agents:
        bits.append(f"reject={','.join(ev.hard_reject_agents)}")
    return " ".join(bits)[:180]


def _summary_bits(
    *,
    core: List[_SymbolEvidence],
    satellites: List[_SymbolEvidence],
    weights: Mapping[str, float],
    target_gross: float,
) -> List[str]:
    return [
        "baseline_core="
        + (",".join(ev.symbol for ev in core[:4]) or "-")
        + f" overlay={','.join(ev.symbol for ev in satellites[:3]) or '-'} gross={sum(weights.values()):.2f}/{target_gross:.2f}"
    ]


def _portfolio_confidence(
    weights: Mapping[str, float],
    rows: Iterable[_SymbolEvidence],
    original: float,
) -> float:
    if not weights:
        return min(original, 0.45)
    row_map = {row.symbol: row for row in rows}
    weighted_score = sum(max(0.0, row_map[symbol].evidence_score) * weight for symbol, weight in weights.items())
    gross = max(1e-6, sum(weights.values()))
    return max(0.0, min(0.95, max(original * 0.7, 0.45 + min(0.35, weighted_score / gross / 2.0))))


def _is_risk_veto(agent_id: str, dual: DualThesis) -> bool:
    if dual.final_stance not in SOFT_REJECT_STANCES | HARD_REJECT_STANCES:
        return False
    if _evidence_has_marker(dual):
        return True
    return agent_id == "quality" and dual.final_confidence >= 0.65


def _evidence_has_marker(dual: DualThesis) -> bool:
    text = " ".join(
        [
            dual.rationale,
            *dual.bear.key_evidence,
            *dual.bull.contradicts,
            *dual.invalidation_triggers,
        ]
    ).lower()
    return any(marker in text for marker in RISK_VETO_MARKERS)
