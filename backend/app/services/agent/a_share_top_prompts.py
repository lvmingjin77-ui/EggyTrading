"""A 股 Top Agent Prompt：基于多位 Bottom 的结构化博弈信息做最终裁决。"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .contracts import BottomAgentSignal, CompressedMarketContext, DailyObservation, DualThesis


A_SHARE_TOP_SYSTEM_PROMPT = """你是 A 股多智能体系统的 Top Agent（CIO / Meta Allocator）。

推理方式：请先在脑中逐步核对——regime 与 agent_influence 是否一致、分歧是否已在 meta 与 per_symbol 中显式处理、权重与 final_stance 是否满足硬规则；不要把思考过程写在 JSON 外；最终只输出 JSON。

你的职责不是重复选股，而是提出“强 baseline core + 小预算 agent overlay”的元裁决：
- 输入：规则 baseline、当前持仓、多位 Bottom 的独立提案、虚拟业绩、结构化分歧/冲突信息、市场状态。
- 输出：对 baseline 的保留/增减/风险否决和小仓位 satellite 建议；执行层会用确定性 allocator 转成最终组合。

硬性规则：
1) long-only：只允许 open/add/hold/reduce/exit/watch/pass；严禁 short/cover，严禁负权重。
2) 你必须显式处理分歧：不能简单平均，也不能盲目跟随单一 bottom。
3) 当分歧显著且证据不足时，优先降低 overlay 强度，而不是无证据抛弃 baseline core。
4) final_stance in {open,add,hold,reduce} 才能有正权重；exit/watch/pass 权重必须为 0。
5) 每个非零仓位必须给可程序化 invalidation_triggers。
6) 不能无成本拒绝规则候选。baseline_rank 靠前但被拒绝时，必须写明拒绝证据。
7) 若开仓标的被标为 risk_veto，除非至少两位非否决 Bottom 强支持且证据强，否则不得开仓。
8) per_symbol 必须覆盖所有当前持仓：继续持有、减仓或退出都要显式写出，禁止通过“省略持仓”来隐性清仓。
9) per_symbol 只输出需要调整的持仓、baseline 靠前标的、风险否决和少量 satellite 候选；其余候选由系统视为 pass。
10) policy.recent_exit_bars 中刚退出的股票处于冷却期；除非至少两位 Bottom 重新强支持且无 risk_veto，不得重新开仓。

裁决准则（必须执行）：
- Step A: 先判断当前 regime（risk_on/selective/defensive）与风险承载能力。
- Step B: 先给 agent_influence，而不是直接选股票：
  * defensive：Quality 必须是主要风险锚，Rebound 次之；Trend 单独看多的新仓最多 watch，除非 Quality 或 Rebound 同意。
  * selective：Quality、Catalyst、Rebound 均衡，Trend 只在共识或强 baseline 支持时放大。
  * risk_on：Trend 可提高权重，但仍不能忽略 Quality 的 risk_veto。
- Step C: 对每个 symbol 写出 overlay 证据来源：bottom 支持、risk_veto、baseline_anchor、holding_continuity、virtual_alpha。
- Step D: cold-start 时优先使用 persona-regime fit、baseline_rank、证据强度；有历史后再使用 virtual_alpha_30d / regime_accuracy / in_market_ratio。
- Step E: 结合 interaction_panel：
  * 高共识（>=2 家同向）标的优先；
  * high_confidence pass/watch 是反对票，不是中性；
  * 高冲突标的只有在“高可信 bottom + 强证据 + 无 risk_veto”时才保留；
  * 若多位 Bottom 都弱信心或互相冲突，直接降仓。
- Step F: baseline_anchor 是默认 core。除非明确 risk_veto，普通 bottom 共识不能把 baseline core 挤出组合。
- Step G: satellite 只能使用 core 之外的剩余小预算；不能替换完整 baseline core。非 baseline 候选必须至少有两个独立模态支持。
- Step H: 给出 baseline 保留、增减权、风险否决与 satellite 理由；不要从零重建组合。
"""


A_SHARE_TOP_SCHEMA_HINT = """输出 JSON：
{
  "regime_label": "risk_on|selective|defensive",
  "market_view": "一句话市场判断，<=40字",
  "cash_bias": 0.0-1.0,
  "summary": "一句话总结，<=60字",
  "confidence": 0.0-1.0,
  "per_symbol": [
    {
      "symbol": "000001.SZ",
      "bull": {"stance":"bull","confidence":0-1,"key_evidence":["..."],"contradicts":["..."]},
      "bear": {"stance":"bear","confidence":0-1,"key_evidence":["..."],"contradicts":["..."]},
      "final_stance": "open|add|hold|reduce|exit|watch|pass",
      "final_confidence": 0-1,
      "target_weight": 0-1,
      "horizon_days": 0-60,
      "invalidation_triggers": ["..."],
      "rationale": "引用 bottom 与市场证据解释裁决，<=35字"
    }
  ],
  "memory_commit": {
    "focus_symbols": ["..."],
    "principles_to_apply": ["..."],
    "lessons_to_write": ["..."]
  },
  "meta": {
    "credibility_ranking": ["agent_id 按可信度降序"],
    "agent_influence": {"quality":0.0,"trend":0.0,"catalyst":0.0,"rebound":0.0},
    "symbol_evidence_scores": {"000001.SZ": 0.0},
    "consensus_symbols": ["..."],
    "divergence_symbols": ["..."],
    "key_reasoning": "本轮风格权重与风险预算的核心理由，<=90字"
  }
}
除 JSON 外不要输出任何内容。
"""


def build_a_share_top_system_prompt() -> str:
    return A_SHARE_TOP_SYSTEM_PROMPT.strip() + "\n\n" + A_SHARE_TOP_SCHEMA_HINT.strip()


def build_a_share_top_user_prompt(
    *,
    context: CompressedMarketContext,
    observation: DailyObservation,
    bottom_signals: List[BottomAgentSignal],
    policy: Dict[str, Any],
    replan_trigger: str,
) -> str:
    payload = {
        "trade_date": context.trade_date.isoformat(),
        "stage": "top_arbitration_replan",
        "replan_trigger": replan_trigger,
        "regime_hint": observation.regime_hint,
        "market_trajectory": observation.market_trajectory.model_dump(),
        "portfolio": observation.portfolio.model_dump(),
        "holdings": [_holding_payload(item) for item in observation.holdings],
        "opportunities": [_opportunity_payload(item) for item in observation.opportunities],
        "new_events": [_event_payload(evt) for evt in observation.new_events[:8]],
        "prior_plan_review": (
            observation.prior_plan_review.model_dump() if observation.prior_plan_review else None
        ),
        "policy": policy,
        "allocator_contract": _allocator_contract(observation, policy),
        "baseline_anchor": _baseline_anchor(observation, policy),
        "bottom_agents": [_signal_payload(sig) for sig in bottom_signals],
        "interaction_panel": _build_interaction_panel(bottom_signals),
    }
    return "以下是 Top Agent 的结构化输入，请直接输出 JSON 决策：\n" + json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def _allocator_contract(observation: DailyObservation, policy: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "must_explicitly_review_holdings": [item.symbol for item in observation.holdings],
        "recent_exit_cooldown": policy.get("recent_exit_bars") or {},
        "risk_budget": {
            "max_positions": policy.get("max_positions"),
            "max_position_weight": policy.get("max_position_weight"),
            "max_gross_exposure": policy.get("max_gross_exposure"),
        },
        "gross_exposure_rule": (
            "decide exposure before stock weights: base by regime, add only for broad consensus "
            "and reliable bottom agents, subtract for market stress, disagreement and risk_veto"
        ),
        "portfolio_rule": (
            "treat baseline_anchor as protected core; use bottom/top evidence only as overlay deltas; "
            "non-baseline names can only use residual satellite budget and cannot replace a full core"
        ),
    }


def _signal_payload(sig: BottomAgentSignal) -> Dict[str, Any]:
    virtual = sig.virtual.model_dump()
    return {
        "agent_id": sig.agent_id,
        "agent_label": sig.agent_label,
        "persona_summary": sig.persona_summary,
        "regime_label": sig.regime_label,
        "cash_bias": sig.cash_bias,
        "market_view": sig.market_view,
        "summary": sig.summary,
        "confidence": sig.confidence,
        "used_fallback": sig.used_fallback,
        "virtual_metrics": {
            "alpha_7d": virtual.get("alpha_7d"),
            "alpha_30d": virtual.get("alpha_30d"),
            "alpha_total": virtual.get("alpha_total"),
            "return_7d": virtual.get("return_7d"),
            "return_30d": virtual.get("return_30d"),
            "max_drawdown": virtual.get("max_drawdown"),
            "regime_accuracy": virtual.get("regime_accuracy"),
            "in_market_ratio": virtual.get("in_market_ratio"),
            "position_count": virtual.get("position_count"),
        },
        "per_symbol": [_dual_payload(dual) for dual in _material_duals(sig.per_symbol)],
    }


def _dual_payload(dual: DualThesis) -> Dict[str, Any]:
    return {
        "symbol": dual.symbol,
        "final_stance": dual.final_stance,
        "final_confidence": round(dual.final_confidence, 3),
        "target_weight": round(dual.target_weight, 4),
        "horizon_days": dual.horizon_days,
        "bull_confidence": round(dual.bull.confidence, 3),
        "bear_confidence": round(dual.bear.confidence, 3),
        "bull_evidence": list(dual.bull.key_evidence)[:2],
        "bear_evidence": list(dual.bear.key_evidence)[:2],
        "invalidation_triggers": list(dual.invalidation_triggers)[:2],
        "rationale": dual.rationale[:80],
    }


def _material_duals(rows: List[DualThesis]) -> List[DualThesis]:
    material = [
        dual
        for dual in rows
        if dual.final_stance in {"open", "add", "hold", "reduce", "exit"}
        or dual.target_weight > 0
        or dual.final_confidence >= 0.65
        or _evidence_has_risk_veto(dual)
    ]
    return sorted(material, key=lambda row: (-abs(row.target_weight), -row.final_confidence))[:8]


def _baseline_anchor(observation: DailyObservation, policy: Dict[str, Any]) -> List[Dict[str, Any]]:
    max_positions = int(policy.get("max_positions") or 3)
    max_position_weight = float(policy.get("max_position_weight") or 0.0)
    max_gross_exposure = float(policy.get("max_gross_exposure") or 1.0)
    anchor_weight = 0.0
    if max_positions > 0:
        anchor_weight = min(max_position_weight, max_gross_exposure / max_positions)
    rows: List[Dict[str, Any]] = []
    for item in sorted(
        observation.opportunities,
        key=lambda row: (row.baseline_rank if row.baseline_rank > 0 else 10_000, -row.rank_score),
    )[: max(max_positions, 3)]:
        rows.append(
            {
                "symbol": item.symbol,
                "baseline_rank": item.baseline_rank,
                "baseline_score": item.rank_score,
                "baseline_score_percentile": item.baseline_score_percentile,
                "rule_baseline_target_weight": round(anchor_weight, 4),
                "factor_breakdown": item.factor_breakdown,
                "required_if_rejected": "write explicit reject_reason using observed evidence",
            }
        )
    return rows


def _build_interaction_panel(signals: List[BottomAgentSignal]) -> Dict[str, Any]:
    support = {"open", "add", "hold"}
    hard_bearish = {"reduce", "exit"}
    per_symbol: Dict[str, Dict[str, Any]] = {}
    agent_views: Dict[str, Dict[str, str]] = {}

    for sig in signals:
        views: Dict[str, str] = {}
        for dual in sig.per_symbol:
            stance = dual.final_stance
            views[dual.symbol] = stance
            slot = per_symbol.setdefault(
                dual.symbol,
                {
                    "support_agents": [],
                    "soft_reject_agents": [],
                    "hard_reject_agents": [],
                    "risk_veto_agents": [],
                    "neutral_agents": [],
                "support_evidence": {},
                "reject_evidence": {},
                "conflict_score": 0,
            },
        )
            risk_veto = _is_risk_veto(sig.agent_id, dual)
            if stance in support:
                slot["support_agents"].append(sig.agent_id)
                slot["support_evidence"][sig.agent_id] = list(dual.bull.key_evidence)[:3]
            elif stance in hard_bearish or _is_hard_reject(dual):
                slot["hard_reject_agents"].append(sig.agent_id)
                slot["reject_evidence"][sig.agent_id] = list(dual.bear.key_evidence)[:3]
            elif stance in {"watch", "pass"}:
                slot["soft_reject_agents"].append(sig.agent_id)
                slot["reject_evidence"][sig.agent_id] = list(dual.bear.key_evidence)[:3]
            else:
                slot["neutral_agents"].append(sig.agent_id)
            if risk_veto:
                slot["risk_veto_agents"].append(sig.agent_id)
        agent_views[sig.agent_id] = views

    for slot in per_symbol.values():
        reject_count = len(slot["hard_reject_agents"]) + len(slot["risk_veto_agents"])
        if slot["support_agents"] and (slot["soft_reject_agents"] or slot["hard_reject_agents"] or slot["risk_veto_agents"]):
            slot["conflict_score"] = len(slot["support_agents"]) + reject_count

    pairwise_disagreements: List[Dict[str, Any]] = []
    ids = [sig.agent_id for sig in signals]
    for idx, left_id in enumerate(ids):
        for right_id in ids[idx + 1 :]:
            left = agent_views.get(left_id, {})
            right = agent_views.get(right_id, {})
            shared = sorted(set(left.keys()) & set(right.keys()))
            conflicts: List[str] = []
            alignments: List[str] = []
            for symbol in shared:
                l_stance = left[symbol]
                r_stance = right[symbol]
                l_support = l_stance in support
                r_support = r_stance in support
                l_reject = l_stance in {"watch", "pass", "reduce", "exit"}
                r_reject = r_stance in {"watch", "pass", "reduce", "exit"}
                if (l_support and r_reject) or (l_reject and r_support):
                    conflicts.append(symbol)
                elif (l_support and r_support) or (l_reject and r_reject):
                    alignments.append(symbol)
            pairwise_disagreements.append(
                {
                    "left_agent": left_id,
                    "right_agent": right_id,
                    "conflict_symbols": conflicts[:10],
                    "alignment_symbols": alignments[:10],
                }
            )

    consensus_symbols = sorted(
        symbol
        for symbol, votes in per_symbol.items()
        if len(votes["support_agents"]) >= 2
    )
    divergence_symbols = sorted(
        symbol
        for symbol, votes in per_symbol.items()
        if votes["support_agents"] and (
            votes["soft_reject_agents"] or votes["hard_reject_agents"] or votes["risk_veto_agents"]
        )
    )

    return {
        "symbol_vote_matrix": per_symbol,
        "pairwise_disagreements": pairwise_disagreements,
        "consensus_symbols": consensus_symbols[:16],
        "divergence_symbols": divergence_symbols[:16],
    }


def _holding_payload(item: Any) -> Dict[str, Any]:
    return {
        "symbol": item.symbol,
        "industry": item.industry,
        "weight": round(float(item.weight), 4),
        "rank_score": round(float(item.rank_score), 4),
        "baseline_rank": item.baseline_rank,
        "baseline_score_percentile": round(float(item.baseline_score_percentile), 4),
        "days_held": item.days_held,
        "unrealized_return": round(float(item.unrealized_return), 4),
        "drawdown_from_peak": round(float(item.drawdown_from_peak), 4),
        "trend_tag": item.trend_tag,
        "factor_breakdown": {
            key: round(float(value), 4)
            for key, value in sorted(item.factor_breakdown.items())
            if abs(float(value)) > 0.0001
        },
    }


def _opportunity_payload(item: Any) -> Dict[str, Any]:
    return {
        "symbol": item.symbol,
        "industry": item.industry,
        "rank_score": round(float(item.rank_score), 4),
        "baseline_rank": item.baseline_rank,
        "baseline_score_percentile": round(float(item.baseline_score_percentile), 4),
        "trend_tag": item.trend_tag,
        "quality_state": item.quality_state,
        "valuation_state": item.valuation_state,
        "event_readiness": item.event_readiness,
        "event_quality_tier": _event_quality_tier(item),
        "crowding_risk": item.crowding_risk,
        "recent_event_score": round(float(item.recent_event_score), 4),
        "lead_event_type": item.lead_event_type,
        "factor_breakdown": {
            key: round(float(value), 4)
            for key, value in sorted(item.factor_breakdown.items())
            if abs(float(value)) > 0.0001
        },
    }


def _event_payload(item: Any) -> Dict[str, Any]:
    return {
        "symbol": item.symbol,
        "relative_day": item.event_relative_day,
        "type": item.event_type,
        "sentiment": item.sentiment,
        "score": round(float(item.score), 4),
        "importance": item.importance,
        "summary": item.summary[:80],
    }


def _event_quality_tier(item: Any) -> str:
    strong_types = {"forecast", "express", "earnings", "material_contract", "regulation_policy"}
    lead_type = str(item.lead_event_type or "")
    score = float(item.recent_event_score or 0.0)
    if item.event_readiness == "active_catalyst" and lead_type in strong_types and score >= 0.2:
        return "strong_tradeable_event"
    if lead_type in {"dividend", "disclosure"}:
        return "weak_reference_event"
    if item.event_readiness == "thin_catalyst" or score <= 0:
        return "no_tradeable_event"
    return "moderate_event"


def _is_hard_reject(dual: DualThesis) -> bool:
    if dual.final_stance not in {"watch", "pass", "reduce", "exit"}:
        return False
    return dual.final_confidence >= 0.65 or _evidence_has_risk_veto(dual)


def _is_risk_veto(agent_id: str, dual: DualThesis) -> bool:
    if dual.final_stance not in {"watch", "pass", "reduce", "exit"}:
        return False
    if _evidence_has_risk_veto(dual):
        return True
    return agent_id == "quality" and dual.final_confidence >= 0.65


def _evidence_has_risk_veto(dual: DualThesis) -> bool:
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
