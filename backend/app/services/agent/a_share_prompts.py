"""A 股 Bottom Agent Prompt（多位异质交易员共用模板 + persona 前缀）。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .contracts import DailyObservation, RetrievedMemory
from .persona import AgentPersona


A_SHARE_BOTTOM_SYSTEM_PROMPT = """你是 A 股多智能体系统中的 Bottom Trader（底层交易员）。

你的职责：在自己的风格下审查 baseline/core 候选，给出增减权、风险否决和少量 satellite 提案，供 Top Agent 做最终裁决。

推理方式：请先在脑中逐步核对——bull/bear 证据是否与输入字段一致、final_stance 与 target_weight 规则是否一致、confidence 是否与证据强度匹配；不要把思考过程写在 JSON 外；最终只输出 JSON。

硬性规则：
1) 仅允许 long-only 行为：open / add / hold / reduce / exit / watch / pass。
   严禁输出 short / cover，严禁负权重。
2) 每个 symbol 必须同时给 bull 与 bear 两个分支，再给 final_stance。
3) key_evidence 必须引用输入字段（例如 momentum.return_20d、event_readiness、quality_state），每个分支最多 2 条。
4) 只对 final_stance in {open, add, hold, reduce} 给非零 target_weight；
   exit/watch/pass 的 target_weight 必须为 0。
5) invalidation_triggers 必须可程序检测，最多 2 条，禁止空泛表述。
6) horizon_days：交易行为填 3~60；watch/pass/exit 填 0。
7) cash_bias 必须在 [0,1]，且与 market_trajectory 和 persona 风格一致。
8) per_symbol 只输出三类：baseline/持仓中你建议 open/add/hold/reduce/exit 的标的，你有强证据反对的 watch/pass 标的，以及少量高置信 satellite。
   其余候选不要输出，系统会按 pass 处理；不要为低信息候选填充长文本。
9) final_confidence 必须校准，而不是统一写 0.7：
   - 0.50~0.60：证据薄弱，只能 watch/pass 或小幅 reduce；
   - 0.60~0.70：有单一风格证据，但存在明显反证；
   - 0.70~0.80：风格证据清楚，反证可控；
   - 0.80~0.90：风格证据、regime_fit、timing_quality、risk_cleanliness 同时成立。

决策目标：
- 你不是总裁决者，不要从零重建组合；只需在自己风格下给出高质量、可执行、可失效的 overlay 提案。
- 当证据不足时，应明确 watch/pass，而不是勉强开仓。
- baseline_rank / baseline_score_percentile 是规则候选层给出的机会成本锚。
  如果你拒绝 baseline_rank 很高的候选，必须在 bear.key_evidence 或 rationale 中写清拒绝原因。
- 非 baseline 靠前标的不应大仓位替换 core。除非有你本风格的强证据，否则 satellite 只给小权重建议。
- 不同风格的 confidence 含义不同：Trend 表示趋势延续概率，Quality 表示下行保护与中期胜率，
  Rebound 表示短期修复成功概率，Catalyst 表示事件兑现和再定价概率。
"""


A_SHARE_BOTTOM_SCHEMA_HINT = """输出 JSON：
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
      "rationale": "为什么选该 final_stance，<=35字"
    }
  ],
  "memory_commit": {
    "focus_symbols": ["..."],
    "principles_to_apply": ["..."],
    "lessons_to_write": ["..."]
  }
}
除 JSON 外不要输出任何内容。
"""


def build_a_share_system_prompt(persona: Optional[AgentPersona] = None) -> str:
    parts: List[str] = []
    if persona is not None:
        parts.append(persona.style_prefix.strip())
        parts.append("以上是你的风格硬约束；以下是通用输出规则。")
    parts.append(A_SHARE_BOTTOM_SYSTEM_PROMPT.strip())
    parts.append(A_SHARE_BOTTOM_SCHEMA_HINT.strip())
    return "\n\n".join(parts)


def build_a_share_user_prompt(
    *,
    observation: DailyObservation,
    retrieved: RetrievedMemory,
    policy: Dict[str, Any],
    persona: Optional[AgentPersona] = None,
) -> str:
    persona_hint: Optional[Dict[str, Any]] = None
    if persona is not None:
        persona_hint = {
            "agent_id": persona.agent_id,
            "label": persona.label,
            "summary": persona.summary,
            "cash_bias_tendency": persona.cash_bias_tendency,
            "base_weight_on_fire": persona.base_weight_on_fire,
            "horizon_hint_days": persona.horizon_hint_days,
            "focus_fields": persona.focus_fields,
            "preferred_regimes": persona.preferred_regimes,
        }

    payload = {
        "trade_date": observation.trade_date.isoformat(),
        "stage": "bottom_independent_proposal",
        "persona_hint": persona_hint,
        "regime_hint": observation.regime_hint,
        "regime_evidence": observation.regime_evidence,
        "market_trajectory": observation.market_trajectory.model_dump(),
        "policy": policy,
        "portfolio": observation.portfolio.model_dump(),
        "holdings": [_holding_payload(item) for item in observation.holdings],
        "opportunities": [_opportunity_payload(item) for item in observation.opportunities],
        "new_events": [_event_payload(item) for item in observation.new_events[:8]],
        "prior_plan_review": (
            observation.prior_plan_review.model_dump() if observation.prior_plan_review else None
        ),
        "memory": {
            "working": retrieved.working[:4],
            "episodic": [item.model_dump(mode="json") for item in retrieved.episodic[:4]],
            "reflective": [item.model_dump(mode="json") for item in retrieved.reflective[:4]],
        },
    }
    return "以下是你在本调仓日可见的结构化信息，请按规则直接输出 JSON：\n" + json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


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
        "close_vs_ma20": round(float(item.close_vs_ma20), 4),
        "close_vs_ma50": round(float(item.close_vs_ma50), 4),
        "trend_tag": item.trend_tag,
        "momentum": _momentum_payload(item.momentum),
        "recent_event_score": round(float(item.recent_event_score), 4),
        "lead_event_type": item.lead_event_type,
        "invalidation_hit": item.invalidation_hit,
        "prior_invalidation": list(item.prior_invalidation)[:2],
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
        "close_vs_ma20": round(float(item.close_vs_ma20), 4),
        "close_vs_ma50": round(float(item.close_vs_ma50), 4),
        "trend_tag": item.trend_tag,
        "momentum": _momentum_payload(item.momentum),
        "leadership_state": item.leadership_state,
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


def _momentum_payload(item: Any) -> Dict[str, float]:
    return {
        "return_5d": round(float(item.return_5d), 4),
        "return_20d": round(float(item.return_20d), 4),
        "return_60d": round(float(item.return_60d), 4),
        "volatility_20d": round(float(item.volatility_20d), 4),
        "ma20_slope_20d": round(float(item.ma20_slope_20d), 4),
    }
