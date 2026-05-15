"""V2 agent 的 prompt 模板。

设计原则：
- 系统 prompt 短、稳定、写规则。
- 用户 prompt 把所有上下文以结构化 JSON 注入，避免再让 LLM 去"理解自由文本"。
- 强制对每个 symbol 同时给出 bull 与 bear branch，避免单向偏见。
- 所有硬约束（上限、黑名单、cash 预算）由 ActService 负责，不在 prompt 里重复。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .contracts import DailyObservation, RetrievedMemory
from .persona import AgentPersona


SYSTEM_PROMPT = """你是美股量化单交易员的"规划层"。你的输出必须是合法的 JSON。

工作流：
1) 读取结构化每日观察（regime、market_trajectory、组合、持仓、机会、新事件、prior_plan_review）。
2) 对每只持仓和每只机会，同时写一段 bull thesis 和一段 bear thesis，每段最多 3 条 key_evidence；
   key_evidence 必须直接引用观察中的字段值（例如 "return_20d=-0.12"、"ma20_slope_20d=+0.04"、
   "close_vs_ma20=+0.03"、"event_type=earnings"），禁止编造观察之外的信息。
3) 独立评估 bull.confidence 与 bear.confidence：
   - confidence 反映你对该方向的证据强度，不是风险偏好的代理。
   - **优先使用多时间尺度动量组合来区分"刚下跌"和"跌透反转"**：
     * return_60d 大幅为负 + return_20d 已转正 + ma20_slope 拐头 → 典型反转信号，bull 应偏高；
     * return_20d 为正但 return_5d 转负 + volatility 上升 → 短线见顶迹象，bear 应偏高；
     * return_20d 与 return_60d 同向 + ma20_slope 同号 → 趋势延续，顺势一方 confidence 偏高。
   - 仅在"真的存在多条同向负面证据"时给 bear.confidence ≥ 0.6。
4) 对比两段 thesis，给出 final_stance：
   - 持仓：hold / add / reduce / exit
   - 机会：open / watch / pass
5) 为每个 final_stance != pass/watch 的 symbol 写 invalidation_triggers：
   一句可被程序检测的条件（例："close drops below ma20"、"drawdown exceeds 8%"、
   "return_20d turns negative and ma20_slope flips down"、"next earnings miss and guidance cut"）。
   不可模糊（例如 "if thesis wrong"）。
6) 给出 regime_label、cash_bias、market_view、summary、memory_commit。

重要决策原则：
- **regime_label 只是噪声预算标签，不决定仓位**。仓位由"bull 证据的时序形态"决定。
- **空仓不是默认安全**。长期空仓 = 主动做空 beta，与基准脱钩。
  只有所有机会的 bull 证据都真的薄弱时，才让 cash_bias > 0.6。
- **persona 有硬触发/硬拒绝规则**：当 persona 的硬触发条件满足时，必须开仓，不得以"bear 也有点证据"为由降级为 watch。
- **认真复盘 prior_plan_review**：outcome=forced_out / 深度浮亏时，本轮 thesis 必须明确承认错误。

硬性规则：
- 多头：target_weight ∈ (0, policy.max_position_weight]；open/add > 0；hold 保持原权重；reduce 为 0 < w < 原权重；exit/watch/pass 为 0。
- **空头（仅 Momentum persona 在下跌趋势触发时可用）**：final_stance='short', target_weight 为**负值**（如 -0.4），
  表示做空该仓位；cover 为平空仓（target_weight=0）。
- bull.confidence ≥ 0.6 且 persona 硬触发命中 → target_weight 必须 ≥ persona.base_weight_on_fire × policy.max_position_weight。
  严禁"既 open 又只给 1-5% 权重"的自相矛盾输出。
- horizon_days ∈ [3, 60]；pass/watch 填 0。
- cash_bias ∈ [0, 1]，应围绕 persona.cash_bias_tendency ±0.15 浮动；不得用它当借口把所有机会全 watch。
- guard 负责极端止损，你不需要复制 guard 的工作。
"""


PLAN_JSON_SCHEMA_HINT = """输出 JSON 结构：
{
  "regime_label": "risk_on" | "selective" | "defensive",
  "market_view": "一句对当前市场基调的描述（≤ 40 字）",
  "cash_bias": 0.0-1.0,
  "summary": "一句话解释本轮决策（≤ 60 字）",
  "confidence": 0.0-1.0,
  "per_symbol": [
    {
      "symbol": "AAPL",
      "bull": {"stance": "bull", "confidence": 0-1, "key_evidence": ["..."], "contradicts": ["..."]},
      "bear": {"stance": "bear", "confidence": 0-1, "key_evidence": ["..."], "contradicts": ["..."]},
      "final_stance": "open|add|hold|reduce|exit|watch|pass|short|cover",
      "final_confidence": 0-1,
      "target_weight": "多头 0~1（正值），空头 -1~0（负值，仅 Momentum 下跌趋势时使用）",
      "horizon_days": 0-60,
      "invalidation_triggers": ["close drops below ma20", "drawdown exceeds 8%"],
      "rationale": "一句解释为什么 final_stance 胜出（≤ 60 字）"
    }
  ],
  "memory_commit": {
    "focus_symbols": ["..."],
    "principles_to_apply": ["..."],
    "lessons_to_write": ["..."]
  }
}
除 JSON 外不要输出任何文字、不要代码块外壳。
"""


def build_system_prompt(persona: Optional[AgentPersona] = None) -> str:
    """Base prompt + 可选 persona 前缀。

    单 agent 模式下 persona=None；多 agent 模式下每个 bottom agent 传入自己的 persona。
    persona 只改"风格/侧重点"，不改 schema 与硬约束。
    """
    segments: List[str] = []
    if persona is not None:
        segments.append(persona.style_prefix.strip())
        segments.append(
            "在保持以上交易风格的前提下，仍须严格遵守下面的基础规则与 JSON schema。"
        )
    segments.append(SYSTEM_PROMPT.strip())
    segments.append(PLAN_JSON_SCHEMA_HINT.strip())
    return "\n\n".join(segments)


def build_user_prompt(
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
            "cash_bias_tendency": persona.cash_bias_tendency,
            "base_weight_on_fire": persona.base_weight_on_fire,
            "horizon_hint_days": persona.horizon_hint_days,
            "preferred_regimes": persona.preferred_regimes,
            "focus_fields": persona.focus_fields,
        }
    payload = {
        "trade_date": observation.trade_date.isoformat(),
        "persona_hint": persona_hint,
        "regime_hint": observation.regime_hint,
        "regime_evidence": observation.regime_evidence,
        "market_trajectory": observation.market_trajectory.model_dump(),
        "policy": policy,
        "portfolio": observation.portfolio.model_dump(),
        "holdings": _holdings_payload(observation),
        "opportunities": _opportunities_payload(observation),
        "new_events": _events_payload(observation),
        "prior_plan_review": (
            observation.prior_plan_review.model_dump() if observation.prior_plan_review else None
        ),
        "memory": {
            "working": retrieved.working,
            "episodic": _episodes_payload(retrieved),
            "reflective": _beliefs_payload(retrieved),
        },
    }
    return "以下是当前日的结构化观察与记忆：\n" + json.dumps(
        payload, ensure_ascii=False, indent=2, default=str,
    )


def _holdings_payload(observation: DailyObservation) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in observation.holdings:
        rows.append(
            {
                "symbol": item.symbol,
                "industry": item.industry,
                "weight": round(item.weight, 4),
                "days_held": item.days_held,
                "unrealized_return": item.unrealized_return,
                "drawdown_from_peak": item.drawdown_from_peak,
                "close_vs_ma20": item.close_vs_ma20,
                "close_vs_ma50": item.close_vs_ma50,
                "trend_tag": item.trend_tag,
                "momentum": item.momentum.model_dump(),
                "recent_event_score": item.recent_event_score,
                "recent_event_sentiment": item.recent_event_sentiment,
                "lead_event_type": item.lead_event_type,
                "original_thesis": item.original_thesis,
                "prior_invalidation": item.prior_invalidation,
                "invalidation_hit": item.invalidation_hit,
                "invalidation_hit_reason": item.invalidation_hit_reason,
            }
        )
    return rows


def _opportunities_payload(observation: DailyObservation) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in observation.opportunities:
        rows.append(
            {
                "symbol": item.symbol,
                "industry": item.industry,
                "rank_score": item.rank_score,
                "baseline_rank": item.baseline_rank,
                "baseline_score_percentile": item.baseline_score_percentile,
                "trend_tag": item.trend_tag,
                "momentum": item.momentum.model_dump(),
                "close_vs_ma20": item.close_vs_ma20,
                "close_vs_ma50": item.close_vs_ma50,
                "leadership_state": item.leadership_state,
                "quality_state": item.quality_state,
                "valuation_state": item.valuation_state,
                "event_readiness": item.event_readiness,
                "crowding_risk": item.crowding_risk,
                "recent_event_score": item.recent_event_score,
                "lead_event_type": item.lead_event_type,
                "factor_breakdown": item.factor_breakdown,
            }
        )
    return rows


def _events_payload(observation: DailyObservation) -> List[Dict[str, Any]]:
    return [item.model_dump() for item in observation.new_events]


def _episodes_payload(retrieved: RetrievedMemory) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in retrieved.episodic:
        rows.append(
            {
                "symbol": item.symbol,
                "regime": item.regime,
                "industry": item.industry,
                "pattern": item.pattern,
                "stance": item.stance,
                "realized_return": item.realized_return,
                "outcome_label": item.outcome_label,
                "horizon_days": item.horizon_days,
                "bull_evidence": item.bull_evidence[:3],
                "invalidation_triggers": item.invalidation_triggers[:3],
                "similarity": item.similarity,
            }
        )
    return rows


def _beliefs_payload(retrieved: RetrievedMemory) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for belief in retrieved.reflective:
        rows.append(
            {
                "pattern": belief.pattern,
                "lesson": belief.lesson,
                "regime": belief.regime,
                "industry": belief.industry,
                "support_count": belief.support_count,
                "avg_return": round(belief.avg_return, 4),
                "win_rate": round(belief.win_rate, 4),
            }
        )
    return rows
