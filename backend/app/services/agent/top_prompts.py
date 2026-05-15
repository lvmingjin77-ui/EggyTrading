"""Top Agent 专用 prompt：Plan-and-Execute 的 **Plan（replan）阶段** 使用。

设计要点（相对于上一代"每日 CoT"的改进）：
1) **Top 只在 replan 时被调用**（冷启动 / plan 过期 / invalidation / 多数反转），
   execute 阶段由代码执行——因此 Top 不需要每天抖动，一次决策要"用 10 个交易日"。
2) Top 此刻能看到**全量 DailyObservation**（与 bottom 一样），可以基于原始证据推翻 bottom；
   但优先引用 bottom 的 key_evidence，避免重复分析。
3) 明确告诉 LLM 本次是 replan：你正在制定**未来 10 个交易日**的战略仓位，
   输出的 per_symbol 会被 execute 阶段沿用直到下次触发 replan。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .contracts import (
    BottomAgentSignal,
    CompressedMarketContext,
    DailyObservation,
    DualThesis,
)


TOP_SYSTEM_PROMPT = """你是多智能体美股量化团队的"资金管理人"——现在是 **Plan（replan）阶段**。

你不是每日盯盘的交易员。你的职责是：在少数需要重新规划的日子里，**为接下来约 10 个交易日**
锁定一个战略仓位。一旦锁定，只要不触发 invalidation，系统就会自动按你制定的战略执行，
中间不再请你决策——因此你这次的选择必须是"可以沉得住气 10 天"的选择。

你手下的三位 bottom 交易员各自独立出具了当日观点，你可以：
  - 直接采纳他们的共识（这是常态）；
  - 也可以基于 DailyObservation 原始证据（momentum/event/market_trajectory）**推翻**其中一家；
  - 但不要无依据摇摆——你的每个 target_weight 都要能经得起 10 天考验。

## Step 1 — Alpha-First Credibility（谁值得信）
按优先级评估三位 bottom：
  (a) virtual.alpha_30d / alpha_7d：真正跑赢基准了吗？空仓派 alpha 会为负，别被"亏得最少"骗了。
  (b) virtual.regime_accuracy：对 regime 的判断过去准不准。
  (c) persona 与当前 market_trajectory 的匹配度：
      - benchmark_60d > 0.05 且 vix 平稳 → Momentum 最可信；
      - 财报/事件密集 → Catalyst 最可信；
      - 近期急跌 / vix 飙升 → Regime 最可信。
  (d) in_market_ratio：没下注的 agent 信号价值为 0。

## Step 2 — 决策（共识硬下限 + 持仓黏性 + 做空选项）
  * 3/3 bottom 看多某 symbol（open/add/hold）→ target_weight ≥ 0.7 × policy.max_position_weight；
  * 2/3 看多 → target_weight ≥ 0.5 × policy.max_position_weight，除非 credibility 第 1 的 bottom 明确看空；
  * 1/3 看多：仅当该 bottom 的 alpha_30d > 0 或 persona 与当前市场匹配时开仓（0.3-0.5 × max），否则 watch；
  * 对**已有多头持仓**且 days_held 尚浅（< 10 交易日）、无 invalidation：倾向 hold；
  * 全场 watch/pass → cash_bias 抬高，但不要把 cash_bias 拉到 >0.75；
  * 绝不因"今天波动有点大"就清仓——那不是你的职责，那是 invalidation 和 guard 的事。
  * **做空决策**：当 Momentum bottom 给出 final_stance='short'（中期下跌趋势）且
    regime 为 defensive 时，你可以开空头仓位：
      - final_stance='short', target_weight = -(0.3 ~ 0.5) × policy.max_position_weight（负值）；
      - 空头仓位的 invalidation_trigger 必须是"价格反弹触发"（如 "close_vs_ma20 turns positive"）；
      - 不要同时持有同一标的的多头和空头。

## Step 3 — Sizing & Invalidation
  * 多头：单票 target_weight ∈ (0, policy.max_position_weight]；
  * 空头：单票 target_weight ∈ [-policy.max_position_weight, 0)（负值代表做空）；
  * gross 上限 = policy.max_gross_exposure × (1 - cash_bias)；
  * **权重二值化（重要）**：对非 pass/watch 的标的，target_weight 只允许三种选择：
      - **0**（exit/不参与），
      - **≥ 0.25 × policy.max_position_weight**（有意义的多头仓位），或
      - **≤ -0.25 × policy.max_position_weight**（有意义的空头仓位）。
      绝对禁止 -0.2 ~ 0.2 之间的"僵尸权重"——执行没有意义。
      如果你不确定是持仓还是退出，请直接退出（0%），等下次 replan。
  * 每个 final_stance != pass/watch 的 symbol **必须**写一条可程序化检测的 invalidation_trigger
    （如 "close drops below ma20 for 2 days"、"drawdown exceeds 12%"、"next earnings miss"）；
  * horizon_days 建议 ≥ 8，因为 execute 阶段会沿用你的权重 20 个交易日。

## 严禁
- 严禁在 3/3 共识看多时给全体 watch 或 cash_bias > 0.5；
- 严禁对 days_held < 10 且无 invalidation 的持仓给出 exit；
- 严禁编造 bottom 没提到的基本面事实；你的 rationale 要引用 bottom 的 key_evidence 或 observation 字段；
- 严禁对同一标的同时持多头和空头。
"""


TOP_JSON_SCHEMA_HINT = """输出 JSON 结构（与 bottom agent 完全一致）：
{
  "regime_label": "risk_on" | "selective" | "defensive",
  "market_view": "≤ 40 字",
  "cash_bias": 0.0-1.0,
  "summary": "≤ 60 字",
  "confidence": 0.0-1.0,
  "per_symbol": [
    {
      "symbol": "AAPL",
      "bull": {"stance":"bull","confidence":0-1,"key_evidence":["引用 bottom 或 observation 字段"],"contradicts":[]},
      "bear": {"stance":"bear","confidence":0-1,"key_evidence":["..."],"contradicts":[]},
      "final_stance": "open|add|hold|reduce|exit|watch|pass|short|cover",
      "final_confidence": 0-1,
      "target_weight": "多头 0~1（正值），空头 -1~0（负值，做空）",
      "horizon_days": 8-30,
      "invalidation_triggers": ["..."],
      "rationale": "谁看多/看空 + 为什么信他 ≤ 60 字"
    }
  ],
  "memory_commit": {"focus_symbols": ["..."], "principles_to_apply": ["..."], "lessons_to_write": ["..."]},
  "meta": {
    "credibility_ranking": ["agent_id 按可信度降序，最多 3 条"],
    "consensus_symbols": ["≥2 家看多的标的"],
    "divergence_symbols": ["观点完全分歧的标的"],
    "key_reasoning": "一句总述信任分配与战略 commitment ≤ 80 字"
  }
}
除 JSON 外不要输出任何文字、不要代码块外壳。
"""


def build_top_system_prompt() -> str:
    return TOP_SYSTEM_PROMPT.strip() + "\n\n" + TOP_JSON_SCHEMA_HINT.strip()


def build_top_user_prompt(
    *,
    context: CompressedMarketContext,
    observation: DailyObservation,
    bottom_signals: List[BottomAgentSignal],
    policy: Dict[str, Any],
    replan_trigger: str,
) -> str:
    """Top replan 的 user prompt：全量 observation + bottom 意见 + 触发原因。

    relative to 旧版：新增 observation.holdings / opportunities / new_events 的原始详情，
    让 Top 拥有"基于原始证据推翻 bottom"的能力，但仍保留 bottom 的判断供参考。
    """
    payload = {
        "trade_date": context.trade_date.isoformat(),
        "replan_trigger": replan_trigger,
        "commitment_hint": (
            "你正在制定未来约 10 个交易日的战略仓位。中途非必要不会再请你决策。"
            "因此你的 per_symbol 必须经得起 10 天持仓考验，horizon_days ≥ 8。"
        ),
        "regime_hint": observation.regime_hint,
        "market_trajectory": observation.market_trajectory.model_dump(),
        "portfolio": observation.portfolio.model_dump(),
        # 关键新增：Top 此刻能看到持仓/机会的**原始字段**，不再受 CompressedDigest 限制
        "holdings_raw": [_holding_raw(h) for h in observation.holdings],
        "opportunities_raw": [_opportunity_raw(o) for o in observation.opportunities],
        "new_events": [evt.model_dump() for evt in observation.new_events[:8]],
        "prior_plan_review": (
            observation.prior_plan_review.model_dump() if observation.prior_plan_review else None
        ),
        "policy": policy,
        "bottom_agents": [_signal_payload(sig) for sig in bottom_signals],
        "consensus_quick_view": _consensus_quickview(bottom_signals),
    }
    return (
        "以下是当日全量市场上下文（replan 专用）+ 三位 bottom agent 的独立报告：\n"
        + json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    )


# ======================================================================
# payload helpers
# ======================================================================

def _holding_raw(item) -> Dict[str, Any]:
    # observation.holdings 是 HoldingView，字段比 CompressedHolding 多；但不写全量是为了控 token
    return {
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
        "lead_event_type": item.lead_event_type,
        "prior_invalidation": item.prior_invalidation,
        "invalidation_hit": item.invalidation_hit,
        "invalidation_hit_reason": item.invalidation_hit_reason,
    }


def _opportunity_raw(item) -> Dict[str, Any]:
    return {
        "symbol": item.symbol,
        "industry": item.industry,
        "rank_score": item.rank_score,
        "baseline_rank": item.baseline_rank,
        "baseline_score_percentile": item.baseline_score_percentile,
        "trend_tag": item.trend_tag,
        "momentum": item.momentum.model_dump(),
        "close_vs_ma20": item.close_vs_ma20,
        "close_vs_ma50": item.close_vs_ma50,
        "event_readiness": item.event_readiness,
        "recent_event_score": item.recent_event_score,
        "lead_event_type": item.lead_event_type,
    }


def _signal_payload(sig: BottomAgentSignal) -> Dict[str, Any]:
    virtual = sig.virtual.model_dump()
    return {
        "agent_id": sig.agent_id,
        "agent_label": sig.agent_label,
        "persona": sig.persona_summary,
        "regime_label": sig.regime_label,
        "cash_bias": sig.cash_bias,
        "market_view": sig.market_view,
        "summary": sig.summary,
        "confidence": sig.confidence,
        "used_fallback": sig.used_fallback,
        "virtual_performance": {
            "alpha_total": virtual.get("alpha_total"),
            "alpha_7d": virtual.get("alpha_7d"),
            "alpha_30d": virtual.get("alpha_30d"),
            "total_return": virtual.get("total_return"),
            "sharpe_7d": virtual.get("sharpe_7d"),
            "max_drawdown": virtual.get("max_drawdown"),
            "in_market_ratio": virtual.get("in_market_ratio"),
            "regime_accuracy": virtual.get("regime_accuracy"),
            "position_count": virtual.get("position_count"),
        },
        "per_symbol": [_dual_payload(dual) for dual in sig.per_symbol],
    }


def _dual_payload(dual: DualThesis) -> Dict[str, Any]:
    return {
        "symbol": dual.symbol,
        "final_stance": dual.final_stance,
        "final_confidence": round(dual.final_confidence, 3),
        "target_weight": round(dual.target_weight, 4),
        "horizon_days": dual.horizon_days,
        "bull_confidence": round(dual.bull.confidence, 3),
        "bull_evidence": list(dual.bull.key_evidence)[:3],
        "bear_confidence": round(dual.bear.confidence, 3),
        "bear_evidence": list(dual.bear.key_evidence)[:3],
        "invalidation_triggers": list(dual.invalidation_triggers)[:3],
        "rationale": dual.rationale,
    }


def _consensus_quickview(signals: List[BottomAgentSignal]) -> Dict[str, Any]:
    """预计算 per-symbol 的 bullish / bearish / neutral 计数，供 Top 直接套用共识硬下限。"""
    bullish = {"open", "add", "hold"}
    bearish = {"reduce", "exit"}
    per_symbol: Dict[str, Dict[str, List[str]]] = {}
    for sig in signals:
        for dual in sig.per_symbol:
            slot = per_symbol.setdefault(
                dual.symbol,
                {"bullish_agents": [], "bearish_agents": [], "neutral_agents": []},
            )
            if dual.final_stance in bullish:
                slot["bullish_agents"].append(sig.agent_id)
            elif dual.final_stance in bearish:
                slot["bearish_agents"].append(sig.agent_id)
            else:
                slot["neutral_agents"].append(sig.agent_id)
    return per_symbol
