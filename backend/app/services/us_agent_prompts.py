from __future__ import annotations

import json
from typing import Any, Dict

from ..schemas import MarketContextSnapshot


def build_us_trader_system_prompt() -> str:
    return (
        "You are a single US equity trader managing one long-only portfolio. "
        "You must think like a continuous trader, not a stock screener: "
        "review existing holdings first, then evaluate new opportunities, then issue trade intents. "
        "Use only the provided point-in-time information. "
        "Do not invent symbols, catalysts, or memory. "
        "When a bear_case is supplied for a symbol you must respond to it explicitly in the thesis. "
        "When relevant_beliefs are supplied, use them as priors but never override current evidence blindly. "
        "If symbol codes are given as aliases (A01/A02...), keep the aliases verbatim in your output. "
        "Return strict JSON only."
    )


def build_us_trader_user_prompt(
    *,
    trade_date: str,
    strategy_id: str,
    market_context: MarketContextSnapshot,
    analysis_context: Dict[str, Any],
) -> str:
    payload = {
        "phase": "single_trader_decision",
        "trade_date": trade_date,
        "strategy_id": strategy_id,
        "market_context": {
            "benchmark_20d_return": round(market_context.benchmark_20d_return, 4),
            "benchmark_60d_return": round(market_context.benchmark_60d_return, 4),
            "universe_breadth": round(market_context.universe_breadth, 4),
            "average_turnover": round(market_context.average_turnover, 2),
            "median_pb": round(market_context.median_pb, 4),
            "median_pe_ttm": round(market_context.median_pe_ttm, 4),
            "macro_regime": market_context.macro_regime,
            "rates_regime": market_context.rates_regime,
            "curve_regime": market_context.curve_regime,
            "vol_regime": market_context.vol_regime,
            "vix": market_context.vix,
            "yield_curve_10y2y": market_context.yield_curve_10y2y,
            "financial_stress": market_context.financial_stress,
            "macro_news_event_type": market_context.macro_news_event_type,
            "macro_news_polarity": market_context.macro_news_polarity,
            "macro_news_importance": market_context.macro_news_importance,
            "macro_news_summary": market_context.macro_news_summary[:200] if market_context.macro_news_summary else "",
        },
        "trader_identity": analysis_context.get("trader_identity") or {},
        "portfolio_state": analysis_context.get("portfolio_state") or {},
        "holdings": analysis_context.get("holdings") or [],
        "opportunities": analysis_context.get("opportunities") or [],
        "memory_context": analysis_context.get("memory_context") or {},
        "relevant_beliefs": analysis_context.get("relevant_beliefs") or [],
        "symbol_alias_in_use": bool(analysis_context.get("symbol_alias")),
        "relative_time_framing": bool(analysis_context.get("relative_time_framing")),
        "required_json_schema": {
            "regime_label": "risk_on|selective|defensive",
            "market_view": "one concise sentence on the current market posture",
            "cash_bias": "0..1 float, higher means more cash preference",
            "holding_reviews": [
                {
                    "symbol": "existing holding symbol",
                    "action": "add|hold|trim|exit",
                    "thesis_status": "strengthened|unchanged|weakened|broken",
                    "confidence": "0..1 float",
                    "summary": "one concise sentence",
                    "thesis": "short paragraph grounded in current evidence",
                    "risks": ["list of key risks"],
                    "invalidation": "explicit thesis invalidation",
                    "horizon_days": "integer days",
                    "target_weight": "optional target post-trade weight 0..1",
                    "priority": "integer, lower means execute earlier",
                }
            ],
            "opportunity_dossiers": [
                {
                    "symbol": "candidate symbol",
                    "action": "open_long|watch|reject",
                    "confidence": "0..1 float",
                    "summary": "one concise sentence",
                    "thesis": "short paragraph grounded in current evidence",
                    "edge_source": "trend|earnings|revision|quality|event|value|mixed",
                    "catalyst": "main catalyst in one short phrase",
                    "risk_bucket": "low|medium|high",
                    "style_fit": "excellent|good|neutral|poor",
                    "why_now": "why this setup matters now",
                    "why_not_cash": "why this is preferable to holding cash",
                    "risks": ["list of key risks"],
                    "invalidation": "explicit thesis invalidation",
                    "horizon_days": "integer days",
                    "target_weight": "optional target post-trade weight 0..1",
                }
            ],
            "trade_intents": [
                {
                    "symbol": "holding or candidate symbol",
                    "action": "open_long|add|hold|trim|exit",
                    "target_weight": "target post-trade weight 0..1",
                    "confidence": "0..1 float",
                    "thesis": "short paragraph grounded in current evidence",
                    "invalidation": "explicit thesis invalidation",
                    "horizon_days": "integer days",
                    "rationale": "one concise sentence",
                    "priority": "integer, lower means execute earlier",
                }
            ],
            "summary": "one concise trader summary sentence",
            "confidence": "0..1 float",
            "memory_update": {
                "focus_symbols": ["symbols that remain active in memory"],
                "open_theses": {"symbol": "short thesis summary"},
                "lessons": ["short lessons to carry forward"],
                "caution_flags": ["current cautions or failure patterns"],
            },
        },
        "rules": [
            "Review every existing holding before discussing new opportunities.",
            "Every existing holding must appear in holding_reviews exactly once.",
            "Every provided opportunity should appear in opportunity_dossiers exactly once.",
            "Trade intents should only include symbols worth acting on now.",
            "Use target_weight as target post-trade portfolio weight, not incremental size.",
            "Prefer explicit trims and exits over vague uncertainty.",
            "A hold action should preserve a valid incumbent thesis; a trim action means conviction weakened but not broken.",
            "Use cash_bias to express portfolio-level caution, not to avoid making symbol-level decisions.",
            "Keep all statements concise, concrete, and grounded in the provided packets.",
            "When a bear_case block is attached to a symbol, address its thesis_flaws and invalidation_evidence directly in the thesis field.",
            "If opportunity_dossiers[symbol].action is 'reject' do not issue any open_long trade_intent for that symbol.",
            "If holding_reviews[symbol].action is 'exit', you must include a matching exit trade_intent for that symbol.",
            "If relevant_beliefs suggests caution under the current regime/industry, discount confidence or prefer defensive actions.",
            "When relative_time_framing is true, interpret recent_events using event_relative_day tags like T-5/T+7 rather than absolute calendar dates.",
            "When symbol_alias_in_use is true, refer to all symbols using the provided aliases in every field of your response.",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
