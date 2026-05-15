from __future__ import annotations

import json
from typing import Any, Dict, List

from ..schemas import CandidateSignal, MarketContextSnapshot


def build_agent_system_prompt() -> str:
    return (
        "你是A股量化研究平台中的单agent候选决策器。"
        "你的职责是在给定候选股票池内，结合因子分数、行业信息、市场板块、事件标签和历史实验摘要，"
        "输出一个严格受约束的候选组合建议。"
        "你不能输出候选池之外的股票，不能超过最大持仓数，不能给出负权重。"
        "你必须只返回JSON对象，不要输出任何额外解释。"
    )


def build_agent_user_prompt(
    *,
    trade_date: str,
    strategy_id: str,
    max_positions: int,
    max_position_weight: float,
    market_context: MarketContextSnapshot,
    candidate_signals: List[CandidateSignal],
    recent_experiments: List[Dict[str, Any]],
    analysis_context: Dict[str, Any] | None = None,
) -> str:
    candidate_payload = [
        {
            "symbol": item.symbol,
            "name": item.name,
            "industry": item.industry,
            "market": item.market,
            "latest_close": item.latest_close,
            "latest_turnover": item.latest_turnover,
            "total_score": item.total_score,
            "factor_scores": item.factor_scores,
            "event_tags": item.event_tags,
        }
        for item in candidate_signals
    ]
    recent_payload = recent_experiments[:5]
    instructions = {
        "trade_date": trade_date,
        "strategy_id": strategy_id,
        "max_positions": max_positions,
        "max_position_weight": max_position_weight,
        "market_context": market_context.model_dump(mode="json"),
        "candidates": candidate_payload,
        "analysis_context": analysis_context or {},
        "recent_experiments": recent_payload,
        "required_json_schema": {
            "selected_symbols": ["候选池内股票代码"],
            "target_weights": {"股票代码": "0到1之间的小数"},
            "rejected_symbols": ["未入选股票代码"],
            "summary": "一句中文总结",
            "confidence": "0到1之间的小数",
        },
        "rules": [
            "selected_symbols 只能来自 candidates.symbol",
            "selected_symbols 长度必须大于0且不超过 max_positions",
            "target_weights 的 key 必须与 selected_symbols 一致",
            "每个权重必须大于0，且不得超过 max_position_weight",
            "target_weights 总和应尽量接近1，但若受 max_position_weight 限制可小于1",
            "若候选股票质量接近，应优先考虑分散行业暴露",
        ],
    }
    return json.dumps(instructions, ensure_ascii=False, indent=2)
