from __future__ import annotations

import json
from datetime import date
from typing import Dict, List

from ..schemas import AgentDecisionRecord, BacktestRequest, CandidateSignal, ExperimentSummary, MarketContextSnapshot
from .agent_prompts import build_agent_system_prompt, build_agent_user_prompt
from .llm_client import LlmClient


class DecisionAgentService:
    def __init__(self, llm_client: LlmClient) -> None:
        self.llm_client = llm_client

    def decide(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        market_context: MarketContextSnapshot,
        candidate_signals: List[CandidateSignal],
        recent_experiments: List[ExperimentSummary],
        analysis_context: Dict[str, object] | None = None,
    ) -> AgentDecisionRecord:
        if not candidate_signals:
            return AgentDecisionRecord(
                rebalance_date=trade_date,
                candidate_signals=[],
                selected_symbols=[],
                target_weights={},
                rejected_symbols=[],
                summary="当前调仓日没有可用候选股票。",
                confidence=0.0,
                used_fallback=True,
                fallback_reason="no_candidates",
            )

        fallback = self._build_fallback_decision(
            trade_date=trade_date,
            request=request,
            candidate_signals=candidate_signals,
            reason="fallback_default",
        )
        if not request.enable_agent_overlay:
            fallback.summary = "已关闭单agent候选决策，本轮沿用规则排序结果。"
            fallback.fallback_reason = "agent_disabled"
            return fallback
        if not self.llm_client.enabled:
            fallback.summary = "未配置 LLM 凭据，本轮沿用规则排序结果。"
            fallback.fallback_reason = "llm_not_configured"
            return fallback

        try:
            response = self.llm_client.create_chat_completion(
                system_prompt=self._build_system_prompt(),
                user_prompt=self._build_user_prompt(
                    trade_date=trade_date.isoformat(),
                    strategy_id=request.strategy_id.value,
                    max_positions=request.max_positions,
                    max_position_weight=request.max_position_weight,
                    market_context=market_context,
                    candidate_signals=candidate_signals[: request.agent_max_candidates],
                    recent_experiments=[
                        {
                            "experiment_id": item.experiment_id,
                            "strategy_id": item.strategy_id.value,
                            "total_return": item.total_return,
                            "max_drawdown": item.max_drawdown,
                            "sharpe_ratio": item.sharpe_ratio,
                        }
                        for item in recent_experiments
                    ],
                    analysis_context=analysis_context,
                ),
                model=request.agent_model,
            )
            content = response["content"]
            decision = self._parse_response(
                trade_date=trade_date,
                request=request,
                candidate_signals=candidate_signals[: request.agent_max_candidates],
                content=content,
            )
            return decision
        except Exception as exc:
            fallback.summary = f"单agent调用失败，已回退到规则排序结果：{str(exc)}"
            fallback.fallback_reason = "llm_error"
            return fallback

    def _build_system_prompt(self) -> str:
        return build_agent_system_prompt()

    def _build_user_prompt(
        self,
        *,
        trade_date: str,
        strategy_id: str,
        max_positions: int,
        max_position_weight: float,
        market_context: MarketContextSnapshot,
        candidate_signals: List[CandidateSignal],
        recent_experiments: List[Dict[str, float | str]],
        analysis_context: Dict[str, object] | None = None,
    ) -> str:
        return build_agent_user_prompt(
            trade_date=trade_date,
            strategy_id=strategy_id,
            max_positions=max_positions,
            max_position_weight=max_position_weight,
            market_context=market_context,
            candidate_signals=candidate_signals,
            recent_experiments=recent_experiments,
            analysis_context=analysis_context,
        )

    def _parse_response(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        candidate_signals: List[CandidateSignal],
        content: str,
    ) -> AgentDecisionRecord:
        candidate_map = {item.symbol: item for item in candidate_signals}
        payload = json.loads(self._extract_json_text(content))
        selected_symbols = payload.get("selected_symbols") or []
        target_weights = payload.get("target_weights") or {}
        rejected_symbols = payload.get("rejected_symbols") or []
        summary = str(payload.get("summary") or "单agent已生成候选组合建议。")
        confidence = float(payload.get("confidence") or 0.5)

        if not isinstance(selected_symbols, list) or not selected_symbols:
            raise ValueError("selected_symbols 非法或为空。")
        if len(selected_symbols) > request.max_positions:
            raise ValueError("selected_symbols 超过最大持仓数。")
        if any(symbol not in candidate_map for symbol in selected_symbols):
            raise ValueError("selected_symbols 包含候选池之外的股票。")

        normalized_weights: Dict[str, float] = {}
        for symbol in selected_symbols:
            raw_weight = float(target_weights.get(symbol, 0))
            if raw_weight <= 0:
                raise ValueError("target_weights 存在非正权重。")
            if raw_weight > request.max_position_weight:
                raise ValueError("target_weights 超过单票仓位上限。")
            normalized_weights[symbol] = raw_weight
        total_weight = sum(normalized_weights.values())
        if total_weight <= 0:
            raise ValueError("target_weights 总和非法。")
        normalized_weights = {
            symbol: round(weight / total_weight, 4)
            for symbol, weight in normalized_weights.items()
        }
        normalized_weights = {
            symbol: min(weight, request.max_position_weight)
            for symbol, weight in normalized_weights.items()
        }
        return AgentDecisionRecord(
            rebalance_date=trade_date,
            candidate_signals=candidate_signals,
            selected_symbols=selected_symbols,
            target_weights=normalized_weights,
            rejected_symbols=[symbol for symbol in rejected_symbols if symbol in candidate_map],
            summary=summary,
            confidence=max(0.0, min(round(confidence, 2), 1.0)),
            used_fallback=False,
            market_view="",
            research_cards=[],
            fallback_reason=None,
        )

    def _extract_json_text(self, content: str) -> str:
        stripped = content.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        return stripped

    def _build_fallback_decision(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        candidate_signals: List[CandidateSignal],
        reason: str,
    ) -> AgentDecisionRecord:
        selected = candidate_signals[: request.max_positions]
        if not selected:
            return AgentDecisionRecord(
                rebalance_date=trade_date,
                candidate_signals=[],
                selected_symbols=[],
                target_weights={},
                rejected_symbols=[],
                summary="回退逻辑未获得可交易标的。",
                confidence=0.0,
                used_fallback=True,
                fallback_reason=reason,
            )
        weight = round(1 / len(selected), 4)
        selected_symbols = [item.symbol for item in selected]
        return AgentDecisionRecord(
            rebalance_date=trade_date,
            candidate_signals=candidate_signals,
            selected_symbols=selected_symbols,
            target_weights={item.symbol: weight for item in selected},
            rejected_symbols=[item.symbol for item in candidate_signals if item.symbol not in selected_symbols],
            summary="使用规则排序结果作为候选组合建议。",
            confidence=0.35,
            used_fallback=True,
            market_view="",
            research_cards=[],
            fallback_reason=reason,
        )
