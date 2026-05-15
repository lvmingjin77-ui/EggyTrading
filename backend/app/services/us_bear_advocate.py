from __future__ import annotations

import json
from datetime import date
from typing import Any, Dict, List

from ..schemas import BacktestRequest, BearCaseRecord, CandidateSignal
from .llm_client import LlmClient


class USBearAdvocateService:
    """Phase 1: 在主 trader 决策前跑一个 bear-advocate sub-agent。

    负责为每个 candidate 生成 thesis_flaws / invalidation_evidence / downside_risks，
    主 trader 将被强制回应这些 bear_case，从而削弱 confirmation bias。

    设计原则：
    - 完全只读，不修改 analysis_context；主服务决定是否把结果注入 prompt。
    - 失败时返回空列表而不抛异常，保证不影响主链路。
    - 预算：一次 LLM 调用，返回所有候选的 bear_case。
    """

    SYSTEM_PROMPT = (
        "You are a rigorous short-seller style analyst. "
        "Given a list of stock setups, produce the most credible bear case for each symbol. "
        "Only use the provided evidence. Do not invent news or catalysts. "
        "Be concrete about what evidence would invalidate the bullish thesis. "
        "Return strict JSON only."
    )

    MAX_SYMBOLS = 10

    def __init__(self, llm_client: LlmClient) -> None:
        self.llm_client = llm_client

    def build_bear_cases(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        analysis_context: Dict[str, Any],
        candidate_signals: List[CandidateSignal],
    ) -> List[BearCaseRecord]:
        if not request.enable_bear_advocate:
            return []
        if not self.llm_client.enabled:
            return []
        targets = self._collect_targets(analysis_context, candidate_signals)
        if not targets:
            return []
        try:
            response = self.llm_client.create_chat_completion(
                system_prompt=self.SYSTEM_PROMPT,
                user_prompt=self._build_user_prompt(
                    trade_date=trade_date,
                    strategy_id=request.strategy_id.value,
                    targets=targets,
                    analysis_context=analysis_context,
                ),
                model=request.agent_model,
                temperature=0.1,
                max_tokens=1600,
                response_format={"type": "json_object"},
            )
        except Exception:
            return []
        payload = self._safe_parse(response.get("content") or "")
        if not payload:
            return []
        bear_cases = payload.get("bear_cases") or []
        alias = (analysis_context or {}).get("symbol_alias") or {}
        reverse_alias = {value: key for key, value in alias.items()} if alias else {}
        expected_symbols = {entry["real_symbol"] for entry in targets}
        results: List[BearCaseRecord] = []
        seen: set[str] = set()
        for item in bear_cases:
            if not isinstance(item, dict):
                continue
            raw_symbol = str(item.get("symbol") or "").strip()
            if not raw_symbol:
                continue
            real_symbol = reverse_alias.get(raw_symbol, raw_symbol)
            if real_symbol not in expected_symbols or real_symbol in seen:
                continue
            seen.add(real_symbol)
            try:
                bear_probability = float(item.get("bear_probability", 0.0))
            except (TypeError, ValueError):
                bear_probability = 0.0
            results.append(
                BearCaseRecord(
                    symbol=real_symbol,
                    bear_probability=max(0.0, min(1.0, round(bear_probability, 4))),
                    thesis_flaws=self._string_list(item.get("thesis_flaws")),
                    invalidation_evidence=self._string_list(item.get("invalidation_evidence")),
                    downside_risks=self._string_list(item.get("downside_risks")),
                    summary=str(item.get("summary") or "").strip()[:280],
                )
            )
        return results

    def _collect_targets(
        self,
        analysis_context: Dict[str, Any],
        candidate_signals: List[CandidateSignal],
    ) -> List[Dict[str, Any]]:
        alias = (analysis_context or {}).get("symbol_alias") or {}
        packets = []
        for bucket in ("holdings", "opportunities"):
            for packet in (analysis_context or {}).get(bucket) or []:
                packets.append(packet)
        packet_index = {packet.get("_real_symbol") or packet.get("symbol"): packet for packet in packets}

        targets: List[Dict[str, Any]] = []
        for signal in candidate_signals[: self.MAX_SYMBOLS]:
            packet = packet_index.get(signal.symbol, {})
            targets.append(
                {
                    "real_symbol": signal.symbol,
                    "display_symbol": alias.get(signal.symbol, signal.symbol),
                    "industry": signal.industry,
                    "total_score": round(signal.total_score, 4),
                    "event_tags": list(signal.event_tags)[:4],
                    "recent_event_types": list(signal.recent_event_types)[:3],
                    "candidate_metadata": {
                        "latest_close": round(signal.latest_close, 4),
                        "latest_turnover": round(signal.latest_turnover, 2),
                    },
                    "context_flags": packet.get("context_flags") or {},
                    "price_pattern": packet.get("price_pattern") or {},
                    "recent_events": packet.get("recent_events") or [],
                }
            )
        return targets

    def _build_user_prompt(
        self,
        *,
        trade_date: date,
        strategy_id: str,
        targets: List[Dict[str, Any]],
        analysis_context: Dict[str, Any],
    ) -> str:
        payload = {
            "phase": "bear_advocate",
            "trade_date": trade_date.isoformat(),
            "strategy_id": strategy_id,
            "relative_time_framing": bool((analysis_context or {}).get("relative_time_framing")),
            "symbol_alias_in_use": bool((analysis_context or {}).get("symbol_alias")),
            "targets": [
                {
                    "symbol": item["display_symbol"],
                    "industry": item["industry"],
                    "total_score": item["total_score"],
                    "context_flags": item["context_flags"],
                    "price_pattern": item["price_pattern"],
                    "event_tags": item["event_tags"],
                    "recent_event_types": item["recent_event_types"],
                    "recent_events": item["recent_events"],
                }
                for item in targets
            ],
            "required_json_schema": {
                "bear_cases": [
                    {
                        "symbol": "matching symbol from targets (keep alias if provided)",
                        "bear_probability": "0..1 float estimating probability the bullish thesis fails",
                        "thesis_flaws": ["concrete flaws in the likely bullish thesis"],
                        "invalidation_evidence": [
                            "observable evidence that would confirm the thesis has failed",
                        ],
                        "downside_risks": ["plausible downside scenarios grounded in evidence"],
                        "summary": "one concise paragraph",
                    }
                ]
            },
            "rules": [
                "Generate exactly one entry per provided symbol.",
                "Do not fabricate news or numbers that are not present in the input.",
                "If evidence is thin, still produce a disciplined scenario-style bear case rather than refusing.",
                "Keep bear_probability well-calibrated: 0.5 means genuinely uncertain, above 0.7 only with strong evidence.",
            ],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _safe_parse(content: str) -> Dict[str, Any]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return {}
            try:
                return json.loads(content[start : end + 1])
            except json.JSONDecodeError:
                return {}

    @staticmethod
    def _string_list(raw: Any) -> List[str]:
        if not isinstance(raw, list):
            return []
        cleaned: List[str] = []
        for item in raw:
            text = str(item or "").strip()
            if text:
                cleaned.append(text[:220])
        return cleaned[:5]
