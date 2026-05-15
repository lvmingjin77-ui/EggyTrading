"""PlanService：调用 LLM 生成一份严格结构化的 PlanDecision。

关键设计：
- 一次 LLM 调用产出所有 symbol 的 bull/bear/final_stance，避免每只股票多次 chat 的时延/成本。
- 所有字段有严格校验；解析失败一律回退到"全 pass 保守方案"，交易链路不会崩。
- self-consistency（可选）：多次采样后按 symbol 多数投票选 final_stance、中位数决定 target_weight。
"""

from __future__ import annotations

import json
import statistics
from datetime import date
from typing import Any, Callable, Dict, List, Optional

from ..llm_client import LlmClient
from .contracts import (
    DailyObservation,
    DualThesis,
    MemoryCommit,
    PlanDecision,
    RetrievedMemory,
    ThesisBranch,
)
from .persona import AgentPersona
from .prompts import build_system_prompt, build_user_prompt


class PlanService:
    ALLOWED_REGIMES = {"risk_on", "selective", "defensive"}
    ALLOWED_FINAL_STANCES = {"open", "add", "hold", "reduce", "exit", "watch", "pass", "short", "cover"}

    # 降级规则：仅当 bear 明显强于 bull 时才把 open/add 降成 watch/hold。
    #   - 老阈值 (>=0.55 AND bear>=bull) 在单股 + 熊市场景下误杀严重，
    #     bull=0.50 / bear=0.55 这种几乎平手的情况也会被压回 watch。
    #   - 新阈值要求 bear 置信度真的高（>=0.62）且领先 bull 至少 0.12 才降级。
    DOWNGRADE_BEAR_MIN_CONFIDENCE = 0.62
    DOWNGRADE_BEAR_MARGIN = 0.12

    def __init__(
        self,
        llm_client: LlmClient,
        *,
        system_prompt_builder: Callable[[Optional[AgentPersona]], str] = build_system_prompt,
        user_prompt_builder: Callable[..., str] = build_user_prompt,
        allow_short: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.system_prompt_builder = system_prompt_builder
        self.user_prompt_builder = user_prompt_builder
        self.allow_short = allow_short

    def plan(
        self,
        *,
        trade_date: date,
        observation: DailyObservation,
        retrieved: RetrievedMemory,
        policy: Dict[str, Any],
        model: Optional[str] = None,
        samples: int = 1,
        temperature: float = 0.2,
        seed: Optional[int] = None,
        persona: Optional[AgentPersona] = None,
    ) -> PlanDecision:
        if not self.llm_client.enabled:
            return self._fallback(trade_date, observation, reason="llm_not_configured")

        system_prompt = self.system_prompt_builder(persona)
        user_prompt = self.user_prompt_builder(
            observation=observation,
            retrieved=retrieved,
            policy=policy,
            persona=persona,
        )

        samples = max(1, samples)
        collected: List[PlanDecision] = []
        # 按 trade_date 日偏移 seed，保证"同一次回测"内每天 seed 不同、"跨回测同 config"每天 seed 一致。
        day_offset = trade_date.toordinal() if seed is not None else 0
        # 设置了 seed 时认为用户想要"可复现"——强制把 temperature 压到 0，避免沿用 0.25 这类默认值破坏确定性。
        effective_temperature = 0.0 if (seed is not None and samples == 1) else temperature
        for index in range(samples):
            # 关键修复：单次采样时直接用传入 temperature，不再 *0.5 人为引入不确定性；
            # 多次采样时第一路走低温（偏确定），后续保持 temperature 提供采样多样性。
            if samples == 1:
                sample_temp = max(0.0, effective_temperature)
            else:
                sample_temp = (
                    max(0.0, effective_temperature)
                    if index > 0
                    else max(0.0, effective_temperature * 0.5)
                )
            sample_seed = None if seed is None else seed + day_offset + index
            try:
                response = self.llm_client.create_chat_completion(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=model,
                    temperature=sample_temp,
                    max_tokens=4800,
                    response_format={"type": "json_object"},
                    seed=sample_seed,
                )
                decision = self._parse(
                    trade_date=trade_date,
                    observation=observation,
                    content=response["content"],
                )
                collected.append(decision)
            except Exception as exc:
                if not collected and index == samples - 1:
                    return self._fallback(trade_date, observation, reason=f"parse_error: {exc}")
                continue

        if not collected:
            return self._fallback(trade_date, observation, reason="no_samples")
        if len(collected) == 1:
            return collected[0]
        return self._aggregate(collected)

    # ------------------------------------------------------------------
    def _fallback(
        self,
        trade_date: date,
        observation: DailyObservation,
        *,
        reason: str,
    ) -> PlanDecision:
        per_symbol: List[DualThesis] = []
        for item in observation.holdings:
            per_symbol.append(
                DualThesis(
                    symbol=item.symbol,
                    bull=ThesisBranch(stance="bull", confidence=0.0, key_evidence=[], contradicts=[]),
                    bear=ThesisBranch(stance="bear", confidence=0.0, key_evidence=[], contradicts=[]),
                    final_stance="hold",
                    final_confidence=0.3,
                    target_weight=round(item.weight, 4),
                    horizon_days=10,
                    invalidation_triggers=item.prior_invalidation or [],
                    rationale="fallback hold",
                )
            )
        for item in observation.opportunities:
            per_symbol.append(
                DualThesis(
                    symbol=item.symbol,
                    bull=ThesisBranch(stance="bull", confidence=0.0, key_evidence=[], contradicts=[]),
                    bear=ThesisBranch(stance="bear", confidence=0.0, key_evidence=[], contradicts=[]),
                    final_stance="pass",
                    final_confidence=0.3,
                    target_weight=0.0,
                    horizon_days=0,
                    invalidation_triggers=[],
                    rationale="fallback pass",
                )
            )
        return PlanDecision(
            trade_date=trade_date,
            regime_label=observation.regime_hint,
            market_view="LLM 回退，维持现状。",
            cash_bias=0.5,
            per_symbol=per_symbol,
            summary=f"回退策略（{reason}），不做主动调仓。",
            confidence=0.1,
            memory_commit=MemoryCommit(),
            used_fallback=True,
            fallback_reason=reason,
        )

    def _parse(
        self,
        *,
        trade_date: date,
        observation: DailyObservation,
        content: str,
    ) -> PlanDecision:
        holding_symbols = {item.symbol for item in observation.holdings}
        opportunity_symbols = {item.symbol for item in observation.opportunities}
        return self.parse_payload(
            trade_date=trade_date,
            content=content,
            holding_symbols=holding_symbols,
            opportunity_symbols=opportunity_symbols,
        )

    def parse_payload(
        self,
        *,
        trade_date: date,
        content: str,
        holding_symbols: set[str],
        opportunity_symbols: set[str],
    ) -> PlanDecision:
        """从 LLM 原始 JSON 内容解析 PlanDecision。TopAgent 与 bottom agent 共用同一 schema。"""
        payload = json.loads(_strip_json_fence(content))
        regime = str(payload.get("regime_label") or "").strip().lower()
        if regime not in self.ALLOWED_REGIMES:
            raise ValueError(f"regime_label 非法: {regime}")
        cash_bias = _parse_prob(payload.get("cash_bias"), "cash_bias")
        market_view = str(payload.get("market_view") or "").strip()
        summary = str(payload.get("summary") or "").strip()
        confidence = _parse_prob(payload.get("confidence"), "confidence")

        known_symbols = holding_symbols | opportunity_symbols

        per_symbol_raw = payload.get("per_symbol") or []
        if not isinstance(per_symbol_raw, list):
            raise ValueError("per_symbol 必须是数组")

        per_symbol: List[DualThesis] = []
        seen_symbols: set[str] = set()
        for row in per_symbol_raw:
            if not isinstance(row, dict):
                raise ValueError("per_symbol 中存在非法条目")
            symbol = str(row.get("symbol") or "").strip()
            if symbol not in known_symbols:
                continue
            if symbol in seen_symbols:
                continue
            seen_symbols.add(symbol)
            dual = self._parse_dual(row, symbol=symbol, holding_symbols=holding_symbols, opportunity_symbols=opportunity_symbols)
            per_symbol.append(dual)

        for symbol in known_symbols - seen_symbols:
            per_symbol.append(
                DualThesis(
                    symbol=symbol,
                    bull=ThesisBranch(stance="bull", confidence=0.0, key_evidence=[], contradicts=[]),
                    bear=ThesisBranch(stance="bear", confidence=0.0, key_evidence=[], contradicts=[]),
                    final_stance="hold" if symbol in holding_symbols else "pass",
                    final_confidence=0.3,
                    target_weight=0.0,
                    horizon_days=0,
                    invalidation_triggers=[],
                    rationale="missing_from_llm_output",
                )
            )

        memory_commit = self._parse_memory_commit(payload.get("memory_commit") or {})
        return PlanDecision(
            trade_date=trade_date,
            regime_label=regime,
            market_view=market_view,
            cash_bias=cash_bias,
            per_symbol=per_symbol,
            summary=summary,
            confidence=confidence,
            memory_commit=memory_commit,
            used_fallback=False,
        )

    def _parse_dual(
        self,
        row: Dict[str, Any],
        *,
        symbol: str,
        holding_symbols: set[str],
        opportunity_symbols: set[str],
    ) -> DualThesis:
        bull = self._parse_branch(row.get("bull"), symbol=symbol, side="bull")
        bear = self._parse_branch(row.get("bear"), symbol=symbol, side="bear")
        final_stance = str(row.get("final_stance") or "").strip().lower()
        if final_stance not in self.ALLOWED_FINAL_STANCES:
            raise ValueError(f"{symbol}.final_stance 非法: {final_stance}")
        # 语义错配归一化：不再抛异常导致整天 fallback、污染轨迹。
        #   - 持仓给 open/pass    ⇒ 视作 hold（保持现状）
        #   - 机会给 hold/add     ⇒ 视作 watch（继续观察但不开仓）
        #   - 机会给 reduce/exit/cover ⇒ 视作 pass（明确放弃）
        #   - short 可用于机会或已有空头；cover 只用于已有空头/持仓。
        if symbol in holding_symbols and final_stance in {"open", "pass"}:
            final_stance = "hold"
        if symbol in opportunity_symbols and final_stance in {"hold", "add"}:
            final_stance = "watch"
        if symbol in opportunity_symbols and final_stance in {"reduce", "exit", "cover"}:
            final_stance = "pass"
        if not self.allow_short and final_stance in {"short", "cover"}:
            final_stance = "pass" if symbol in opportunity_symbols else "exit"
        # 对称检验：仅当 bear "明显"强于 bull 时，才把 open/add 降级。
        if final_stance in {"open", "add"}:
            if (
                bear.confidence >= self.DOWNGRADE_BEAR_MIN_CONFIDENCE
                and (bear.confidence - bull.confidence) >= self.DOWNGRADE_BEAR_MARGIN
            ):
                final_stance = "watch" if symbol in opportunity_symbols else "hold"
        final_conf = _parse_prob(row.get("final_confidence"), f"{symbol}.final_confidence")
        target_weight = _parse_target_weight(row.get("target_weight"), f"{symbol}.target_weight")
        if final_stance == "short":
            if target_weight >= 0:
                target_weight = -max(0.05, final_conf * 0.5)
        elif final_stance == "cover":
            target_weight = 0.0
        elif target_weight < 0:
            if not self.allow_short:
                target_weight = 0.0
            else:
                raise ValueError(f"{symbol}.target_weight 只有 short 允许为负")
        if not self.allow_short and target_weight < 0:
            target_weight = 0.0
        if self.allow_short and target_weight < 0 and final_stance != "short":
            raise ValueError(f"{symbol}.target_weight 只有 short 允许为负")
        if final_stance in {"exit", "watch", "pass"}:
            target_weight = 0.0
        horizon_days = _parse_nonneg_int(row.get("horizon_days"), f"{symbol}.horizon_days")
        if final_stance in {"exit", "watch", "pass", "cover"}:
            horizon_days = 0
        elif horizon_days < 3:
            horizon_days = 3
        elif horizon_days > 60:
            horizon_days = 60
        invalidation = [str(item).strip() for item in (row.get("invalidation_triggers") or []) if str(item).strip()]
        rationale = str(row.get("rationale") or "").strip()
        return DualThesis(
            symbol=symbol,
            bull=bull,
            bear=bear,
            final_stance=final_stance,
            final_confidence=final_conf,
            target_weight=target_weight,
            horizon_days=horizon_days,
            invalidation_triggers=invalidation[:4],
            rationale=rationale,
        )

    def _parse_branch(self, value: Any, *, symbol: str, side: str) -> ThesisBranch:
        if not isinstance(value, dict):
            return ThesisBranch(stance=side, confidence=0.0)
        evidence = [str(item).strip() for item in (value.get("key_evidence") or []) if str(item).strip()]
        contradicts = [str(item).strip() for item in (value.get("contradicts") or []) if str(item).strip()]
        return ThesisBranch(
            stance=side,
            confidence=_parse_prob(value.get("confidence"), f"{symbol}.{side}.confidence"),
            key_evidence=evidence[:3],
            contradicts=contradicts[:3],
        )

    def _parse_memory_commit(self, payload: Any) -> MemoryCommit:
        if not isinstance(payload, dict):
            return MemoryCommit()
        return MemoryCommit(
            focus_symbols=[str(item) for item in (payload.get("focus_symbols") or [])][:8],
            principles_to_apply=[str(item) for item in (payload.get("principles_to_apply") or [])][:6],
            lessons_to_write=[str(item) for item in (payload.get("lessons_to_write") or [])][:6],
        )

    # ------------------------------------------------------------------
    def _aggregate(self, samples: List[PlanDecision]) -> PlanDecision:
        regime_counts: Dict[str, int] = {}
        for sample in samples:
            regime_counts[sample.regime_label] = regime_counts.get(sample.regime_label, 0) + 1
        majority_regime = max(regime_counts.items(), key=lambda item: (item[1], item[0]))[0]
        winner = next(sample for sample in samples if sample.regime_label == majority_regime)

        symbol_votes: Dict[str, Dict[str, int]] = {}
        symbol_weights: Dict[str, List[float]] = {}
        for sample in samples:
            for dual in sample.per_symbol:
                bucket = symbol_votes.setdefault(dual.symbol, {})
                bucket[dual.final_stance] = bucket.get(dual.final_stance, 0) + 1
                symbol_weights.setdefault(dual.symbol, []).append(dual.target_weight)

        winner_map = {dual.symbol: dual for dual in winner.per_symbol}
        aggregated: List[DualThesis] = []
        for symbol, votes in symbol_votes.items():
            stance, count = max(votes.items(), key=lambda item: (item[1], item[0]))
            if count <= len(samples) / 2 and symbol in winner_map:
                stance = winner_map[symbol].final_stance
            base = winner_map.get(symbol)
            weights = symbol_weights.get(symbol) or [0.0]
            median_weight = round(statistics.median(weights), 4)
            if base is None:
                continue
            aggregated.append(
                base.model_copy(
                    update={
                        "final_stance": stance,
                        "target_weight": 0.0 if stance in {"exit", "watch", "pass", "cover"} else median_weight,
                    }
                )
            )
        avg_cash_bias = round(sum(sample.cash_bias for sample in samples) / len(samples), 4)
        avg_confidence = round(sum(sample.confidence for sample in samples) / len(samples), 4)
        return winner.model_copy(
            update={
                "cash_bias": avg_cash_bias,
                "confidence": avg_confidence,
                "per_symbol": aggregated,
            }
        )


def _strip_json_fence(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _parse_prob(value: Any, key: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 需要数字") from exc
    if number < 0 or number > 1:
        raise ValueError(f"{key} 必须在 [0, 1]")
    return round(number, 4)


def _parse_target_weight(value: Any, key: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 需要数字") from exc
    if number < -1 or number > 1:
        raise ValueError(f"{key} 必须在 [-1, 1]")
    return round(number, 4)


def _parse_nonneg_int(value: Any, key: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 需要整数") from exc
    if number < 0:
        raise ValueError(f"{key} 不能为负")
    return number
