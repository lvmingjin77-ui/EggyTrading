from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List

from ..schemas import (
    AgentDecisionRecord,
    BacktestRequest,
    BearCaseRecord,
    CandidateSignal,
    ExperimentSummary,
    HoldingReview,
    MarketContextSnapshot,
    OpportunityDossier,
    TradeIntent,
    TraderMemorySnapshot,
)
from .decision_agent import DecisionAgentService
from .us_agent_prompts import build_us_trader_system_prompt, build_us_trader_user_prompt
from .us_portfolio_constructor import USDeterministicPortfolioConstructor


@dataclass
class TraderDecisionPass:
    regime_label: str
    market_view: str
    cash_bias: float
    summary: str
    confidence: float
    holding_reviews: List[HoldingReview]
    opportunity_dossiers: List[OpportunityDossier]
    trade_intents: List[TradeIntent]
    trader_memory: TraderMemorySnapshot
    consistency_adjustments: List[str] = field(default_factory=list)
    sampling_votes: Dict[str, int] = field(default_factory=dict)


class USDecisionAgentService(DecisionAgentService):
    MAX_LLM_CANDIDATES = 10
    HOLDING_ACTIONS = {"add", "hold", "trim", "exit"}
    HOLDING_STATUSES = {"strengthened", "unchanged", "weakened", "broken"}
    OPPORTUNITY_ACTIONS = {"open_long", "watch", "reject"}
    TRADE_ACTIONS = {"open_long", "add", "hold", "trim", "exit"}

    def __init__(self, llm_client, portfolio_constructor: USDeterministicPortfolioConstructor | None = None) -> None:
        super().__init__(llm_client)
        self.portfolio_constructor = portfolio_constructor or USDeterministicPortfolioConstructor()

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
        del recent_experiments
        analysis_context = analysis_context or {}
        candidate_subset = candidate_signals[: min(request.agent_max_candidates, self.MAX_LLM_CANDIDATES)]
        if not candidate_subset:
            return AgentDecisionRecord(
                rebalance_date=trade_date,
                candidate_signals=[],
                selected_symbols=[],
                target_weights={},
                rejected_symbols=[],
                summary="当前调仓日没有可交易候选，组合保持现金。",
                confidence=0.0,
                used_fallback=False,
                target_weight_source="trader_intents",
            )
        if not request.enable_agent_overlay:
            return self._build_rule_baseline_decision(
                trade_date=trade_date,
                request=request,
                candidate_signals=candidate_subset,
            )
        if not self.llm_client.enabled:
            raise RuntimeError("单交易员模式需要可用的 LLM 配置。")

        trader_pass = self._run_trader_pass(
            trade_date=trade_date,
            request=request,
            market_context=market_context,
            candidate_signals=candidate_subset,
            analysis_context=analysis_context,
        )
        construction = self.portfolio_constructor.construct(
            request=request,
            candidate_signals=candidate_subset,
            trade_intents=trader_pass.trade_intents,
            portfolio_state=analysis_context.get("portfolio_state") if isinstance(analysis_context, dict) else None,
        )
        bear_cases_context = analysis_context.get("bear_case_pack") if isinstance(analysis_context, dict) else None
        bear_cases_payload: List[BearCaseRecord] = []
        if isinstance(bear_cases_context, list):
            for item in bear_cases_context:
                if isinstance(item, BearCaseRecord):
                    bear_cases_payload.append(item)

        summary = trader_pass.summary or self._build_summary(
            regime_label=trader_pass.regime_label,
            selected_symbols=construction.selected_symbols,
            cash_weight=construction.portfolio_cash_weight,
        )
        return AgentDecisionRecord(
            rebalance_date=trade_date,
            candidate_signals=candidate_subset,
            selected_symbols=construction.selected_symbols,
            target_weights=construction.target_weights,
            actionable_symbols=construction.actionable_symbols,
            rejected_symbols=construction.rejected_symbols,
            summary=summary,
            confidence=trader_pass.confidence,
            used_fallback=False,
            market_view=trader_pass.market_view,
            regime_label=trader_pass.regime_label,
            portfolio_cash_weight=construction.portfolio_cash_weight,
            cash_bias=trader_pass.cash_bias,
            holding_horizon_days=construction.holding_horizon_days,
            replacement_order=construction.replacement_order,
            exit_order=construction.exit_order,
            holding_reviews=trader_pass.holding_reviews,
            opportunity_dossiers=trader_pass.opportunity_dossiers,
            trade_intents=trader_pass.trade_intents,
            trader_memory=trader_pass.trader_memory,
            constructor_notes=construction.constructor_notes,
            target_weight_source="trader_intents",
            bear_cases=bear_cases_payload,
            consistency_adjustments=list(trader_pass.consistency_adjustments),
            sampling_votes=dict(trader_pass.sampling_votes),
            fallback_reason=None,
        )

    def _run_trader_pass(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        market_context: MarketContextSnapshot,
        candidate_signals: List[CandidateSignal],
        analysis_context: Dict[str, object],
    ) -> TraderDecisionPass:
        system_prompt = build_us_trader_system_prompt()
        user_prompt = build_us_trader_user_prompt(
            trade_date=trade_date.isoformat(),
            strategy_id=request.strategy_id.value,
            market_context=market_context,
            analysis_context=analysis_context,
        )
        use_self_consistency = (
            request.enable_self_consistency and request.self_consistency_samples > 1
        )
        if not use_self_consistency:
            response = self.llm_client.create_chat_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=request.agent_model,
                temperature=0.05,
                max_tokens=2600,
                response_format={"type": "json_object"},
            )
            trader_pass = self._parse_trader_response(
                candidate_signals=candidate_signals,
                analysis_context=analysis_context,
                content=response["content"],
            )
            trader_pass = self._apply_consistency_reconciliation(trader_pass, request=request)
            return trader_pass

        samples: List[TraderDecisionPass] = []
        temperature = max(0.05, min(1.0, request.self_consistency_temperature))
        for index in range(request.self_consistency_samples):
            try:
                response = self.llm_client.create_chat_completion(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=request.agent_model,
                    temperature=temperature if index > 0 else max(0.05, temperature * 0.5),
                    max_tokens=2600,
                    response_format={"type": "json_object"},
                )
                trader_pass = self._parse_trader_response(
                    candidate_signals=candidate_signals,
                    analysis_context=analysis_context,
                    content=response["content"],
                )
                samples.append(trader_pass)
            except Exception:
                continue
        if not samples:
            raise RuntimeError("self-consistency 采样全部失败。")
        aggregated = self._aggregate_self_consistency_samples(samples)
        aggregated = self._apply_consistency_reconciliation(aggregated, request=request)
        return aggregated

    def _aggregate_self_consistency_samples(
        self,
        samples: List[TraderDecisionPass],
    ) -> TraderDecisionPass:
        """按多数投票 regime_label、均值 cash_bias、中位数 target_weight 聚合多次采样。"""
        if len(samples) == 1:
            winner = samples[0]
            return winner
        regime_counts: Dict[str, int] = {}
        for sample in samples:
            regime_counts[sample.regime_label] = regime_counts.get(sample.regime_label, 0) + 1
        majority_regime = max(regime_counts.items(), key=lambda item: (item[1], item[0]))[0]
        cash_bias_values = [sample.cash_bias for sample in samples]
        confidences = [sample.confidence for sample in samples]
        winner = next(sample for sample in samples if sample.regime_label == majority_regime)

        symbol_votes: Dict[str, Dict[str, int]] = {}
        target_values: Dict[str, List[float]] = {}
        for sample in samples:
            for intent in sample.trade_intents:
                action_bucket = symbol_votes.setdefault(intent.symbol, {})
                action_bucket[intent.action] = action_bucket.get(intent.action, 0) + 1
                target_values.setdefault(intent.symbol, []).append(intent.target_weight)

        winner_intent_map = {intent.symbol: intent for intent in winner.trade_intents}
        rebalanced_intents: List[TradeIntent] = []
        sampling_votes: Dict[str, int] = dict(regime_counts)
        for symbol, votes in symbol_votes.items():
            best_action, best_count = max(votes.items(), key=lambda item: (item[1], item[0]))
            if best_count < len(samples) / 2:
                continue
            median_target = round(statistics.median(target_values.get(symbol, [0.0])), 4)
            source_intent = winner_intent_map.get(symbol)
            if source_intent is not None:
                rebalanced_intents.append(
                    source_intent.model_copy(
                        update={
                            "action": best_action,
                            "target_weight": median_target,
                        }
                    )
                )
            else:
                rebalanced_intents.append(
                    TradeIntent(
                        symbol=symbol,
                        action=best_action,
                        target_weight=median_target,
                        confidence=round(sum(confidences) / len(confidences), 4),
                        thesis="self-consistency 聚合新增意图。",
                        invalidation="",
                        horizon_days=10,
                        rationale="majority vote across sampled plans",
                        priority=5,
                    )
                )
            sampling_votes[f"intent::{symbol}::{best_action}"] = best_count

        aggregated_cash_bias = round(sum(cash_bias_values) / len(cash_bias_values), 4)
        aggregated_confidence = round(sum(confidences) / len(confidences), 4)
        return TraderDecisionPass(
            regime_label=majority_regime,
            market_view=winner.market_view,
            cash_bias=aggregated_cash_bias,
            summary=winner.summary,
            confidence=aggregated_confidence,
            holding_reviews=winner.holding_reviews,
            opportunity_dossiers=winner.opportunity_dossiers,
            trade_intents=rebalanced_intents,
            trader_memory=winner.trader_memory,
            consistency_adjustments=[],
            sampling_votes=sampling_votes,
        )

    def _apply_consistency_reconciliation(
        self,
        trader_pass: TraderDecisionPass,
        *,
        request: BacktestRequest,
    ) -> TraderDecisionPass:
        if not request.enable_agent_consistency_check:
            return trader_pass
        adjustments: List[str] = list(trader_pass.consistency_adjustments)
        holding_action_map = {item.symbol: item.action for item in trader_pass.holding_reviews}
        dossier_action_map = {item.symbol: item.action for item in trader_pass.opportunity_dossiers}
        current_intents = list(trader_pass.trade_intents)

        dropped_intents: List[TradeIntent] = []
        kept_intents: List[TradeIntent] = []
        for intent in current_intents:
            if intent.symbol in dossier_action_map and intent.action in {"open_long", "add"}:
                dossier_action = dossier_action_map[intent.symbol]
                if dossier_action == "reject":
                    adjustments.append(
                        f"{intent.symbol}: dossier=reject 与 trade_intent={intent.action} 冲突，已丢弃交易意图。"
                    )
                    dropped_intents.append(intent)
                    continue
                if dossier_action == "watch" and intent.action == "open_long":
                    adjustments.append(
                        f"{intent.symbol}: dossier=watch 而 trade_intent=open_long，已降级为 watch 并丢弃。"
                    )
                    dropped_intents.append(intent)
                    continue
            kept_intents.append(intent)

        kept_symbols = {intent.symbol for intent in kept_intents}
        for symbol, action in holding_action_map.items():
            if action != "exit":
                continue
            if symbol in kept_symbols:
                continue
            review = next(item for item in trader_pass.holding_reviews if item.symbol == symbol)
            kept_intents.append(
                TradeIntent(
                    symbol=symbol,
                    action="exit",
                    target_weight=0.0,
                    confidence=review.confidence,
                    thesis=review.thesis or "holding_review 标记 exit 但缺失 intent，已自动补齐。",
                    invalidation=review.invalidation,
                    horizon_days=0,
                    rationale="auto-reconciled exit from holding_review=exit",
                    priority=0,
                )
            )
            adjustments.append(
                f"{symbol}: holding_review=exit 但 trade_intents 缺失对应 exit，已自动补一条。"
            )

        if dropped_intents or len(kept_intents) != len(current_intents):
            kept_intents.sort(key=lambda item: (item.priority, -item.confidence, item.symbol))

        if adjustments == trader_pass.consistency_adjustments and kept_intents == current_intents:
            return trader_pass

        return TraderDecisionPass(
            regime_label=trader_pass.regime_label,
            market_view=trader_pass.market_view,
            cash_bias=trader_pass.cash_bias,
            summary=trader_pass.summary,
            confidence=trader_pass.confidence,
            holding_reviews=trader_pass.holding_reviews,
            opportunity_dossiers=trader_pass.opportunity_dossiers,
            trade_intents=kept_intents,
            trader_memory=trader_pass.trader_memory,
            consistency_adjustments=adjustments,
            sampling_votes=trader_pass.sampling_votes,
        )

    def _parse_trader_response(
        self,
        *,
        candidate_signals: List[CandidateSignal],
        analysis_context: Dict[str, object],
        content: str,
    ) -> TraderDecisionPass:
        candidate_map = {item.symbol: item for item in candidate_signals}
        payload = json.loads(self._extract_json_text(content))
        alias_map = (analysis_context or {}).get("symbol_alias") or {}
        if alias_map:
            payload = self._deanonymize_payload(payload, alias_map)

        regime_label = self._parse_choice(
            payload=payload,
            key="regime_label",
            allowed={"risk_on", "selective", "defensive"},
        )
        market_view = str(payload.get("market_view") or "").strip()
        cash_bias = self._parse_probability(payload.get("cash_bias"), key="cash_bias")
        summary = str(payload.get("summary") or "").strip()
        confidence = self._parse_probability(payload.get("confidence"), key="confidence")

        holding_reviews_payload = payload.get("holding_reviews") or []
        opportunity_payload = payload.get("opportunity_dossiers") or []
        trade_intents_payload = payload.get("trade_intents") or []
        memory_payload = payload.get("memory_update") or {}

        expected_holding_symbols = {
            str(item.get("symbol"))
            for item in (analysis_context.get("holdings") or [])
            if isinstance(item, dict) and item.get("symbol")
        }
        expected_opportunity_symbols = {
            str(item.get("symbol"))
            for item in (analysis_context.get("opportunities") or [])
            if isinstance(item, dict) and item.get("symbol")
        }

        holding_reviews = self._parse_holding_reviews(
            payload_items=holding_reviews_payload,
            expected_symbols=expected_holding_symbols,
            candidate_map=candidate_map,
        )
        opportunity_dossiers = self._parse_opportunity_dossiers(
            payload_items=opportunity_payload,
            expected_symbols=expected_opportunity_symbols,
            candidate_map=candidate_map,
        )
        trade_intents = self._parse_trade_intents(
            payload_items=trade_intents_payload,
            candidate_map=candidate_map,
        )
        trader_memory = self._parse_memory_update(memory_payload)

        return TraderDecisionPass(
            regime_label=regime_label,
            market_view=market_view,
            cash_bias=cash_bias,
            summary=summary,
            confidence=confidence,
            holding_reviews=holding_reviews,
            opportunity_dossiers=opportunity_dossiers,
            trade_intents=trade_intents,
            trader_memory=trader_memory,
            consistency_adjustments=[],
            sampling_votes={},
        )

    @staticmethod
    def _deanonymize_payload(payload: object, alias_map: Dict[str, str]) -> object:
        """递归地把 LLM 返回中出现的 alias（A01 等）替换回真实 symbol。"""
        reverse_map = {value: key for key, value in alias_map.items()}
        if not reverse_map:
            return payload

        def _resolve(value: object) -> object:
            if isinstance(value, str):
                return reverse_map.get(value, value)
            if isinstance(value, list):
                return [_resolve(item) for item in value]
            if isinstance(value, dict):
                resolved: Dict[str, object] = {}
                for key, item in value.items():
                    new_key = reverse_map.get(key, key)
                    resolved[new_key] = _resolve(item)
                return resolved
            return value

        return _resolve(payload)

    def _parse_holding_reviews(
        self,
        *,
        payload_items: object,
        expected_symbols: set[str],
        candidate_map: Dict[str, CandidateSignal],
    ) -> List[HoldingReview]:
        if not isinstance(payload_items, list):
            raise ValueError("holding_reviews 必须是数组。")
        reviews: List[HoldingReview] = []
        seen_symbols: set[str] = set()
        for item in payload_items:
            if not isinstance(item, dict):
                raise ValueError("holding_reviews 中存在非法条目。")
            symbol = str(item.get("symbol") or "")
            if symbol not in candidate_map or symbol not in expected_symbols:
                raise ValueError(f"holding_reviews 包含非法 symbol: {symbol}")
            if symbol in seen_symbols:
                raise ValueError(f"holding_reviews 中存在重复 symbol: {symbol}")
            action = self._parse_choice_from_value(
                value=item.get("action"),
                key=f"holding_reviews[{symbol}].action",
                allowed=self.HOLDING_ACTIONS,
            )
            thesis_status = self._parse_choice_from_value(
                value=item.get("thesis_status"),
                key=f"holding_reviews[{symbol}].thesis_status",
                allowed=self.HOLDING_STATUSES,
            )
            review = HoldingReview(
                symbol=symbol,
                action=action,
                thesis_status=thesis_status,
                confidence=self._parse_probability(item.get("confidence"), key=f"holding_reviews[{symbol}].confidence"),
                summary=str(item.get("summary") or "").strip(),
                thesis=str(item.get("thesis") or "").strip(),
                risks=[str(value) for value in (item.get("risks") or [])][:4],
                invalidation=str(item.get("invalidation") or "").strip(),
                horizon_days=self._parse_non_negative_int(item.get("horizon_days"), key=f"holding_reviews[{symbol}].horizon_days"),
                target_weight=self._parse_optional_probability(
                    item.get("target_weight"),
                    key=f"holding_reviews[{symbol}].target_weight",
                ),
                priority=self._parse_int(item.get("priority"), key=f"holding_reviews[{symbol}].priority"),
            )
            reviews.append(review)
            seen_symbols.add(symbol)
        if seen_symbols != expected_symbols:
            missing = sorted(expected_symbols - seen_symbols)
            extra = sorted(seen_symbols - expected_symbols)
            raise ValueError(f"holding_reviews 与持仓集合不一致。missing={missing}, extra={extra}")
        reviews.sort(key=lambda item: (item.priority, item.symbol))
        return reviews

    def _parse_opportunity_dossiers(
        self,
        *,
        payload_items: object,
        expected_symbols: set[str],
        candidate_map: Dict[str, CandidateSignal],
    ) -> List[OpportunityDossier]:
        if not isinstance(payload_items, list):
            raise ValueError("opportunity_dossiers 必须是数组。")
        dossiers: List[OpportunityDossier] = []
        seen_symbols: set[str] = set()
        for item in payload_items:
            if not isinstance(item, dict):
                raise ValueError("opportunity_dossiers 中存在非法条目。")
            symbol = str(item.get("symbol") or "")
            if symbol not in candidate_map or symbol not in expected_symbols:
                raise ValueError(f"opportunity_dossiers 包含非法 symbol: {symbol}")
            if symbol in seen_symbols:
                raise ValueError(f"opportunity_dossiers 中存在重复 symbol: {symbol}")
            dossier = OpportunityDossier(
                symbol=symbol,
                action=self._parse_choice_from_value(
                    value=item.get("action"),
                    key=f"opportunity_dossiers[{symbol}].action",
                    allowed=self.OPPORTUNITY_ACTIONS,
                ),
                confidence=self._parse_probability(
                    item.get("confidence"),
                    key=f"opportunity_dossiers[{symbol}].confidence",
                ),
                summary=str(item.get("summary") or "").strip(),
                thesis=str(item.get("thesis") or "").strip(),
                edge_source=str(item.get("edge_source") or "").strip(),
                catalyst=str(item.get("catalyst") or "").strip(),
                risk_bucket=str(item.get("risk_bucket") or "").strip(),
                style_fit=str(item.get("style_fit") or "").strip(),
                why_now=str(item.get("why_now") or "").strip(),
                why_not_cash=str(item.get("why_not_cash") or "").strip(),
                risks=[str(value) for value in (item.get("risks") or [])][:4],
                invalidation=str(item.get("invalidation") or "").strip(),
                horizon_days=self._parse_non_negative_int(
                    item.get("horizon_days"),
                    key=f"opportunity_dossiers[{symbol}].horizon_days",
                ),
                target_weight=self._parse_optional_probability(
                    item.get("target_weight"),
                    key=f"opportunity_dossiers[{symbol}].target_weight",
                ),
            )
            dossiers.append(dossier)
            seen_symbols.add(symbol)
        if seen_symbols != expected_symbols:
            missing = sorted(expected_symbols - seen_symbols)
            extra = sorted(seen_symbols - expected_symbols)
            raise ValueError(f"opportunity_dossiers 与机会集合不一致。missing={missing}, extra={extra}")
        dossiers.sort(key=lambda item: item.symbol)
        return dossiers

    def _parse_trade_intents(
        self,
        *,
        payload_items: object,
        candidate_map: Dict[str, CandidateSignal],
    ) -> List[TradeIntent]:
        if not isinstance(payload_items, list):
            raise ValueError("trade_intents 必须是数组。")
        intents: List[TradeIntent] = []
        seen_symbols: set[str] = set()
        for item in payload_items:
            if not isinstance(item, dict):
                raise ValueError("trade_intents 中存在非法条目。")
            symbol = str(item.get("symbol") or "")
            if symbol not in candidate_map:
                raise ValueError(f"trade_intents 包含非法 symbol: {symbol}")
            if symbol in seen_symbols:
                raise ValueError(f"trade_intents 中存在重复 symbol: {symbol}")
            intent = TradeIntent(
                symbol=symbol,
                action=self._parse_choice_from_value(
                    value=item.get("action"),
                    key=f"trade_intents[{symbol}].action",
                    allowed=self.TRADE_ACTIONS,
                ),
                target_weight=self._parse_probability(
                    item.get("target_weight"),
                    key=f"trade_intents[{symbol}].target_weight",
                ),
                confidence=self._parse_probability(
                    item.get("confidence"),
                    key=f"trade_intents[{symbol}].confidence",
                ),
                thesis=str(item.get("thesis") or "").strip(),
                invalidation=str(item.get("invalidation") or "").strip(),
                horizon_days=self._parse_non_negative_int(
                    item.get("horizon_days"),
                    key=f"trade_intents[{symbol}].horizon_days",
                ),
                rationale=str(item.get("rationale") or "").strip(),
                priority=self._parse_int(item.get("priority"), key=f"trade_intents[{symbol}].priority"),
            )
            intents.append(intent)
            seen_symbols.add(symbol)
        intents.sort(key=lambda item: (item.priority, -item.confidence, item.symbol))
        return intents

    def _parse_memory_update(self, payload: object) -> TraderMemorySnapshot:
        if not isinstance(payload, dict):
            raise ValueError("memory_update 必须是对象。")
        open_theses = payload.get("open_theses") or {}
        if not isinstance(open_theses, dict):
            raise ValueError("memory_update.open_theses 必须是对象。")
        return TraderMemorySnapshot(
            focus_symbols=[str(item) for item in (payload.get("focus_symbols") or [])][:8],
            open_theses={str(symbol): str(thesis) for symbol, thesis in open_theses.items()},
            lessons=[str(item) for item in (payload.get("lessons") or [])][:8],
            caution_flags=[str(item) for item in (payload.get("caution_flags") or [])][:8],
        )

    def _build_rule_baseline_decision(
        self,
        *,
        trade_date: date,
        request: BacktestRequest,
        candidate_signals: List[CandidateSignal],
    ) -> AgentDecisionRecord:
        selected = candidate_signals[: request.max_positions]
        if not selected:
            return AgentDecisionRecord(
                rebalance_date=trade_date,
                candidate_signals=[],
                selected_symbols=[],
                target_weights={},
                rejected_symbols=[],
                summary="规则基线在当前调仓日没有可交易标的。",
                confidence=0.0,
                used_fallback=False,
                target_weight_source="rule_baseline",
            )
        weight = round(min(request.max_gross_exposure, 1.0) / len(selected), 4)
        selected_symbols = [item.symbol for item in selected]
        target_weights = {
            symbol: min(weight, request.max_position_weight)
            for symbol in selected_symbols
        }
        portfolio_cash_weight = round(max(0.0, 1.0 - sum(target_weights.values())), 4)
        return AgentDecisionRecord(
            rebalance_date=trade_date,
            candidate_signals=candidate_signals,
            selected_symbols=selected_symbols,
            target_weights=target_weights,
            actionable_symbols=selected_symbols,
            rejected_symbols=[item.symbol for item in candidate_signals if item.symbol not in selected_symbols],
            summary="已关闭交易员 overlay，本轮使用规则排序基线。",
            confidence=0.35,
            used_fallback=False,
            portfolio_cash_weight=portfolio_cash_weight,
            target_weight_source="rule_baseline",
        )

    def _build_summary(
        self,
        *,
        regime_label: str,
        selected_symbols: List[str],
        cash_weight: float,
    ) -> str:
        if not selected_symbols:
            return f"{regime_label} 环境下交易员选择保持现金。"
        return (
            f"{regime_label} 环境下交易员目标组合为 {', '.join(selected_symbols)}，"
            f"目标现金权重 {cash_weight:.2f}。"
        )

    def _parse_choice(self, *, payload: Dict[str, object], key: str, allowed: set[str]) -> str:
        return self._parse_choice_from_value(value=payload.get(key), key=key, allowed=allowed)

    def _parse_choice_from_value(self, *, value: object, key: str, allowed: set[str]) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in allowed:
            raise ValueError(f"{key} 非法: {value}")
        return normalized

    def _parse_probability(self, value: object, *, key: str) -> float:
        number = float(value)
        if number < 0 or number > 1:
            raise ValueError(f"{key} 必须在 0..1 之间。")
        return round(number, 4)

    def _parse_optional_probability(self, value: object, *, key: str) -> float | None:
        if value is None:
            return None
        return self._parse_probability(value, key=key)

    def _parse_non_negative_int(self, value: object, *, key: str) -> int:
        number = int(value)
        if number < 0:
            raise ValueError(f"{key} 不能为负数。")
        return number

    def _parse_int(self, value: object, *, key: str) -> int:
        return int(value)
