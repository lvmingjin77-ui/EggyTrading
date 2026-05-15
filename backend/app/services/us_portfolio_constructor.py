from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..schemas import BacktestRequest, CandidateSignal, TradeIntent


@dataclass
class PortfolioConstructionResult:
    selected_symbols: List[str]
    target_weights: Dict[str, float]
    portfolio_cash_weight: float
    rejected_symbols: List[str]
    replacement_order: List[str]
    exit_order: List[str]
    holding_horizon_days: int
    constructor_notes: List[str]
    actionable_symbols: List[str]


class USDeterministicPortfolioConstructor:
    INVEST_ACTIONS = {"open_long", "add", "hold", "trim"}
    ACTIONABLE_ACTIONS = {"open_long", "add", "trim", "exit"}

    def construct(
        self,
        *,
        request: BacktestRequest,
        candidate_signals: List[CandidateSignal],
        trade_intents: List[TradeIntent],
        portfolio_state: Dict[str, object] | None = None,
    ) -> PortfolioConstructionResult:
        portfolio_state = portfolio_state or {}
        candidate_map = {item.symbol: item for item in candidate_signals}
        current_symbols = [
            str(item.get("symbol"))
            for item in (portfolio_state.get("positions") or [])
            if isinstance(item, dict) and item.get("symbol")
        ]

        ordered_intents = self._order_intents(trade_intents=trade_intents, candidate_map=candidate_map)
        investable_intents = [item for item in ordered_intents if item.action in self.INVEST_ACTIONS and item.target_weight > 0]
        selected_intents = investable_intents[: request.max_positions]
        selected_symbols = [item.symbol for item in selected_intents]
        target_weights, notes = self._project_weights(
            request=request,
            intents=selected_intents,
        )

        target_weights = {symbol: weight for symbol, weight in target_weights.items() if weight > 0}
        selected_symbols = [symbol for symbol in selected_symbols if symbol in target_weights]
        rejected_symbols = [item.symbol for item in candidate_signals if item.symbol not in selected_symbols]
        replacement_order = selected_symbols + [
            item.symbol for item in investable_intents if item.symbol not in selected_symbols
        ]
        exit_order = self._build_exit_order(
            current_symbols=current_symbols,
            ordered_intents=ordered_intents,
            selected_symbols=selected_symbols,
        )
        actionable_symbols = [
            item.symbol
            for item in ordered_intents
            if item.action in self.ACTIONABLE_ACTIONS and item.symbol not in selected_symbols + exit_order
        ]
        actionable_symbols = selected_symbols + exit_order + actionable_symbols
        holding_horizon_days = self._holding_horizon_days(selected_intents)
        cash_weight = round(max(0.0, 1.0 - sum(target_weights.values())), 4)

        if len(investable_intents) > request.max_positions:
            notes.append(f"交易员给出了 {len(investable_intents)} 个建仓意图，组合层仅保留前 {request.max_positions} 个。")

        return PortfolioConstructionResult(
            selected_symbols=selected_symbols,
            target_weights=target_weights,
            portfolio_cash_weight=cash_weight,
            rejected_symbols=rejected_symbols,
            replacement_order=replacement_order,
            exit_order=exit_order,
            holding_horizon_days=holding_horizon_days,
            constructor_notes=notes,
            actionable_symbols=actionable_symbols,
        )

    def _order_intents(
        self,
        *,
        trade_intents: List[TradeIntent],
        candidate_map: Dict[str, CandidateSignal],
    ) -> List[TradeIntent]:
        seen_symbols: set[str] = set()
        valid_intents: List[TradeIntent] = []
        for intent in trade_intents:
            if intent.symbol not in candidate_map:
                continue
            if intent.symbol in seen_symbols:
                raise ValueError(f"trade_intents 中存在重复 symbol: {intent.symbol}")
            seen_symbols.add(intent.symbol)
            valid_intents.append(intent)
        valid_intents.sort(
            key=lambda item: (
                item.priority,
                -item.confidence,
                -item.target_weight,
            )
        )
        return valid_intents

    def _project_weights(
        self,
        *,
        request: BacktestRequest,
        intents: List[TradeIntent],
    ) -> tuple[Dict[str, float], List[str]]:
        notes: List[str] = []
        clipped_weights: Dict[str, float] = {}
        for intent in intents:
            clipped_weight = min(max(intent.target_weight, 0.0), request.max_position_weight)
            if clipped_weight < intent.target_weight:
                notes.append(f"{intent.symbol} 的目标权重被单票上限裁剪到 {request.max_position_weight:.2f}。")
            clipped_weights[intent.symbol] = clipped_weight

        total_requested = sum(clipped_weights.values())
        if total_requested <= 0:
            return {}, notes
        if total_requested <= request.max_gross_exposure:
            return {symbol: round(weight, 4) for symbol, weight in clipped_weights.items() if weight > 0}, notes

        scale = request.max_gross_exposure / total_requested
        notes.append(
            f"交易员目标总仓位 {total_requested:.2f} 超过总仓位上限 {request.max_gross_exposure:.2f}，已按比例压缩。"
        )
        return {
            symbol: round(weight * scale, 4)
            for symbol, weight in clipped_weights.items()
            if weight > 0
        }, notes

    def _build_exit_order(
        self,
        *,
        current_symbols: List[str],
        ordered_intents: List[TradeIntent],
        selected_symbols: List[str],
    ) -> List[str]:
        selected_set = set(selected_symbols)
        exit_order: List[str] = []
        explicit_exit_symbols = [
            item.symbol
            for item in ordered_intents
            if item.action == "exit" and item.symbol in current_symbols
        ]
        for symbol in current_symbols:
            if symbol not in selected_set and symbol not in exit_order:
                exit_order.append(symbol)
        for symbol in explicit_exit_symbols:
            if symbol not in exit_order:
                exit_order.append(symbol)
        return exit_order

    def _holding_horizon_days(self, intents: List[TradeIntent]) -> int:
        horizons = [item.horizon_days for item in intents if item.horizon_days > 0]
        if not horizons:
            return 10
        return round(sum(horizons) / len(horizons))
