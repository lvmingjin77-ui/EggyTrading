from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Mapping

from ..schemas import IndustryExposure, InstrumentRecord, PositionSnapshot, RiskOverlayRecord


class PortfolioRiskEngine:
    REGIME_GROSS_MULTIPLIER = {
        "risk_on": 1.0,
        "selective": 0.85,
        "defensive": 0.6,
    }
    REGIME_POSITION_MULTIPLIER = {
        "risk_on": 1.0,
        "selective": 0.9,
        "defensive": 0.75,
    }

    def apply_overlay(
        self,
        *,
        trade_date,
        requested_weights: Dict[str, float],
        instruments: Mapping[str, InstrumentRecord],
        current_positions: List[PositionSnapshot],
        max_gross_exposure: float,
        max_industry_weight: float,
        max_estimated_turnover_ratio: float,
        max_single_position_weight: float | None = None,
        disallowed_symbols: Mapping[str, str] | None = None,
        regime_label: str | None = None,
        cash_bias: float | None = None,
    ) -> RiskOverlayRecord:
        notes: List[str] = []
        capped_symbols: List[str] = []
        removed_symbols: List[str] = []
        redistributed_weight = 0.0

        effective_gross, effective_single, regime_notes = self._apply_regime_scaling(
            max_gross_exposure=max_gross_exposure,
            max_single_position_weight=max_single_position_weight,
            regime_label=regime_label,
        )
        max_gross_exposure = effective_gross
        max_single_position_weight = effective_single
        if regime_notes:
            notes.extend(regime_notes)

        requested_weights = {
            symbol: float(weight)
            for symbol, weight in requested_weights.items()
            if abs(float(weight)) > 1e-6 and symbol in instruments
        }
        if cash_bias is not None:
            try:
                desired_long_gross = max(0.0, min(1.0, 1.0 - float(cash_bias)))
            except (TypeError, ValueError):
                desired_long_gross = 1.0
            requested_long_gross = sum(max(weight, 0.0) for weight in requested_weights.values())
            if requested_long_gross > desired_long_gross + 1e-6:
                max_gross_exposure = min(max_gross_exposure, desired_long_gross)
                notes.append("cash_bias 已作为目标多头仓位上限处理，避免重复缩放。")
        weights = dict(requested_weights)
        current_weight_map = {item.symbol: item.weight for item in current_positions}
        current_position_symbols = {item.symbol for item in current_positions if item.quantity != 0}
        disallowed_symbols = disallowed_symbols or {}
        if disallowed_symbols:
            removed_due_to_blocklist = [
                symbol
                for symbol in list(weights.keys())
                if symbol in disallowed_symbols and symbol not in current_position_symbols
            ]
            for symbol in removed_due_to_blocklist:
                removed_symbols.append(symbol)
                weights.pop(symbol, None)
            if removed_due_to_blocklist:
                blocked_reasons = sorted(set(disallowed_symbols[symbol] for symbol in removed_due_to_blocklist))
                notes.append(f"以下标的因事件/执行约束被禁止新开仓：{', '.join(blocked_reasons)}。")

        if max_single_position_weight is not None and max_single_position_weight > 0:
            for symbol, weight in list(weights.items()):
                if abs(weight) <= max_single_position_weight:
                    continue
                direction = 1.0 if weight > 0 else -1.0
                weights[symbol] = round(direction * max_single_position_weight, 4)
                capped_symbols.append(symbol)
            if capped_symbols:
                notes.append("部分标的超过单票上限，已执行单票降权。")

        gross_exposure = sum(abs(weight) for weight in weights.values())
        if gross_exposure > max_gross_exposure and gross_exposure > 0:
            scale = max_gross_exposure / gross_exposure
            weights = {symbol: round(weight * scale, 4) for symbol, weight in weights.items()}
            notes.append("目标组合已按最大总仓位约束缩放。")

        industry_cap_hits: List[str] = []
        if len(weights) > 1:
            weights, industry_cap_hits = self._enforce_industry_caps(weights, instruments, max_industry_weight)
            capped_symbols.extend(industry_cap_hits)
            if industry_cap_hits:
                notes.append("部分行业权重超过上限，已执行行业降权。")

        estimated_turnover_ratio = self._estimated_turnover_ratio(weights, current_weight_map)
        if estimated_turnover_ratio > max_estimated_turnover_ratio:
            new_symbols = [symbol for symbol in weights if symbol not in current_weight_map]
            new_symbols.sort(key=lambda symbol: weights[symbol])
            turnover_removed_new_entries = False
            while estimated_turnover_ratio > max_estimated_turnover_ratio and new_symbols:
                removed = new_symbols.pop(0)
                removed_symbols.append(removed)
                weights.pop(removed, None)
                estimated_turnover_ratio = self._estimated_turnover_ratio(weights, current_weight_map)
                turnover_removed_new_entries = True
            if turnover_removed_new_entries:
                notes.append("预估换手率过高，已优先移除部分新开仓标的。")

        target_gross = min(max_gross_exposure, sum(abs(weight) for weight in requested_weights.values()))
        before_redistribution = sum(abs(weight) for weight in weights.values())
        # signed portfolio（含空头）不做剩余权重再分配，避免把空头风险预算误转成长仓。
        if any(weight < 0 for weight in weights.values()):
            redistributed_weight = 0.0
        else:
            weights = self._redistribute_residual(
                weights=weights,
                instruments=instruments,
                target_gross=target_gross,
                max_single_position_weight=max_single_position_weight,
                max_industry_weight=max_industry_weight,
            )
            redistributed_weight = round(max(0.0, sum(abs(weight) for weight in weights.values()) - before_redistribution), 4)
        if redistributed_weight > 0:
            notes.append("风控后剩余权重已按约束重新分配给可保留标的。")
        pre_turnover_cap_weights = dict(weights)
        weights = self._blend_to_turnover_cap(
            weights=weights,
            current_weight_map=current_weight_map,
            max_estimated_turnover_ratio=max_estimated_turnover_ratio,
        )
        if weights != pre_turnover_cap_weights:
            for symbol in pre_turnover_cap_weights:
                if pre_turnover_cap_weights.get(symbol, 0.0) > 0 and weights.get(symbol, 0.0) <= 1e-6:
                    removed_symbols.append(symbol)
            notes.append("预估换手率在重分配后仍超限，已沿当前持仓方向收缩目标仓位。")
        estimated_turnover_ratio = self._estimated_turnover_ratio(weights, current_weight_map)

        industry_exposures = self._industry_exposures(weights, instruments)
        if any(self._normalized_industry(instruments[symbol].industry) is None for symbol in weights):
            notes.append("缺少行业元数据的标的已并入“未知行业”桶并纳入行业限额。")
        weights = {symbol: round(weight, 4) for symbol, weight in weights.items() if abs(weight) > 1e-6}
        return RiskOverlayRecord(
            trade_date=trade_date,
            selected_symbols=list(weights.keys()),
            requested_weights={symbol: round(weight, 4) for symbol, weight in requested_weights.items()},
            adjusted_weights=weights,
            gross_exposure=round(sum(abs(weight) for weight in weights.values()), 4),
            estimated_turnover_ratio=estimated_turnover_ratio,
            removed_symbols=removed_symbols,
            capped_symbols=sorted(set(capped_symbols)),
            industry_exposures=industry_exposures[:5],
            redistributed_weight=redistributed_weight,
            notes=notes,
        )

    def _apply_regime_scaling(
        self,
        *,
        max_gross_exposure: float,
        max_single_position_weight: float | None,
        regime_label: str | None,
    ) -> tuple[float, float | None, List[str]]:
        notes: List[str] = []
        gross_multiplier = 1.0
        position_multiplier = 1.0
        if regime_label:
            normalized = regime_label.strip().lower()
            if normalized in self.REGIME_GROSS_MULTIPLIER:
                gross_multiplier *= self.REGIME_GROSS_MULTIPLIER[normalized]
                position_multiplier *= self.REGIME_POSITION_MULTIPLIER[normalized]
        if gross_multiplier < 0.999 or position_multiplier < 0.999:
            notes.append(
                "regime 动态风控已将总敞口/单票上限按 "
                f"{round(gross_multiplier,3)}/{round(position_multiplier,3)} 系数收紧。"
            )
        effective_gross = max(0.05, max_gross_exposure * gross_multiplier)
        effective_single = (
            max(0.02, max_single_position_weight * position_multiplier)
            if max_single_position_weight and max_single_position_weight > 0
            else max_single_position_weight
        )
        return round(effective_gross, 4), (
            round(effective_single, 4) if effective_single is not None else None
        ), notes

    def _redistribute_residual(
        self,
        *,
        weights: Dict[str, float],
        instruments: Mapping[str, InstrumentRecord],
        target_gross: float,
        max_single_position_weight: float | None,
        max_industry_weight: float,
    ) -> Dict[str, float]:
        if not weights:
            return {}
        residual = round(max(0.0, target_gross - sum(weights.values())), 6)
        if residual <= 0:
            return weights
        max_single_position_weight = max_single_position_weight or target_gross
        while residual > 1e-6:
            industry_weights = defaultdict(float)
            for symbol, weight in weights.items():
                industry_weights[self._normalized_industry(instruments[symbol].industry) or "未知行业"] += weight
            candidates: List[str] = []
            for symbol, weight in weights.items():
                industry = self._normalized_industry(instruments[symbol].industry) or "未知行业"
                if weight >= max_single_position_weight - 1e-6:
                    continue
                if industry_weights[industry] >= max_industry_weight - 1e-6:
                    continue
                candidates.append(symbol)
            if not candidates:
                break
            total = sum(weights[symbol] for symbol in candidates)
            progress = 0.0
            for symbol in candidates:
                industry = self._normalized_industry(instruments[symbol].industry) or "未知行业"
                single_room = max_single_position_weight - weights[symbol]
                industry_room = max_industry_weight - industry_weights[industry]
                add = residual / len(candidates) if total <= 0 else residual * (weights[symbol] / total)
                add = min(add, single_room, industry_room)
                if add <= 1e-6:
                    continue
                weights[symbol] += add
                industry_weights[industry] += add
                residual -= add
                progress += add
            if progress <= 1e-6:
                break
        return {symbol: round(weight, 4) for symbol, weight in weights.items() if weight > 0}

    def _enforce_industry_caps(
        self,
        weights: Dict[str, float],
        instruments: Mapping[str, InstrumentRecord],
        max_industry_weight: float,
    ) -> tuple[Dict[str, float], List[str]]:
        capped_symbols: List[str] = []
        industry_buckets: Dict[str, List[str]] = defaultdict(list)
        for symbol in weights:
            industry = self._normalized_industry(instruments[symbol].industry) or "未知行业"
            industry_buckets[industry].append(symbol)
        for industry, symbols in industry_buckets.items():
            industry_weight = sum(abs(weights[symbol]) for symbol in symbols)
            if industry_weight <= max_industry_weight or industry_weight <= 0:
                continue
            scale = max_industry_weight / industry_weight
            for symbol in symbols:
                weights[symbol] = round(weights[symbol] * scale, 4)
                capped_symbols.append(symbol)
        return weights, capped_symbols

    def _industry_exposures(
        self,
        weights: Dict[str, float],
        instruments: Mapping[str, InstrumentRecord],
    ) -> List[IndustryExposure]:
        industry_buckets: Dict[str, List[str]] = defaultdict(list)
        for symbol in weights:
            industry = self._normalized_industry(instruments[symbol].industry) or "未知行业"
            industry_buckets[industry].append(symbol)
        exposures = [
            IndustryExposure(industry=industry, weight=round(sum(abs(weights[symbol]) for symbol in symbols), 4))
            for industry, symbols in industry_buckets.items()
            if any(symbol in weights for symbol in symbols)
        ]
        exposures.sort(key=lambda item: item.weight, reverse=True)
        return exposures

    def _blend_to_turnover_cap(
        self,
        *,
        weights: Dict[str, float],
        current_weight_map: Dict[str, float],
        max_estimated_turnover_ratio: float,
    ) -> Dict[str, float]:
        estimated_turnover_ratio = self._estimated_turnover_ratio(weights, current_weight_map)
        if estimated_turnover_ratio <= max_estimated_turnover_ratio:
            return {symbol: round(weight, 4) for symbol, weight in weights.items() if abs(weight) > 1e-6}
        low = 0.0
        high = 1.0
        for _ in range(32):
            alpha = (low + high) / 2
            candidate = self._blend_weights(weights=weights, current_weight_map=current_weight_map, alpha=alpha)
            if self._estimated_turnover_ratio(candidate, current_weight_map) <= max_estimated_turnover_ratio:
                low = alpha
            else:
                high = alpha
        return self._blend_weights(weights=weights, current_weight_map=current_weight_map, alpha=low)

    def _blend_weights(
        self,
        *,
        weights: Dict[str, float],
        current_weight_map: Dict[str, float],
        alpha: float,
    ) -> Dict[str, float]:
        blended: Dict[str, float] = {}
        for symbol in set(weights) | set(current_weight_map):
            value = current_weight_map.get(symbol, 0.0) + alpha * (weights.get(symbol, 0.0) - current_weight_map.get(symbol, 0.0))
            if abs(value) > 1e-6:
                blended[symbol] = round(value, 4)
        return blended

    def _estimated_turnover_ratio(self, weights: Dict[str, float], current_weight_map: Dict[str, float]) -> float:
        return round(
            0.5
            * sum(abs(weights.get(symbol, 0.0) - current_weight_map.get(symbol, 0.0)) for symbol in set(weights) | set(current_weight_map)),
            4,
        )

    def _normalized_industry(self, industry: str | None) -> str | None:
        if not industry:
            return None
        normalized = industry.strip()
        if not normalized or normalized.lower() == "unknown":
            return None
        return normalized
