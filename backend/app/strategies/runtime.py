from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Mapping

from ..schemas import CandidateSignal, DailyBar, DailyBasicRecord, FinancialIndicatorRecord, InstrumentRecord, StrategyId
from .factors import (
    cashflow_score,
    growth_score,
    low_volatility_score,
    momentum_score,
    moving_average_gap_score,
    quality_score,
    size_score,
    turnover_score,
    valuation_score,
)
from .pool import PoolFilterStats, filter_stock_pool


@dataclass
class SignalContext:
    history: Mapping[str, List[DailyBar]]
    daily_basic_history: Mapping[str, Mapping[date, DailyBasicRecord]]
    financial_history: Mapping[str, List[FinancialIndicatorRecord]]
    instruments: Mapping[str, InstrumentRecord]
    current_index: int
    symbols: List[str]
    candidate_limit: int
    max_positions: int
    parameters: Dict[str, float]
    symbol_whitelist: List[str]
    market_whitelist: List[str]
    industry_whitelist: List[str]
    industry_blacklist: List[str]


@dataclass
class StrategySignalResult:
    candidate_signals: List[CandidateSignal]
    pool_stats: PoolFilterStats


def build_candidate_signals(strategy_id: StrategyId, context: SignalContext) -> StrategySignalResult:
    eligible_symbols, pool_stats = filter_stock_pool(
        symbols=context.symbols,
        history=context.history,
        instruments=context.instruments,
        current_index=context.current_index,
        symbol_whitelist=context.symbol_whitelist,
        market_whitelist=context.market_whitelist,
        industry_whitelist=context.industry_whitelist,
        industry_blacklist=context.industry_blacklist,
    )
    if strategy_id == StrategyId.BUY_AND_HOLD:
        return StrategySignalResult(_buy_and_hold(context, eligible_symbols), pool_stats)
    if strategy_id == StrategyId.DUAL_MA:
        return StrategySignalResult(_dual_ma(context, eligible_symbols), pool_stats)
    if strategy_id == StrategyId.RELATIVE_MOMENTUM:
        return StrategySignalResult(_relative_momentum(context, eligible_symbols), pool_stats)
    if strategy_id == StrategyId.TREND_LEADER:
        return StrategySignalResult(_trend_leader(context, eligible_symbols), pool_stats)
    if strategy_id == StrategyId.MULTI_FACTOR:
        return StrategySignalResult(_multi_factor(context, eligible_symbols), pool_stats)
    if strategy_id in (
        StrategyId.US_SINGLE_AGENT,
        StrategyId.US_SINGLE_AGENT_V2,
        StrategyId.US_MULTI_AGENT,
    ):
        return StrategySignalResult(_us_single_agent(context, eligible_symbols), pool_stats)
    return StrategySignalResult([], pool_stats)


def _buy_and_hold(context: SignalContext, symbols: List[str]) -> List[CandidateSignal]:
    candidates = [_candidate_signal(context, symbol, 1.0, {}) for symbol in symbols[:1]]
    return candidates


def _dual_ma(context: SignalContext, symbols: List[str]) -> List[CandidateSignal]:
    short_window = int(context.parameters.get("short_window", 10))
    long_window = int(context.parameters.get("long_window", 30))
    if short_window >= long_window:
        short_window = max(3, long_window // 2)
    ranked = [
        (
            symbol,
            {
                "trend": moving_average_gap_score(
                    context.history[symbol], context.current_index, short_window, long_window
                )
            },
        )
        for symbol in symbols
    ]
    return _top_positive_signals(context, ranked, context.candidate_limit)


def _relative_momentum(context: SignalContext, symbols: List[str]) -> List[CandidateSignal]:
    lookback = int(context.parameters.get("lookback", 20))
    ranked = [
        (
            symbol,
            {"momentum": momentum_score(context.history[symbol], context.current_index, lookback)},
        )
        for symbol in symbols
    ]
    return _top_positive_signals(context, ranked, context.candidate_limit)


def _trend_leader(context: SignalContext, symbols: List[str]) -> List[CandidateSignal]:
    lookback = int(context.parameters.get("lookback", 30))
    short_window = int(context.parameters.get("short_window", 8))
    long_window = int(context.parameters.get("long_window", 25))
    ranked = []
    for symbol in symbols:
        history = context.history[symbol]
        factor_scores = {
            "momentum": momentum_score(history, context.current_index, lookback) * 0.55,
            "trend": moving_average_gap_score(history, context.current_index, short_window, long_window) * 0.45,
        }
        ranked.append((symbol, factor_scores))
    return _top_positive_signals(context, ranked, context.candidate_limit)


def _multi_factor(context: SignalContext, symbols: List[str]) -> List[CandidateSignal]:
    lookback = int(context.parameters.get("lookback", 20))
    short_window = int(context.parameters.get("short_window", 10))
    long_window = int(context.parameters.get("long_window", 30))
    vol_lookback = int(context.parameters.get("vol_lookback", 20))
    momentum_weight = float(context.parameters.get("momentum_weight", 0.35))
    trend_weight = float(context.parameters.get("trend_weight", 0.3))
    low_vol_weight = float(context.parameters.get("low_vol_weight", 0.2))
    turnover_weight = float(context.parameters.get("turnover_weight", 0.15))
    value_weight = float(context.parameters.get("value_weight", 0.1))
    size_weight = float(context.parameters.get("size_weight", 0.05))
    quality_weight = float(context.parameters.get("quality_weight", 0.15))
    growth_weight = float(context.parameters.get("growth_weight", 0.1))
    cashflow_weight = float(context.parameters.get("cashflow_weight", 0.05))
    total_weight = (
        momentum_weight
        + trend_weight
        + low_vol_weight
        + turnover_weight
        + value_weight
        + size_weight
        + quality_weight
        + growth_weight
        + cashflow_weight
    )
    if total_weight <= 0:
        total_weight = 1.0
    raw_rows: Dict[str, Dict[str, float]] = {}
    for symbol in symbols:
        history = context.history[symbol]
        daily_basic = context.daily_basic_history.get(symbol, {}).get(history[context.current_index].trade_date)
        financial = _latest_financial_record(
            context.financial_history.get(symbol, []),
            history[context.current_index].trade_date,
        )
        raw_rows[symbol] = {
            "momentum": momentum_score(history, context.current_index, lookback),
            "trend": moving_average_gap_score(history, context.current_index, short_window, long_window),
            "low_vol": low_volatility_score(history, context.current_index, vol_lookback),
            "turnover": turnover_score(history, context.current_index, lookback),
            "value": valuation_score(daily_basic),
            "size": size_score(daily_basic),
            "quality": quality_score(financial),
            "growth": growth_score(financial),
            "cashflow": cashflow_score(financial),
        }

    weights = {
        "momentum": momentum_weight,
        "trend": trend_weight,
        "low_vol": low_vol_weight,
        "turnover": turnover_weight,
        "value": value_weight,
        "size": size_weight,
        "quality": quality_weight,
        "growth": growth_weight,
        "cashflow": cashflow_weight,
    }
    factor_score_rows = _rank_normalized_factor_scores(raw_rows, weights, total_weight)
    ranked = [(symbol, factor_scores) for symbol, factor_scores in factor_score_rows.items()]
    return _top_positive_signals(context, ranked, context.candidate_limit)


def _us_single_agent(context: SignalContext, symbols: List[str]) -> List[CandidateSignal]:
    lookback = int(context.parameters.get("lookback", 20))
    long_lookback = max(int(context.parameters.get("long_lookback", max(lookback * 3, 60))), lookback + 5)
    short_window = int(context.parameters.get("short_window", 8))
    long_window = int(context.parameters.get("long_window", 30))
    vol_lookback = int(context.parameters.get("vol_lookback", 20))

    leadership_weight = float(context.parameters.get("leadership_weight", 0.24))
    quality_weight = float(context.parameters.get("quality_weight", 0.22))
    growth_weight = float(context.parameters.get("growth_weight", 0.18))
    cashflow_weight = float(context.parameters.get("cashflow_weight", 0.12))
    stability_weight = float(context.parameters.get("stability_weight", 0.12))
    liquidity_weight = float(context.parameters.get("liquidity_weight", 0.08))
    valuation_weight = float(context.parameters.get("valuation_weight", 0.04))

    total_weight = (
        leadership_weight
        + quality_weight
        + growth_weight
        + cashflow_weight
        + stability_weight
        + liquidity_weight
        + valuation_weight
    )
    if total_weight <= 0:
        total_weight = 1.0

    ranked = []
    for symbol in symbols:
        history = context.history[symbol]
        trade_date = history[context.current_index].trade_date
        daily_basic = context.daily_basic_history.get(symbol, {}).get(trade_date)
        financial = _latest_financial_record(context.financial_history.get(symbol, []), trade_date)

        momentum_raw = (
            momentum_score(history, context.current_index, lookback) * 0.65
            + momentum_score(history, context.current_index, long_lookback) * 0.35
        )
        trend_raw = moving_average_gap_score(history, context.current_index, short_window, long_window)
        quality_raw = quality_score(financial)
        growth_raw = growth_score(financial)
        cashflow_raw = cashflow_score(financial)
        stability_raw = low_volatility_score(history, context.current_index, vol_lookback)
        liquidity_raw = turnover_score(history, context.current_index, lookback)
        valuation_raw = valuation_score(daily_basic)

        factor_scores = {
            "momentum": _normalized_signed(momentum_raw) * (leadership_weight * 0.55 / total_weight),
            "trend": _normalized_signed(trend_raw) * (leadership_weight * 0.45 / total_weight),
            "quality": _normalized_positive(quality_raw) * (quality_weight / total_weight),
            "growth": _normalized_signed(growth_raw) * (growth_weight / total_weight),
            "cashflow": _normalized_positive(cashflow_raw) * (cashflow_weight / total_weight),
            "low_vol": _normalized_positive(stability_raw) * (stability_weight / total_weight),
            "turnover": _normalized_positive(liquidity_raw) * (liquidity_weight / total_weight),
            "value": _normalized_positive(valuation_raw) * (valuation_weight / total_weight),
        }
        ranked.append((symbol, factor_scores))
    return _top_positive_signals(context, ranked, context.candidate_limit)


def _top_positive_signals(
    context: SignalContext,
    ranked: List[tuple[str, Dict[str, float]]],
    top_n: int,
) -> List[CandidateSignal]:
    normalized: List[tuple[str, float, Dict[str, float]]] = []
    for symbol, factor_scores in ranked:
        total_score = sum(factor_scores.values())
        if total_score <= 0:
            continue
        normalized.append((symbol, total_score, factor_scores))
    normalized.sort(key=lambda item: item[1], reverse=True)
    total = len(normalized)
    return [
        _candidate_signal(
            context,
            symbol,
            total_score,
            factor_scores,
            baseline_rank=rank,
            candidate_count=total,
        )
        for rank, (symbol, total_score, factor_scores) in enumerate(normalized[:top_n], start=1)
    ]


def _candidate_signal(
    context: SignalContext,
    symbol: str,
    total_score: float,
    factor_scores: Dict[str, float],
    *,
    baseline_rank: int = 0,
    candidate_count: int = 0,
) -> CandidateSignal:
    instrument = context.instruments[symbol]
    bar = context.history[symbol][context.current_index]
    return CandidateSignal(
        symbol=symbol,
        name=instrument.name,
        industry=instrument.industry,
        market=instrument.market,
        latest_close=round(bar.close, 2),
        latest_turnover=round(bar.turnover, 2),
        total_score=round(total_score, 6),
        factor_scores={key: round(value, 6) for key, value in factor_scores.items()},
        baseline_rank=baseline_rank,
        baseline_score_percentile=_baseline_percentile(baseline_rank, candidate_count),
    )


def _latest_financial_record(
    financial_records: List[FinancialIndicatorRecord],
    trade_date: date,
) -> FinancialIndicatorRecord | None:
    latest: FinancialIndicatorRecord | None = None
    for item in financial_records:
        if item.ann_date <= trade_date:
            latest = item
        else:
            break
    return latest


def _normalized_positive(value: float) -> float:
    if value <= 0:
        return 0.0
    return value / (1 + abs(value))


def _normalized_signed(value: float) -> float:
    if value == 0:
        return 0.0
    return value / (1 + abs(value))


def _rank_normalized_factor_scores(
    raw_rows: Dict[str, Dict[str, float]],
    weights: Dict[str, float],
    total_weight: float,
) -> Dict[str, Dict[str, float]]:
    if not raw_rows:
        return {}
    normalized_weights = {
        factor: max(weight, 0.0) / total_weight
        for factor, weight in weights.items()
        if weight > 0
    }
    percentiles_by_factor = {
        factor: _percentile_scores({symbol: row.get(factor, 0.0) for symbol, row in raw_rows.items()})
        for factor in normalized_weights
    }
    results: Dict[str, Dict[str, float]] = {}
    for symbol in raw_rows:
        results[symbol] = {
            factor: percentiles_by_factor[factor].get(symbol, 0.0) * weight
            for factor, weight in normalized_weights.items()
        }
    return results


def _percentile_scores(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    finite_items = [(symbol, float(value)) for symbol, value in values.items()]
    finite_items.sort(key=lambda item: item[1])
    if len(finite_items) == 1:
        return {finite_items[0][0]: 1.0 if abs(finite_items[0][1]) > 1e-12 else 0.0}
    if abs(finite_items[0][1] - finite_items[-1][1]) <= 1e-12:
        score = 0.0 if abs(finite_items[0][1]) <= 1e-12 else 0.5
        return {symbol: score for symbol, _value in finite_items}

    scores: Dict[str, float] = {}
    denominator = len(finite_items) - 1
    start = 0
    while start < len(finite_items):
        end = start
        while end + 1 < len(finite_items) and abs(finite_items[end + 1][1] - finite_items[start][1]) <= 1e-12:
            end += 1
        rank_score = ((start + end) / 2) / denominator
        for index in range(start, end + 1):
            scores[finite_items[index][0]] = rank_score
        start = end + 1
    return scores


def _baseline_percentile(rank: int, count: int) -> float:
    if rank <= 0 or count <= 0:
        return 0.0
    if count == 1:
        return 1.0
    return round(max(0.0, min(1.0, 1.0 - ((rank - 1) / (count - 1)))), 4)
