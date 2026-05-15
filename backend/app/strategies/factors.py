from __future__ import annotations

from math import log, sqrt
from statistics import pstdev
from typing import List

from ..schemas import DailyBar, DailyBasicRecord, FinancialIndicatorRecord


def closes_until(series: List[DailyBar], current_index: int, window: int) -> List[float]:
    if current_index + 1 < window:
        return []
    return [bar.close for bar in series[current_index + 1 - window : current_index + 1]]


def momentum_score(series: List[DailyBar], current_index: int, lookback: int) -> float:
    if current_index < lookback:
        return 0.0
    latest = series[current_index].close
    base = series[current_index - lookback].close
    if base <= 0:
        return 0.0
    return latest / base - 1


def moving_average_gap_score(series: List[DailyBar], current_index: int, short_window: int, long_window: int) -> float:
    closes = closes_until(series, current_index, long_window)
    if not closes or short_window >= long_window:
        return 0.0
    short_ma = sum(closes[-short_window:]) / short_window
    long_ma = sum(closes) / long_window
    if long_ma <= 0:
        return 0.0
    return short_ma / long_ma - 1


def low_volatility_score(series: List[DailyBar], current_index: int, lookback: int) -> float:
    closes = closes_until(series, current_index, lookback + 1)
    if len(closes) < lookback + 1:
        return 0.0
    returns = []
    for idx in range(1, len(closes)):
        previous = closes[idx - 1]
        current = closes[idx]
        if previous <= 0:
            continue
        returns.append(current / previous - 1)
    if len(returns) < 2:
        return 0.0
    volatility = pstdev(returns) * sqrt(252)
    if volatility <= 0:
        return 0.0
    return 1 / volatility


def turnover_score(series: List[DailyBar], current_index: int, lookback: int) -> float:
    window = series[max(0, current_index + 1 - lookback) : current_index + 1]
    if not window:
        return 0.0
    latest = window[-1].turnover
    average = sum(bar.turnover for bar in window) / len(window)
    if average <= 0:
        return 0.0
    return latest / average - 1


def valuation_score(daily_basic: DailyBasicRecord | None) -> float:
    if daily_basic is None:
        return 0.0
    scores = []
    if daily_basic.pb and daily_basic.pb > 0:
        scores.append(1 / daily_basic.pb)
    if daily_basic.pe_ttm and daily_basic.pe_ttm > 0:
        scores.append(1 / daily_basic.pe_ttm)
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def size_score(daily_basic: DailyBasicRecord | None) -> float:
    if daily_basic is None or not daily_basic.total_mv or daily_basic.total_mv <= 0:
        return 0.0
    return 1 / max(log(daily_basic.total_mv + 10), 1)


def quality_score(financial: FinancialIndicatorRecord | None) -> float:
    if financial is None:
        return 0.0
    components = []
    if financial.roe is not None and financial.roe > 0:
        components.append(financial.roe / 20)
    if financial.roa is not None and financial.roa > 0:
        components.append(financial.roa / 5)
    if financial.grossprofit_margin is not None and financial.grossprofit_margin > 0:
        components.append(financial.grossprofit_margin / 50)
    if not components:
        return 0.0
    return sum(components) / len(components)


def growth_score(financial: FinancialIndicatorRecord | None) -> float:
    if financial is None:
        return 0.0
    components = []
    if financial.netprofit_yoy is not None:
        components.append(financial.netprofit_yoy / 30)
    if financial.revenue_yoy is not None:
        components.append(financial.revenue_yoy / 25)
    if not components:
        return 0.0
    return sum(components) / len(components)


def cashflow_score(financial: FinancialIndicatorRecord | None) -> float:
    if financial is None or financial.ocf_to_or is None:
        return 0.0
    return financial.ocf_to_or / 20
