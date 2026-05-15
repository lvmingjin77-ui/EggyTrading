from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Dict, List, Optional

from ..schemas import (
    DrawdownWindow,
    EquityPoint,
    MonthlyReturn,
    RiskReport,
    RobustnessReport,
    TradeRecord,
    YearlyReturn,
)


def build_risk_report(
    equity_curve: List[EquityPoint],
    trades: List[TradeRecord],
    position_counts: List[int],
    peak_position_weight: float,
    liquidity_filtered_signals: int,
    listing_filtered_signals: int,
    limit_blocked_buys: int,
    limit_blocked_sells: int,
    one_price_blocked_buys: int,
    one_price_blocked_sells: int,
    weight_capped_orders: int,
) -> RiskReport:
    average_equity = mean(point.equity for point in equity_curve) if equity_curve else 0.0
    turnover_notional = sum(trade.notional for trade in trades)
    turnover_ratio = turnover_notional / average_equity if average_equity else 0.0
    return RiskReport(
        avg_position_count=round(mean(position_counts), 2) if position_counts else 0.0,
        peak_position_weight=round(peak_position_weight, 4),
        turnover_ratio=round(turnover_ratio, 4),
        liquidity_filtered_signals=liquidity_filtered_signals,
        listing_filtered_signals=listing_filtered_signals,
        limit_blocked_buys=limit_blocked_buys,
        limit_blocked_sells=limit_blocked_sells,
        one_price_blocked_buys=one_price_blocked_buys,
        one_price_blocked_sells=one_price_blocked_sells,
        weight_capped_orders=weight_capped_orders,
        drawdown_windows=_extract_drawdown_windows(equity_curve),
    )


def build_robustness_report(equity_curve: List[EquityPoint]) -> RobustnessReport:
    strategy_months = _monthly_snapshot(equity_curve, key="equity")
    yearly_returns = _yearly_returns(equity_curve)
    split_index = _holdout_split_index(equity_curve)
    in_sample_return = _segment_return(equity_curve[:split_index], "equity")
    out_of_sample_return = _segment_return(equity_curve[split_index - 1 :], "equity")
    benchmark_return = _segment_return(equity_curve, "benchmark_equity")
    positive_months = sum(1 for item in strategy_months if item.return_rate > 0)
    negative_months = sum(1 for item in strategy_months if item.return_rate < 0)
    return RobustnessReport(
        in_sample_return=round(in_sample_return, 4),
        out_of_sample_return=round(out_of_sample_return, 4),
        full_period_benchmark_return=round(benchmark_return, 4),
        positive_months=positive_months,
        negative_months=negative_months,
        yearly_returns=yearly_returns,
        monthly_returns=strategy_months,
    )


def _holdout_split_index(equity_curve: List[EquityPoint]) -> int:
    if len(equity_curve) < 3:
        return max(len(equity_curve) // 2, 1)
    return max(int(len(equity_curve) * 0.7), 1)


def _segment_return(points: List[EquityPoint], key: str) -> float:
    if len(points) < 2:
        return 0.0
    start = getattr(points[0], key)
    end = getattr(points[-1], key)
    if not start:
        return 0.0
    return end / start - 1


def _yearly_returns(equity_curve: List[EquityPoint]) -> List[YearlyReturn]:
    strategy_by_year: Dict[int, List[EquityPoint]] = defaultdict(list)
    for point in equity_curve:
        strategy_by_year[point.trade_date.year].append(point)
    results: List[YearlyReturn] = []
    for year in sorted(strategy_by_year):
        points = strategy_by_year[year]
        strategy_return = _segment_return(points, "equity")
        benchmark_return = _segment_return(points, "benchmark_equity")
        results.append(
            YearlyReturn(
                year=year,
                return_rate=round(strategy_return, 4),
                benchmark_return=round(benchmark_return, 4),
                excess_return=round(strategy_return - benchmark_return, 4),
            )
        )
    return results


def _monthly_snapshot(equity_curve: List[EquityPoint], key: str) -> List[MonthlyReturn]:
    monthly_points: Dict[str, List[EquityPoint]] = defaultdict(list)
    for point in equity_curve:
        month = point.trade_date.strftime("%Y-%m")
        monthly_points[month].append(point)
    results: List[MonthlyReturn] = []
    for month in sorted(monthly_points):
        points = monthly_points[month]
        start = getattr(points[0], key)
        end = getattr(points[-1], key)
        return_rate = end / start - 1 if start else 0.0
        results.append(MonthlyReturn(month=month, return_rate=round(return_rate, 4)))
    return results


def _extract_drawdown_windows(equity_curve: List[EquityPoint]) -> List[DrawdownWindow]:
    if not equity_curve:
        return []
    windows: List[DrawdownWindow] = []
    peak_equity = equity_curve[0].equity
    peak_date = equity_curve[0].trade_date
    active_start = peak_date
    trough_date = peak_date
    trough_drawdown = 0.0
    recovering = False
    for point in equity_curve[1:]:
        if point.equity >= peak_equity:
            if recovering and trough_drawdown < 0:
                windows.append(
                    DrawdownWindow(
                        start_date=active_start,
                        trough_date=trough_date,
                        end_date=point.trade_date,
                        drawdown=round(trough_drawdown, 4),
                    )
                )
            peak_equity = point.equity
            peak_date = point.trade_date
            active_start = peak_date
            trough_date = peak_date
            trough_drawdown = 0.0
            recovering = False
            continue
        recovering = True
        if point.drawdown < trough_drawdown:
            trough_drawdown = point.drawdown
            trough_date = point.trade_date
    if recovering and trough_drawdown < 0:
        windows.append(
            DrawdownWindow(
                start_date=active_start,
                trough_date=trough_date,
                end_date=None,
                drawdown=round(trough_drawdown, 4),
            )
        )
    windows.sort(key=lambda item: item.drawdown)
    return windows[:5]
