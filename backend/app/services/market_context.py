from __future__ import annotations

from statistics import median
from typing import Dict, List, Mapping

from ..providers.local_research_cache_provider import LocalResearchCacheProvider
from ..schemas import CandidateSignal, DailyBar, DailyBasicRecord, MarketContextSnapshot


class MarketContextService:
    def __init__(self, local_research_cache_provider: LocalResearchCacheProvider | None = None) -> None:
        self.local_research_cache_provider = local_research_cache_provider

    def build_snapshot(
        self,
        *,
        trade_date,
        current_index: int,
        benchmark_history: List[DailyBar],
        universe_symbols: List[str],
        price_history: Mapping[str, List[DailyBar]],
        daily_basic_history: Mapping[str, Mapping[object, DailyBasicRecord]],
        candidate_signals: List[CandidateSignal],
        ) -> MarketContextSnapshot:
        breadth_scores: List[float] = []
        turnovers: List[float] = []
        pb_values: List[float] = []
        pe_values: List[float] = []
        total_mv_values: List[float] = []

        for symbol in universe_symbols:
            bars = price_history[symbol]
            current_bar = bars[current_index]
            turnovers.append(current_bar.turnover)
            if current_index > 0 and bars[current_index - 1].close > 0:
                breadth_scores.append(1.0 if current_bar.close >= bars[current_index - 1].close else 0.0)
            daily_basic = daily_basic_history.get(symbol, {}).get(trade_date)
            if daily_basic and daily_basic.pb and daily_basic.pb > 0:
                pb_values.append(daily_basic.pb)
            if daily_basic and daily_basic.pe_ttm and daily_basic.pe_ttm > 0:
                pe_values.append(daily_basic.pe_ttm)
            if daily_basic and daily_basic.total_mv and daily_basic.total_mv > 0:
                total_mv_values.append(daily_basic.total_mv)

        benchmark_20d_return = self._lookback_return(benchmark_history, current_index, 20)
        benchmark_60d_return = self._lookback_return(benchmark_history, current_index, 60)
        macro_snapshot = {}
        global_market_event = {}
        if self.local_research_cache_provider and self.local_research_cache_provider.enabled:
            macro_snapshot = self.local_research_cache_provider.load_macro_snapshot(trade_date)
            global_market_event = self.local_research_cache_provider.load_global_market_event(trade_date)
        return MarketContextSnapshot(
            trade_date=trade_date,
            benchmark_20d_return=round(benchmark_20d_return, 4),
            benchmark_60d_return=round(benchmark_60d_return, 4),
            universe_breadth=round(sum(breadth_scores) / len(breadth_scores), 4) if breadth_scores else 0.0,
            average_turnover=round(sum(turnovers) / len(turnovers), 2) if turnovers else 0.0,
            median_pb=round(median(pb_values), 4) if pb_values else 0.0,
            median_pe_ttm=round(median(pe_values), 4) if pe_values else 0.0,
            median_total_mv=round(median(total_mv_values), 2) if total_mv_values else 0.0,
            macro_regime=str(macro_snapshot.get("macro_regime") or ""),
            rates_regime=str(macro_snapshot.get("rates_regime") or ""),
            curve_regime=str(macro_snapshot.get("curve_regime") or ""),
            vol_regime=str(macro_snapshot.get("vol_regime") or ""),
            fed_funds=macro_snapshot.get("fed_funds"),
            ust10y=macro_snapshot.get("ust10y"),
            ust2y=macro_snapshot.get("ust2y"),
            vix=macro_snapshot.get("vix"),
            yield_curve_10y2y=macro_snapshot.get("yield_curve_10y2y"),
            financial_stress=macro_snapshot.get("financial_stress"),
            macro_news_summary=str(global_market_event.get("macro_news_summary") or ""),
            macro_news_polarity=str(global_market_event.get("macro_news_polarity") or ""),
            macro_news_importance=str(global_market_event.get("macro_news_importance") or ""),
            macro_news_event_type=str(global_market_event.get("macro_news_event_type") or ""),
        )

    def _lookback_return(self, history: List[DailyBar], current_index: int, lookback: int) -> float:
        if current_index < lookback:
            return 0.0
        base = history[current_index - lookback].close
        latest = history[current_index].close
        if base <= 0:
            return 0.0
        return latest / base - 1
