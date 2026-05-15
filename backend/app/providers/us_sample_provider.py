from __future__ import annotations

from datetime import date, timedelta
from math import sin
from typing import Dict, List

from ..schemas import (
    DatasetEventRecord,
    DailyBar,
    DailyBasicRecord,
    FinancialIndicatorRecord,
    InstrumentRecord,
    MarketId,
    TradeCalendarDay,
)
from .base import ImportedDataset


class USSampleProvider:
    dataset_id = "sample_us_stock_v1"

    def build_dataset(self) -> ImportedDataset:
        instruments = [
            InstrumentRecord("AAPL", "Apple", "Consumer Electronics", date(1980, 12, 12), "NASDAQ"),
            InstrumentRecord("MSFT", "Microsoft", "Software", date(1986, 3, 13), "NASDAQ"),
            InstrumentRecord("NVDA", "NVIDIA", "Semiconductors", date(1999, 1, 22), "NASDAQ"),
            InstrumentRecord("JPM", "JPMorgan Chase", "Banks", date(1969, 5, 1), "NYSE"),
            InstrumentRecord("XOM", "Exxon Mobil", "Energy", date(1978, 1, 2), "NYSE"),
        ]
        trade_dates = self._generate_trade_dates(date(2024, 1, 2), 220)
        calendar = [TradeCalendarDay(trade_date=trade_date, is_open=True) for trade_date in trade_dates]
        price_history = self._generate_prices(instruments, trade_dates)
        daily_basics = self._generate_daily_basics(instruments, price_history)
        financial_indicators = self._generate_financial_indicators(instruments, trade_dates)
        events = self._generate_events(instruments, trade_dates)
        index_bars = self._generate_benchmark(trade_dates)

        daily_bars: List[DailyBar] = []
        for bars in price_history.values():
            daily_bars.extend(bars)

        return ImportedDataset(
            dataset_id=self.dataset_id,
            market_id=MarketId.US_STOCK,
            name="美股日频样例数据集",
            source_type="sample_us",
            benchmark_symbol="SPY",
            instruments=instruments,
            trade_calendar=calendar,
            daily_bars=daily_bars,
            daily_basics=daily_basics,
            financial_indicators=financial_indicators,
            events=events,
            index_bars=index_bars,
            notes=[
                "内置美股样例数据集，适合在不影响 A 股逻辑的前提下验证美股页面、导入和回测链路。",
                "样例数据不代表真实市场表现，真实美股研究建议导入 yfinance 数据集。",
            ],
        )

    def _generate_trade_dates(self, start: date, sessions: int) -> List[date]:
        trade_dates: List[date] = []
        current = start
        while len(trade_dates) < sessions:
            if current.weekday() < 5:
                trade_dates.append(current)
            current += timedelta(days=1)
        return trade_dates

    def _series(self, seed: float, base: float, slope: float, trade_dates: List[date]) -> List[float]:
        values: List[float] = []
        for idx, _ in enumerate(trade_dates):
            cyclical = sin((idx + seed) / 10.5) * base * 0.08
            trend = slope * idx
            shock = sin((idx + seed) / 4.3) * base * 0.015
            values.append(round(max(10.0, base + cyclical + trend + shock), 2))
        return values

    def _generate_prices(
        self,
        instruments: List[InstrumentRecord],
        trade_dates: List[date],
    ) -> Dict[str, List[DailyBar]]:
        configs = {
            "AAPL": (2.1, 188.0, 0.12),
            "MSFT": (4.3, 372.0, 0.2),
            "NVDA": (7.4, 480.0, 0.35),
            "JPM": (3.5, 165.0, 0.06),
            "XOM": (5.8, 104.0, 0.03),
        }
        history: Dict[str, List[DailyBar]] = {}
        for instrument in instruments:
            seed, base, slope = configs[instrument.symbol]
            closes = self._series(seed, base, slope, trade_dates)
            bars: List[DailyBar] = []
            for idx, trade_date in enumerate(trade_dates):
                close = closes[idx]
                previous = closes[idx - 1] if idx > 0 else close
                open_price = round((close + previous) / 2, 2)
                high = round(max(open_price, close) * 1.015, 2)
                low = round(min(open_price, close) * 0.985, 2)
                volume = int(2_500_000 + idx * 7_500 + seed * 80_000)
                turnover = round(volume * close, 2)
                bars.append(
                    DailyBar(
                        trade_date=trade_date,
                        symbol=instrument.symbol,
                        open=open_price,
                        high=high,
                        low=low,
                        close=close,
                        volume=volume,
                        turnover=turnover,
                    )
                )
            history[instrument.symbol] = bars
        return history

    def _generate_daily_basics(
        self,
        instruments: List[InstrumentRecord],
        history: Dict[str, List[DailyBar]],
    ) -> List[DailyBasicRecord]:
        base_multipliers = {
            "AAPL": (28.0, 42.0, 2_950_000.0, 2_930_000.0),
            "MSFT": (33.0, 11.5, 3_200_000.0, 3_180_000.0),
            "NVDA": (55.0, 37.0, 2_100_000.0, 2_070_000.0),
            "JPM": (13.0, 1.8, 610_000.0, 605_000.0),
            "XOM": (12.0, 2.2, 470_000.0, 466_000.0),
        }
        records: List[DailyBasicRecord] = []
        for instrument in instruments:
            pe_base, pb_base, mv_base, circ_base = base_multipliers[instrument.symbol]
            for idx, bar in enumerate(history[instrument.symbol]):
                pe_ttm = round(max(4.0, pe_base + sin(idx / 19.0) * pe_base * 0.06), 2)
                pb = round(max(0.6, pb_base + sin((idx + 2) / 14.0) * pb_base * 0.05), 2)
                total_mv = round(max(50_000.0, mv_base + idx * 1_100 + sin(idx / 12.0) * 15_000.0), 2)
                circ_mv = round(max(50_000.0, circ_base + idx * 980 + sin(idx / 10.0) * 12_000.0), 2)
                turnover_rate = round(min(15.0, bar.turnover / max(circ_mv * 10_000, 1) * 100), 4)
                records.append(
                    DailyBasicRecord(
                        trade_date=bar.trade_date,
                        symbol=instrument.symbol,
                        turnover_rate=turnover_rate,
                        pe_ttm=pe_ttm,
                        pb=pb,
                        total_mv=total_mv,
                        circ_mv=circ_mv,
                    )
                )
        return records

    def _generate_financial_indicators(
        self,
        instruments: List[InstrumentRecord],
        trade_dates: List[date],
    ) -> List[FinancialIndicatorRecord]:
        base_values = {
            "AAPL": (38.0, 24.0, 44.0, 8.0, 5.0, 32.0),
            "MSFT": (32.0, 15.0, 68.0, 13.0, 11.0, 34.0),
            "NVDA": (44.0, 24.0, 73.0, 32.0, 28.0, 29.0),
            "JPM": (15.0, 1.4, 0.0, 9.0, 6.0, 7.0),
            "XOM": (21.0, 10.0, 31.0, 5.0, 4.0, 18.0),
        }
        quarterly_dates = [trade_dates[0], trade_dates[60], trade_dates[120], trade_dates[180]]
        report_ends = [date(2023, 12, 31), date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30)]
        records: List[FinancialIndicatorRecord] = []
        for instrument in instruments:
            roe_base, roa_base, gpm_base, profit_yoy_base, revenue_yoy_base, ocf_base = base_values[instrument.symbol]
            for idx, ann_date in enumerate(quarterly_dates):
                drift = sin((idx + 1) / 2.7)
                records.append(
                    FinancialIndicatorRecord(
                        symbol=instrument.symbol,
                        ann_date=ann_date,
                        end_date=report_ends[idx],
                        roe=round(max(1.0, roe_base + drift * 2.8), 2),
                        roa=round(max(0.3, roa_base + drift * 1.0), 2),
                        grossprofit_margin=round(max(0.0, gpm_base + drift * 1.8), 2),
                        netprofit_yoy=round(profit_yoy_base + drift * 5.4, 2),
                        revenue_yoy=round(revenue_yoy_base + drift * 4.9, 2),
                        ocf_to_or=round(max(-20.0, ocf_base + drift * 3.0), 2),
                    )
                )
        return records

    def _generate_events(
        self,
        instruments: List[InstrumentRecord],
        trade_dates: List[date],
    ) -> List[DatasetEventRecord]:
        templates = {
            "AAPL": [("dividend", "quarterly dividend update", "positive", 0.66)],
            "MSFT": [("disclosure", "earnings release window", "neutral", 0.42)],
            "NVDA": [("forecast", "AI demand remains strong", "positive", 0.78)],
            "JPM": [("express", "quarterly results released", "neutral", 0.55)],
            "XOM": [("forecast", "commodity sensitivity warning", "negative", 0.68)],
        }
        offsets = [30, 80, 135, 190]
        records: List[DatasetEventRecord] = []
        for instrument in instruments:
            for idx, offset in enumerate(offsets):
                if offset >= len(trade_dates):
                    continue
                for event_type, title, sentiment, score in templates.get(instrument.symbol, []):
                    records.append(
                        DatasetEventRecord(
                            symbol=instrument.symbol,
                            event_date=trade_dates[offset],
                            event_type=event_type,
                            source="sample_us",
                            title=title if idx == 0 else f"{title} #{idx + 1}",
                            sentiment=sentiment,
                            score=score,
                        )
                    )
        return records

    def _generate_benchmark(self, trade_dates: List[date]) -> List[DailyBar]:
        closes = self._series(9.0, 470.0, 0.05, trade_dates)
        bars: List[DailyBar] = []
        for idx, trade_date in enumerate(trade_dates):
            close = closes[idx]
            previous = closes[idx - 1] if idx > 0 else close
            open_price = round((close + previous) / 2, 2)
            bars.append(
                DailyBar(
                    trade_date=trade_date,
                    symbol="SPY",
                    open=open_price,
                    high=round(close * 1.007, 2),
                    low=round(close * 0.993, 2),
                    close=close,
                    volume=8_500_000,
                    turnover=close * 8_500_000,
                )
            )
        return bars
