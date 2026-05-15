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


class SampleProvider:
    dataset_id = "sample_a_share_v1"

    def build_dataset(self) -> ImportedDataset:
        instruments = [
            InstrumentRecord("600519.SH", "贵州茅台", "白酒", date(2001, 8, 27), "主板"),
            InstrumentRecord("000333.SZ", "美的集团", "家电", date(2013, 9, 18), "主板"),
            InstrumentRecord("300750.SZ", "宁德时代", "新能源", date(2018, 6, 11), "创业板"),
            InstrumentRecord("600036.SH", "招商银行", "银行", date(2002, 4, 9), "主板"),
            InstrumentRecord("600276.SH", "恒瑞医药", "医药", date(2000, 10, 18), "主板"),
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
            market_id=MarketId.A_SHARE,
            name="A股日频样例数据集",
            source_type="sample",
            benchmark_symbol="000300.SH",
            instruments=instruments,
            trade_calendar=calendar,
            daily_bars=daily_bars,
            daily_basics=daily_basics,
            financial_indicators=financial_indicators,
            events=events,
            index_bars=index_bars,
            notes=[
                "内置样例数据已扩展到第八阶段，包含 daily_basic、财务指标、停复牌与结构化事件数据。",
                "样例数据是确定性生成的，适合开发联调，不代表真实市场表现。",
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
            cyclical = sin((idx + seed) / 9.0) * base * 0.06
            trend = slope * idx
            shock = sin((idx + seed) / 3.7) * base * 0.01
            values.append(round(max(8.0, base + cyclical + trend + shock), 2))
        return values

    def _generate_prices(
        self,
        instruments: List[InstrumentRecord],
        trade_dates: List[date],
    ) -> Dict[str, List[DailyBar]]:
        configs = {
            "600519.SH": (2.0, 1680.0, 0.45),
            "000333.SZ": (5.5, 58.0, 0.04),
            "300750.SZ": (8.1, 182.0, 0.08),
            "600036.SH": (3.2, 32.0, 0.01),
            "600276.SH": (6.7, 42.0, -0.01),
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
                high = round(max(open_price, close) * 1.012, 2)
                low = round(min(open_price, close) * 0.988, 2)
                volume = int(600_000 + idx * 1_700 + seed * 11_000)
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
                        is_suspended=instrument.symbol == "600276.SH" and idx in {77, 78, 79},
                        is_st=instrument.symbol == "600036.SH" and idx in {140, 141},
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
            "600519.SH": (24.0, 9.2, 2_100_000.0, 1_800_000.0),
            "000333.SZ": (13.0, 3.1, 420_000.0, 360_000.0),
            "300750.SZ": (21.0, 5.8, 860_000.0, 720_000.0),
            "600036.SH": (7.2, 0.95, 970_000.0, 760_000.0),
            "600276.SH": (31.0, 6.0, 320_000.0, 280_000.0),
        }
        records: List[DailyBasicRecord] = []
        for instrument in instruments:
            pe_base, pb_base, mv_base, circ_base = base_multipliers[instrument.symbol]
            for idx, bar in enumerate(history[instrument.symbol]):
                pe_ttm = round(max(4.0, pe_base + sin(idx / 17.0) * pe_base * 0.08), 2)
                pb = round(max(0.6, pb_base + sin((idx + 3) / 13.0) * pb_base * 0.05), 2)
                total_mv = round(max(50_000.0, mv_base + idx * 520 + sin(idx / 11.0) * 8_000.0), 2)
                circ_mv = round(max(30_000.0, circ_base + idx * 460 + sin(idx / 9.0) * 6_500.0), 2)
                turnover_rate = round(min(12.0, bar.turnover / max(circ_mv * 10_000, 1) * 100), 4)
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

    def _generate_benchmark(self, trade_dates: List[date]) -> List[DailyBar]:
        closes = self._series(10.0, 3400.0, 0.35, trade_dates)
        bars: List[DailyBar] = []
        for idx, trade_date in enumerate(trade_dates):
            close = closes[idx]
            previous = closes[idx - 1] if idx > 0 else close
            open_price = round((close + previous) / 2, 2)
            bars.append(
                DailyBar(
                    trade_date=trade_date,
                    symbol="000300.SH",
                    open=open_price,
                    high=round(close * 1.006, 2),
                    low=round(close * 0.994, 2),
                    close=close,
                    volume=3_000_000,
                    turnover=close * 3_000_000,
                )
            )
        return bars

    def _generate_financial_indicators(
        self,
        instruments: List[InstrumentRecord],
        trade_dates: List[date],
    ) -> List[FinancialIndicatorRecord]:
        base_values = {
            "600519.SH": (31.0, 17.0, 91.0, 18.0, 15.0, 21.0),
            "000333.SZ": (24.0, 11.0, 26.0, 12.0, 10.0, 14.0),
            "300750.SZ": (18.0, 8.2, 24.0, 28.0, 22.0, 9.0),
            "600036.SH": (15.0, 1.2, 0.0, 7.0, 5.0, 4.0),
            "600276.SH": (13.0, 7.0, 82.0, -5.0, -3.0, 10.0),
        }
        quarterly_dates = [trade_dates[0], trade_dates[60], trade_dates[120], trade_dates[180]]
        report_ends = [date(2023, 12, 31), date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30)]
        records: List[FinancialIndicatorRecord] = []
        for instrument in instruments:
            roe_base, roa_base, gpm_base, profit_yoy_base, revenue_yoy_base, ocf_base = base_values[instrument.symbol]
            for idx, ann_date in enumerate(quarterly_dates):
                drift = sin((idx + 1) / 2.3)
                records.append(
                    FinancialIndicatorRecord(
                        symbol=instrument.symbol,
                        ann_date=ann_date,
                        end_date=report_ends[idx],
                        roe=round(max(1.0, roe_base + drift * 2.4), 2),
                        roa=round(max(0.3, roa_base + drift * 0.9), 2),
                        grossprofit_margin=round(max(0.0, gpm_base + drift * 2.0), 2),
                        netprofit_yoy=round(profit_yoy_base + drift * 5.0, 2),
                        revenue_yoy=round(revenue_yoy_base + drift * 4.5, 2),
                        ocf_to_or=round(max(-20.0, ocf_base + drift * 3.2), 2),
                    )
                )
        return records

    def _generate_events(
        self,
        instruments: List[InstrumentRecord],
        trade_dates: List[date],
    ) -> List[DatasetEventRecord]:
        records: List[DatasetEventRecord] = []
        event_templates = {
            "600519.SH": [("dividend", "现金分红预案", "positive", 0.72), ("forecast", "业绩预增", "positive", 0.76)],
            "000333.SZ": [("disclosure", "披露计划更新", "neutral", 0.45), ("forecast", "利润稳健增长", "positive", 0.68)],
            "300750.SZ": [("forecast", "高景气延续", "positive", 0.74), ("express", "业绩快报偏强", "positive", 0.66)],
            "600036.SH": [("disclosure", "年报披露窗口", "neutral", 0.42)],
            "600276.SH": [("forecast", "盈利承压提示", "negative", 0.71), ("suspension", "临时停牌", "negative", 0.55)],
        }
        offsets = [18, 62, 116, 168]
        for instrument in instruments:
            templates = event_templates.get(instrument.symbol, [])
            for idx, offset in enumerate(offsets):
                if offset >= len(trade_dates):
                    continue
                for event_type, title, sentiment, score in templates[:2]:
                    records.append(
                        DatasetEventRecord(
                            symbol=instrument.symbol,
                            event_date=trade_dates[offset],
                            event_type=event_type,
                            source="sample",
                            title=title if idx == 0 else f"{title}#{idx + 1}",
                            sentiment=sentiment,
                            score=score,
                        )
                    )
        return records
