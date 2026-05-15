from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..schemas import (
    DatasetEventRecord,
    DailyBar,
    DailyBasicRecord,
    FinancialIndicatorRecord,
    InstrumentRecord,
    MarketId,
    TradeCalendarDay,
)


@dataclass(frozen=True)
class ImportedDataset:
    dataset_id: str
    market_id: MarketId
    name: str
    source_type: str
    benchmark_symbol: str
    instruments: List[InstrumentRecord]
    trade_calendar: List[TradeCalendarDay]
    daily_bars: List[DailyBar]
    daily_basics: List[DailyBasicRecord]
    financial_indicators: List[FinancialIndicatorRecord]
    events: List[DatasetEventRecord]
    index_bars: List[DailyBar]
    notes: List[str]
