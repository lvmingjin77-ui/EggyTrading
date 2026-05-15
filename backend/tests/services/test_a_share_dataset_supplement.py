from __future__ import annotations

from datetime import date

import pandas as pd

from app.providers.base import ImportedDataset
from app.schemas import DailyBar, DailyBasicRecord, InstrumentRecord, MarketId, TradeCalendarDay
from app.services.a_share_dataset_supplement import apply_a_share_dataset_supplements


def build_base_dataset() -> ImportedDataset:
    return ImportedDataset(
        dataset_id="supplement_test_dataset",
        market_id=MarketId.A_SHARE,
        name="supplement-test",
        source_type="tushare",
        benchmark_symbol="000300.SH",
        instruments=[
            InstrumentRecord("000001.SZ", "平安银行", "银行", date(1991, 4, 3), "主板", list_status="L"),
            InstrumentRecord("600000.SH", "浦发银行", "银行", date(1999, 11, 10), "主板", list_status="L"),
        ],
        trade_calendar=[
            TradeCalendarDay(date(2025, 1, 2), True),
            TradeCalendarDay(date(2025, 1, 3), True, pretrade_date=date(2025, 1, 2)),
        ],
        daily_bars=[
            DailyBar(date(2025, 1, 2), "000001.SZ", 10.0, 10.2, 9.9, 10.1, 1000, 10100.0),
            DailyBar(date(2025, 1, 3), "000001.SZ", 10.1, 10.2, 10.0, 10.15, 900, 9135.0),
            DailyBar(date(2025, 1, 2), "600000.SH", 8.0, 8.1, 7.9, 8.05, 1200, 9660.0),
        ],
        daily_basics=[
            DailyBasicRecord(date(2025, 1, 2), "000001.SZ", 1.0, 8.0, 0.9, 100000.0, 80000.0),
            DailyBasicRecord(date(2025, 1, 3), "000001.SZ", 1.1, 8.1, 0.91, 101000.0, 80500.0),
            DailyBasicRecord(date(2025, 1, 2), "600000.SH", 0.8, 6.0, 0.7, 90000.0, 70000.0),
        ],
        financial_indicators=[],
        events=[],
        index_bars=[DailyBar(date(2025, 1, 2), "000300.SH", 3400.0, 3410.0, 3390.0, 3405.0, 1000000, 3405000000.0)],
        notes=["base dataset"],
    )


def test_apply_a_share_dataset_supplements_adds_financials_events_and_st_history():
    dataset = build_base_dataset()
    financial_frames = {
        "000001.SZ": pd.DataFrame([
            {"ann_date": "20250321", "end_date": "20241231", "roe": 8.1, "roa": 0.9, "grossprofit_margin": 30.0, "netprofit_yoy": 4.2, "or_yoy": 5.3, "ocf_to_or": 2.4}
        ]),
        "600000.SH": pd.DataFrame(),
    }
    dividend_df = pd.DataFrame([
        {"ts_code": "000001.SZ", "ann_date": "20250321", "cash_div_tax": 0.36, "stk_div": 0.0}
    ])
    disclosure_df = pd.DataFrame([
        {"ts_code": "600000.SH", "ann_date": "20250101", "end_date": "20241231", "pre_date": "20250328", "actual_date": "20250328"}
    ])
    express_df = pd.DataFrame([
        {"ts_code": "000001.SZ", "ann_date": "20251025", "end_date": "20250930", "diluted_roe": 9.6, "perf_summary": "业绩快报"}
    ])
    forecast_frames = {
        "000001.SZ": pd.DataFrame([
            {"ann_date": "20250715", "type": "预增", "summary": "业绩预增"}
        ]),
        "600000.SH": pd.DataFrame(),
    }
    suspend_df = pd.DataFrame([
        {"ts_code": "600000.SH", "trade_date": "20250102", "suspend_type": "S"}
    ])
    namechange_df = pd.DataFrame([
        {"ts_code": "000001.SZ", "name": "ST平安银行", "start_date": "20250103", "end_date": "20250110", "ann_date": "20250102", "change_reason": "ST"}
    ])

    supplemented = apply_a_share_dataset_supplements(
        dataset,
        financial_frames=financial_frames,
        dividend_df=dividend_df,
        disclosure_df=disclosure_df,
        express_df=express_df,
        forecast_frames=forecast_frames,
        suspend_df=suspend_df,
        namechange_df=namechange_df,
    )

    assert len(supplemented.financial_indicators) == 1
    assert supplemented.daily_bars[1].is_st is True
    assert supplemented.daily_bars[2].is_suspended is True
    event_types = {event.event_type for event in supplemented.events}
    assert {"dividend", "disclosure", "forecast", "express", "suspension"}.issubset(event_types)
    assert any("补齐财务指标 1 条" in note for note in supplemented.notes)
    assert any("补齐结构化事件 5 条" in note for note in supplemented.notes)
