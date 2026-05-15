from __future__ import annotations

from datetime import date, datetime

from app.providers.base import ImportedDataset
from app.schemas import DatasetEventRecord, DailyBar, DailyBasicRecord, FinancialIndicatorRecord, InstrumentRecord, MarketId, TradeCalendarDay


def build_dataset(*, event_summary: str = "公告摘要", richer_duplicate_event: bool = False) -> ImportedDataset:
    event = DatasetEventRecord(
        symbol="000001.SZ",
        event_date=date(2024, 1, 2),
        event_type="disclosure",
        source="tushare.disclosure_date",
        title="年报预约披露",
        published_at=datetime(2024, 1, 3, 9, 30),
        summary=event_summary,
        sentiment="neutral",
        score=0.5,
        metadata={"source": "primary"},
    )
    events = [event]
    if richer_duplicate_event:
        events.append(
            DatasetEventRecord(
                symbol="000001.SZ",
                event_date=date(2024, 1, 2),
                event_type="disclosure",
                source="tushare.disclosure_date",
                title="年报预约披露",
                published_at=datetime(2024, 1, 3, 10, 0),
                summary="更完整的年报预约披露摘要",
                sentiment="neutral",
                score=0.6,
                metadata={"source": "secondary", "detail": "richer"},
            )
        )

    return ImportedDataset(
        dataset_id="repo_test_dataset",
        market_id=MarketId.A_SHARE,
        name="Repository Test Dataset",
        source_type="tushare",
        benchmark_symbol="000300.SH",
        instruments=[
            InstrumentRecord(
                symbol="000001.SZ",
                name="平安银行",
                industry="银行",
                listed_date=date(1991, 4, 3),
                market="主板",
                delisted_date=date(2024, 1, 5),
                list_status="D",
            )
        ],
        trade_calendar=[
            TradeCalendarDay(trade_date=date(2024, 1, 2), is_open=True),
            TradeCalendarDay(trade_date=date(2024, 1, 3), is_open=True, pretrade_date=date(2024, 1, 2)),
        ],
        daily_bars=[
            DailyBar(date(2024, 1, 2), "000001.SZ", 10.0, 10.2, 9.9, 10.1, 1000, 10100.0, 1.01, False, False, 11.11, 9.09),
            DailyBar(date(2024, 1, 3), "000001.SZ", 10.1, 10.3, 10.0, 10.2, 1200, 12240.0, 1.02, False, True, 11.22, 9.18),
        ],
        daily_basics=[
            DailyBasicRecord(date(2024, 1, 2), "000001.SZ", 1.2, 8.1, 0.9, 100000.0, 80000.0),
            DailyBasicRecord(date(2024, 1, 3), "000001.SZ", 1.3, 8.2, 0.91, 101000.0, 80500.0),
        ],
        financial_indicators=[
            FinancialIndicatorRecord("000001.SZ", date(2024, 1, 2), date(2023, 12, 31), 11.2, 0.9, 31.0, 5.5, 6.5, 12.0),
            FinancialIndicatorRecord("000001.SZ", date(2024, 1, 2), date(2023, 12, 31), 11.2, 0.9, 31.0, 5.5, 6.5, 12.0),
        ],
        events=events,
        index_bars=[
            DailyBar(date(2024, 1, 2), "000300.SH", 3400.0, 3410.0, 3390.0, 3405.0, 1000000, 3405000000.0),
            DailyBar(date(2024, 1, 3), "000300.SH", 3405.0, 3420.0, 3400.0, 3418.0, 1100000, 3759800000.0),
        ],
        notes=["repository test dataset"],
    )


def test_save_and_load_dataset_bundle_roundtrip_for_a_share_import(temp_repository):
    dataset = build_dataset()

    temp_repository.save_imported_dataset(dataset)

    summary = temp_repository.get_dataset_summary(dataset.dataset_id)
    assert summary is not None
    assert summary.symbol_count == 1
    assert summary.start_date == date(2024, 1, 2)
    assert summary.end_date == date(2024, 1, 3)

    bundle = temp_repository.load_dataset_bundle(dataset.dataset_id, start_date=None, end_date=None)
    assert bundle.trade_dates == [date(2024, 1, 2), date(2024, 1, 3)]
    assert len(bundle.price_history["000001.SZ"]) == 2
    assert bundle.price_history["000001.SZ"][1].is_st is True
    assert bundle.price_history["000001.SZ"][0].up_limit == 11.11
    assert bundle.daily_basic_history["000001.SZ"][date(2024, 1, 2)].pe_ttm == 8.1
    assert bundle.financial_history["000001.SZ"][0].roe == 11.2
    assert bundle.instruments["000001.SZ"].list_status == "D"
    assert date(2024, 1, 3) in bundle.event_history["000001.SZ"]
    assert bundle.event_history["000001.SZ"][date(2024, 1, 3)][0].title == "年报预约披露"
    assert len(bundle.benchmark_history) == 2


def test_save_imported_dataset_dedupes_financials_and_prefers_richer_event(temp_repository):
    dataset = build_dataset(richer_duplicate_event=True)

    temp_repository.save_imported_dataset(dataset)

    detail = temp_repository.get_dataset_detail(dataset.dataset_id)
    assert detail is not None
    assert detail.coverage.financial_count == 1
    assert detail.coverage.event_count == 1
    assert detail.coverage.st_bar_count == 1
    assert detail.coverage.limit_price_bar_count == 2
    assert detail.coverage.delisted_symbol_count == 1

    bundle = temp_repository.load_dataset_bundle(dataset.dataset_id, start_date=None, end_date=None)
    event = bundle.event_history["000001.SZ"][date(2024, 1, 3)][0]
    assert event.summary == "更完整的年报预约披露摘要"
    assert event.metadata == {"source": "secondary", "detail": "richer"}


def test_load_imported_dataset_returns_full_roundtrip_shape(temp_repository):
    dataset = build_dataset(richer_duplicate_event=True)
    temp_repository.save_imported_dataset(dataset)

    loaded = temp_repository.load_imported_dataset(dataset.dataset_id)

    assert loaded.dataset_id == dataset.dataset_id
    assert loaded.name == dataset.name
    assert len(loaded.instruments) == 1
    assert loaded.instruments[0].list_status == "D"
    assert len(loaded.trade_calendar) == 2
    assert loaded.trade_calendar[1].pretrade_date == date(2024, 1, 2)
    assert len(loaded.daily_bars) == 2
    assert loaded.daily_bars[1].is_st is True
    assert loaded.daily_bars[0].up_limit == 11.11
    assert len(loaded.financial_indicators) == 1
    assert len(loaded.events) == 1
    assert loaded.events[0].published_at is not None
