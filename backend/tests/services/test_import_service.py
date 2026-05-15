from __future__ import annotations

from datetime import date

from app.providers.base import ImportedDataset
from app.schemas import DailyBar, DailyBasicRecord, FinancialIndicatorRecord, InstrumentRecord, MarketId, TradeCalendarDay
from app.services.import_service import ImportService


class StubTushareProvider:
    def fetch_dataset(self, request):
        return ImportedDataset(
            dataset_id="service_test_dataset",
            market_id=MarketId.A_SHARE,
            name="Service Test Dataset",
            source_type="tushare",
            benchmark_symbol="000300.SH",
            instruments=[InstrumentRecord("000001.SZ", "平安银行", "银行", date(1991, 4, 3), "主板", list_status="L")],
            trade_calendar=[TradeCalendarDay(date(2024, 1, 2), True)],
            daily_bars=[DailyBar(date(2024, 1, 2), "000001.SZ", 10.0, 10.2, 9.9, 10.1, 1000, 10100.0, 1.0, False, False, 11.11, 9.09)],
            daily_basics=[DailyBasicRecord(date(2024, 1, 2), "000001.SZ", 1.2, 8.1, 0.9, 100000.0, 80000.0)],
            financial_indicators=[FinancialIndicatorRecord("000001.SZ", date(2024, 1, 2), date(2023, 12, 31), 11.2, 0.9, 31.0, 5.5, 6.5, 12.0)],
            events=[],
            index_bars=[DailyBar(date(2024, 1, 2), "000300.SH", 3400.0, 3410.0, 3390.0, 3405.0, 1000000, 3405000000.0)],
            notes=["service test dataset"],
        )


class UnusedProvider:
    def fetch_dataset(self, request):  # pragma: no cover - should never be called in this test
        raise AssertionError("unused provider was called")


def test_import_from_tushare_returns_repository_summary_from_saved_dataset(temp_repository, import_request):
    service = ImportService(
        temp_repository,
        StubTushareProvider(),
        UnusedProvider(),
        UnusedProvider(),
        UnusedProvider(),
        UnusedProvider(),
    )

    response = service.import_from_tushare(import_request)

    assert response.dataset_id == "service_test_dataset"
    assert response.market_id == MarketId.A_SHARE
    assert response.name == "Service Test Dataset"
    assert response.imported_symbols == 1
    assert response.start_date == date(2024, 1, 2)
    assert response.end_date == date(2024, 1, 2)
    assert response.profile.symbol_count == 1
    assert response.profile.bar_count == 1
    assert response.profile.financial_count == 1
    assert response.profile.event_count == 0
    assert response.profile.limit_bar_count == 1
    assert response.profile.st_bar_count == 0
    assert response.profile.delisted_symbol_count == 0
