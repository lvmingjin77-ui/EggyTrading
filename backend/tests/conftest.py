from __future__ import annotations

from pathlib import Path
import sys

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.database import Database
from app.repositories.market_data import MarketDataRepository
from app.schemas import DataImportRequest


@pytest.fixture
def temp_repository(tmp_path: Path) -> MarketDataRepository:
    database = Database(tmp_path / "test.db")
    database.initialize()
    return MarketDataRepository(database)


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        root_dir=tmp_path,
        backend_dir=tmp_path,
        data_dir=data_dir,
        database_path=data_dir / "eggy_quant.db",
        local_research_cache_dir=None,
        tushare_token="test-token",
        tushare_base_url=None,
        alpaca_api_key=None,
        alpaca_secret_key=None,
        alpaca_data_base_url="https://example.com/data",
        alpaca_trading_base_url="https://example.com/trading",
        alpaca_data_feed="iex",
        sec_user_agent="test-agent",
        fmp_api_key=None,
        fmp_base_url="https://example.com/fmp",
        finnhub_api_key=None,
        finnhub_base_url="https://example.com/finnhub",
        eodhd_api_key=None,
        eodhd_base_url="https://example.com/eodhd",
        sec_api_io_api_key=None,
        sec_api_io_base_url="https://example.com/sec-api",
        fred_api_key=None,
        fred_base_url="https://example.com/fred",
        deepseek_api_key=None,
        deepseek_base_url="https://example.com/deepseek",
        deepseek_model="deepseek-chat",
    )


@pytest.fixture
def import_request() -> DataImportRequest:
    return DataImportRequest(
        name="Test A-share Import",
        start_date="2024-01-02",
        end_date="2024-01-03",
        symbols=["000001.SZ"],
        benchmark_symbol="000300.SH",
        symbol_limit=5,
    )
