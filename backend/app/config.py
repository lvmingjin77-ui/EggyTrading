from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
ENV_PATH = BACKEND_DIR / ".env"

load_dotenv(ENV_PATH)


@dataclass(frozen=True)
class Settings:
    root_dir: Path
    backend_dir: Path
    data_dir: Path
    database_path: Path
    local_research_cache_dir: Path | None
    tushare_token: str | None
    tushare_base_url: str | None
    alpaca_api_key: str | None
    alpaca_secret_key: str | None
    alpaca_data_base_url: str
    alpaca_trading_base_url: str
    alpaca_data_feed: str
    sec_user_agent: str
    fmp_api_key: str | None
    fmp_base_url: str
    finnhub_api_key: str | None
    finnhub_base_url: str
    eodhd_api_key: str | None
    eodhd_base_url: str
    sec_api_io_api_key: str | None
    sec_api_io_base_url: str
    fred_api_key: str | None
    fred_base_url: str
    deepseek_api_key: str | None
    deepseek_base_url: str
    deepseek_model: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = BACKEND_DIR / "data"
    local_cache_dir_raw = os.getenv("LOCAL_RESEARCH_CACHE_DIR")
    default_local_cache_dir = Path("/Users/susu/Desktop/NIPS2026/code/hetero_trade_mas/data/cache")
    local_research_cache_dir = (
        Path(local_cache_dir_raw)
        if local_cache_dir_raw
        else default_local_cache_dir if default_local_cache_dir.exists() else None
    )
    return Settings(
        root_dir=ROOT_DIR,
        backend_dir=BACKEND_DIR,
        data_dir=data_dir,
        database_path=data_dir / "eggy_quant.db",
        local_research_cache_dir=local_research_cache_dir,
        tushare_token=os.getenv("TUSHARE_TOKEN"),
        tushare_base_url=os.getenv("TUSHARE_BASE_URL") or None,
        alpaca_api_key=os.getenv("ALPACA_API_KEY"),
        alpaca_secret_key=os.getenv("ALPACA_SECRET_KEY"),
        alpaca_data_base_url=os.getenv(
            "ALPACA_DATA_BASE_URL",
            "https://data.alpaca.markets/v2",
        ),
        alpaca_trading_base_url=os.getenv(
            "ALPACA_TRADING_BASE_URL",
            "https://paper-api.alpaca.markets",
        ),
        alpaca_data_feed=os.getenv("ALPACA_DATA_FEED", "iex"),
        sec_user_agent=os.getenv("SEC_USER_AGENT", "EggyQuantResearch/0.1 research@local.invalid"),
        fmp_api_key=os.getenv("FMP_API_KEY"),
        fmp_base_url=os.getenv("FMP_BASE_URL", "https://financialmodelingprep.com/stable"),
        finnhub_api_key=os.getenv("FINNHUB_API_KEY"),
        finnhub_base_url=os.getenv("FINNHUB_BASE_URL", "https://finnhub.io/api/v1"),
        eodhd_api_key=os.getenv("EODHD_API_KEY"),
        eodhd_base_url=os.getenv("EODHD_BASE_URL", "https://eodhd.com/api"),
        sec_api_io_api_key=os.getenv("SEC_API_IO_API_KEY"),
        sec_api_io_base_url=os.getenv("SEC_API_IO_BASE_URL", "https://api.sec-api.io"),
        fred_api_key=os.getenv("FRED_API_KEY"),
        fred_base_url=os.getenv("FRED_BASE_URL", "https://api.stlouisfed.org/fred"),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY"),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    )


def ensure_runtime_dirs(settings: Settings) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
