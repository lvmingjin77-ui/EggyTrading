from __future__ import annotations

from datetime import date, timedelta
import time

import pandas as pd
import tushare as ts

from app.config import ensure_runtime_dirs, get_settings
from app.services.a_share_dataset_supplement import apply_a_share_dataset_supplements
from app.services.factory import build_services

DATASET_ID = "tushare_2025_a_share_20260425_160455"
START_DATE = date(2025, 1, 2)
END_DATE = date(2025, 12, 31)
NAMECHANGE_START = date(2010, 1, 1)


def iter_dates(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    settings = get_settings()
    ensure_runtime_dirs(settings)
    services = build_services(settings)
    services.database.initialize()
    dataset = services.market_data_repository.load_imported_dataset(DATASET_ID)
    pro = ts.pro_api(settings.tushare_token)
    symbols = sorted({instrument.symbol for instrument in dataset.instruments})
    print(f"symbols={len(symbols)}", flush=True)

    print("fetching market-wide frames", flush=True)
    disclosure_df = pro.disclosure_date(
        start_date=START_DATE.strftime("%Y%m%d"),
        end_date=END_DATE.strftime("%Y%m%d"),
    )
    express_df = pro.express(
        start_date=START_DATE.strftime("%Y%m%d"),
        end_date=END_DATE.strftime("%Y%m%d"),
    )
    suspend_df = pro.suspend_d(
        start_date=START_DATE.strftime("%Y%m%d"),
        end_date=END_DATE.strftime("%Y%m%d"),
    )
    namechange_df = pro.namechange(
        start_date=NAMECHANGE_START.strftime("%Y%m%d"),
        end_date=END_DATE.strftime("%Y%m%d"),
    )

    print("fetching daily-announcement market event frames", flush=True)
    dividend_frames: list[pd.DataFrame] = []
    forecast_frames: dict[str, pd.DataFrame] = {}
    forecast_rows: list[pd.DataFrame] = []
    all_dates = list(iter_dates(START_DATE, END_DATE))
    for idx, current_date in enumerate(all_dates, start=1):
        current = current_date.strftime("%Y%m%d")
        dividend_day = pro.dividend(ann_date=current)
        if dividend_day is not None and not dividend_day.empty:
            dividend_frames.append(dividend_day)
        try:
            forecast_day = pro.forecast(ann_date=current)
        except Exception:
            forecast_day = pd.DataFrame()
        if forecast_day is not None and not forecast_day.empty:
            forecast_rows.append(forecast_day)
        if idx % 30 == 0 or idx == len(all_dates):
            print(f"event_days={idx}/{len(all_dates)} dividends={sum(len(f) for f in dividend_frames)} forecasts={sum(len(f) for f in forecast_rows)}", flush=True)

    forecast_market_df = concat_frames(forecast_rows)
    if forecast_market_df is not None and not forecast_market_df.empty:
        for symbol, frame in forecast_market_df.groupby("ts_code"):
            forecast_frames[str(symbol)] = frame.reset_index(drop=True)

    print("fetching per-symbol financial frames", flush=True)
    financial_frames: dict[str, pd.DataFrame] = {}
    financial_start = date(2024, 1, 1).strftime("%Y%m%d")
    financial_end = END_DATE.strftime("%Y%m%d")
    financial_batch_size = 180
    for idx, symbol in enumerate(symbols, start=1):
        frame = pro.fina_indicator(
            ts_code=symbol,
            start_date=financial_start,
            end_date=financial_end,
            fields="ts_code,ann_date,end_date,roe,roa,grossprofit_margin,netprofit_yoy,or_yoy,ocf_to_or",
        )
        financial_frames[symbol] = frame if frame is not None else pd.DataFrame()
        if idx % financial_batch_size == 0 and idx < len(symbols):
            populated = sum(1 for item in financial_frames.values() if item is not None and not item.empty)
            print(f"financial_symbols={idx}/{len(symbols)} populated={populated} sleeping=60s", flush=True)
            time.sleep(60)
        elif idx % 250 == 0 or idx == len(symbols):
            populated = sum(1 for item in financial_frames.values() if item is not None and not item.empty)
            print(f"financial_symbols={idx}/{len(symbols)} populated={populated}", flush=True)

    supplemented = apply_a_share_dataset_supplements(
        dataset,
        financial_frames=financial_frames,
        dividend_df=concat_frames(dividend_frames),
        disclosure_df=disclosure_df,
        express_df=express_df,
        forecast_frames=forecast_frames,
        suspend_df=suspend_df,
        namechange_df=namechange_df,
    )
    services.market_data_repository.save_imported_dataset(supplemented)
    detail = services.market_data_repository.get_dataset_detail(DATASET_ID)
    print(detail.model_dump_json(indent=2, exclude_none=True), flush=True)


if __name__ == "__main__":
    main()
