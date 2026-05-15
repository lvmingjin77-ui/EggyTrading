from __future__ import annotations

from datetime import date
import time

import pandas as pd
import tushare as ts

from app.config import ensure_runtime_dirs, get_settings
from app.schemas import FinancialIndicatorRecord
from app.services.factory import build_services

DATASET_ID = "tushare_2025_a_share_20260425_160455"
FINANCIAL_START = date(2024, 1, 1)
FINANCIAL_END = date(2025, 12, 31)
BATCH_SIZE = 180


def main() -> None:
    settings = get_settings()
    ensure_runtime_dirs(settings)
    services = build_services(settings)
    services.database.initialize()
    dataset = services.market_data_repository.load_imported_dataset(DATASET_ID)
    pro = ts.pro_api(settings.tushare_token)
    symbols = sorted({instrument.symbol for instrument in dataset.instruments})
    print(f"financial_symbols_total={len(symbols)}", flush=True)

    records: list[FinancialIndicatorRecord] = []
    start_s = FINANCIAL_START.strftime("%Y%m%d")
    end_s = FINANCIAL_END.strftime("%Y%m%d")
    for idx, symbol in enumerate(symbols, start=1):
        frame = pro.fina_indicator(
            ts_code=symbol,
            start_date=start_s,
            end_date=end_s,
            fields="ts_code,ann_date,end_date,roe,roa,grossprofit_margin,netprofit_yoy,or_yoy,ocf_to_or",
        )
        if frame is not None and not frame.empty:
            for item in frame.sort_values("ann_date").itertuples(index=False):
                if not getattr(item, "ann_date", None) or not getattr(item, "end_date", None):
                    continue
                records.append(
                    FinancialIndicatorRecord(
                        symbol=symbol,
                        ann_date=date.fromisoformat(f"{str(item.ann_date)[:4]}-{str(item.ann_date)[4:6]}-{str(item.ann_date)[6:8]}"),
                        end_date=date.fromisoformat(f"{str(item.end_date)[:4]}-{str(item.end_date)[4:6]}-{str(item.end_date)[6:8]}"),
                        roe=float(getattr(item, "roe", 0) or 0),
                        roa=float(getattr(item, "roa", 0) or 0),
                        grossprofit_margin=float(getattr(item, "grossprofit_margin", 0) or 0),
                        netprofit_yoy=float(getattr(item, "netprofit_yoy", 0) or 0),
                        revenue_yoy=float(getattr(item, "or_yoy", 0) or 0),
                        ocf_to_or=float(getattr(item, "ocf_to_or", 0) or 0),
                    )
                )
        if idx % BATCH_SIZE == 0 and idx < len(symbols):
            print(f"financial_symbols={idx}/{len(symbols)} records={len(records)} sleeping=60s", flush=True)
            time.sleep(60)
        elif idx % 250 == 0 or idx == len(symbols):
            print(f"financial_symbols={idx}/{len(symbols)} records={len(records)}", flush=True)

    supplemented = dataset.__class__(
        dataset_id=dataset.dataset_id,
        market_id=dataset.market_id,
        name=dataset.name,
        source_type=dataset.source_type,
        benchmark_symbol=dataset.benchmark_symbol,
        instruments=dataset.instruments,
        trade_calendar=dataset.trade_calendar,
        daily_bars=dataset.daily_bars,
        daily_basics=dataset.daily_basics,
        financial_indicators=records,
        events=dataset.events,
        index_bars=dataset.index_bars,
        notes=[
            *(note for note in dataset.notes if not note.startswith("补齐财务指标 ")),
            f"补齐财务指标 {len(records)} 条。",
        ],
    )
    services.market_data_repository.save_imported_dataset(supplemented)
    detail = services.market_data_repository.get_dataset_detail(DATASET_ID)
    print(detail.model_dump_json(indent=2, exclude_none=True), flush=True)


if __name__ == "__main__":
    main()
