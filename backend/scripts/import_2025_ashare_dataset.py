from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import tushare as ts

from app.config import ensure_runtime_dirs, get_settings
from app.providers.base import ImportedDataset
from app.schemas import DailyBar, DailyBasicRecord, InstrumentRecord, MarketId, TradeCalendarDay
from app.services.factory import build_services


def main() -> None:
    settings = get_settings()
    ensure_runtime_dirs(settings)
    services = build_services(settings)
    services.database.initialize()
    pro = ts.pro_api(settings.tushare_token)

    start = date(2025, 1, 1)
    end = date(2025, 12, 31)
    start_s = start.strftime("%Y%m%d")
    end_s = end.strftime("%Y%m%d")

    stock_basic = pro.stock_basic(
        exchange="",
        list_status="L,D,P",
        fields="ts_code,name,industry,list_date,delist_date,market,list_status",
    )
    stock_basic = stock_basic[
        stock_basic["list_date"].notna()
        & (stock_basic["list_date"].astype(str) <= end_s)
    ]
    stock_basic = stock_basic[
        stock_basic["delist_date"].isna()
        | (stock_basic["delist_date"].astype(str) >= start_s)
    ]
    stock_basic = stock_basic.sort_values("ts_code")
    symbol_set = set(stock_basic["ts_code"].astype(str))
    print(f"eligible_symbols={len(symbol_set)}", flush=True)

    instruments = [
        InstrumentRecord(
            symbol=str(row.ts_code),
            name=str(row.name),
            industry=str(row.industry or "未知"),
            listed_date=datetime.strptime(str(row.list_date), "%Y%m%d").date(),
            market=str(row.market or "A股"),
            delisted_date=datetime.strptime(str(row.delist_date), "%Y%m%d").date() if getattr(row, "delist_date", None) else None,
            list_status=str(getattr(row, "list_status", "L") or "L"),
        )
        for row in stock_basic.itertuples(index=False)
    ]

    cal = pro.trade_cal(exchange="", start_date=start_s, end_date=end_s, is_open="1", fields="cal_date,is_open,pretrade_date")
    cal = cal.sort_values("cal_date")
    trade_dates = [str(v) for v in cal["cal_date"].tolist()]
    trade_calendar = [
        TradeCalendarDay(
            trade_date=datetime.strptime(str(row.cal_date), "%Y%m%d").date(),
            is_open=bool(int(row.is_open)),
            pretrade_date=datetime.strptime(str(row.pretrade_date), "%Y%m%d").date() if row.pretrade_date else None,
        )
        for row in cal.itertuples(index=False)
    ]
    print(f"open_days={len(trade_dates)}", flush=True)

    benchmark_df = pro.index_daily(ts_code="000300.SH", start_date=start_s, end_date=end_s).sort_values("trade_date")
    index_bars = [
        DailyBar(
            trade_date=datetime.strptime(str(row.trade_date), "%Y%m%d").date(),
            symbol="000300.SH",
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=int(float(getattr(row, "vol", 0) or 0) * 100),
            turnover=float(getattr(row, "amount", 0) or 0) * 1000,
        )
        for row in benchmark_df.itertuples(index=False)
    ]

    daily_bars: list[DailyBar] = []
    daily_basics: list[DailyBasicRecord] = []

    total_days = len(trade_dates)
    for idx, trade_date in enumerate(trade_dates, start=1):
        day_prices = pro.daily(trade_date=trade_date)
        day_prices = day_prices[day_prices["ts_code"].isin(symbol_set)] if day_prices is not None and not day_prices.empty else day_prices
        day_basic = pro.daily_basic(
            trade_date=trade_date,
            fields="ts_code,trade_date,turnover_rate,pe_ttm,pb,total_mv,circ_mv",
        )
        day_basic = day_basic[day_basic["ts_code"].isin(symbol_set)] if day_basic is not None and not day_basic.empty else day_basic
        day_adj = pro.adj_factor(trade_date=trade_date)
        day_adj = day_adj[day_adj["ts_code"].isin(symbol_set)] if day_adj is not None and not day_adj.empty else day_adj
        day_limit = pro.stk_limit(trade_date=trade_date)
        day_limit = day_limit[day_limit["ts_code"].isin(symbol_set)] if day_limit is not None and not day_limit.empty else day_limit

        basic_map = {
            str(row.ts_code): row
            for row in day_basic.itertuples(index=False)
        } if day_basic is not None and not day_basic.empty else {}
        adj_map = {
            str(row.ts_code): float(getattr(row, "adj_factor", 1.0) or 1.0)
            for row in day_adj.itertuples(index=False)
        } if day_adj is not None and not day_adj.empty else {}
        limit_map = {
            str(row.ts_code): (
                float(getattr(row, "up_limit", 0) or 0) or None,
                float(getattr(row, "down_limit", 0) or 0) or None,
            )
            for row in day_limit.itertuples(index=False)
        } if day_limit is not None and not day_limit.empty else {}

        if day_prices is not None and not day_prices.empty:
            for row in day_prices.itertuples(index=False):
                symbol = str(row.ts_code)
                basic_row = basic_map.get(symbol)
                up_limit, down_limit = limit_map.get(symbol, (None, None))
                daily_bars.append(
                    DailyBar(
                        trade_date=datetime.strptime(trade_date, "%Y%m%d").date(),
                        symbol=symbol,
                        open=float(row.open),
                        high=float(row.high),
                        low=float(row.low),
                        close=float(row.close),
                        volume=int(float(row.vol) * 100),
                        turnover=float(row.amount) * 1000,
                        adj_factor=adj_map.get(symbol, 1.0),
                        is_suspended=False,
                        is_st=False,
                        up_limit=up_limit,
                        down_limit=down_limit,
                    )
                )
                daily_basics.append(
                    DailyBasicRecord(
                        trade_date=datetime.strptime(trade_date, "%Y%m%d").date(),
                        symbol=symbol,
                        turnover_rate=float(getattr(basic_row, "turnover_rate", 0) or 0),
                        pe_ttm=float(getattr(basic_row, "pe_ttm", 0) or 0),
                        pb=float(getattr(basic_row, "pb", 0) or 0),
                        total_mv=float(getattr(basic_row, "total_mv", 0) or 0),
                        circ_mv=float(getattr(basic_row, "circ_mv", 0) or 0),
                    )
                )
        if idx % 20 == 0 or idx == total_days:
            print(f"progress_days={idx}/{total_days} bars={len(daily_bars)}", flush=True)

    dataset = ImportedDataset(
        dataset_id=f"tushare_2025_a_share_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        market_id=MarketId.A_SHARE,
        name="2025A股",
        source_type="tushare",
        benchmark_symbol="000300.SH",
        instruments=instruments,
        trade_calendar=trade_calendar,
        daily_bars=daily_bars,
        daily_basics=daily_basics,
        financial_indicators=[],
        events=[],
        index_bars=index_bars,
        notes=[
            "2025 全年 A 股 Tushare 数据集。",
            "按交易日批量抓取全市场日线、daily_basic、复权因子与涨跌停价。",
            "本数据集用于进入下一步策略规划；financial_indicators、结构化事件与全量 ST 历史暂未批量补齐。",
        ],
    )
    response = services.import_service._persist_import(dataset)
    print(response.model_dump_json(indent=2, exclude_none=True), flush=True)


if __name__ == '__main__':
    main()
