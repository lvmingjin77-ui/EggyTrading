from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Dict

from ..providers.base import ImportedDataset
from ..schemas import DatasetEventRecord, DailyBar, FinancialIndicatorRecord


def apply_a_share_dataset_supplements(
    dataset: ImportedDataset,
    *,
    financial_frames: Dict[str, object],
    dividend_df,
    disclosure_df,
    express_df,
    forecast_frames: Dict[str, object],
    suspend_df,
    namechange_df,
) -> ImportedDataset:
    financial_indicators = _build_financial_indicators(financial_frames)
    events = []
    events.extend(_build_dividend_events(dividend_df))
    events.extend(_build_disclosure_events(disclosure_df))
    events.extend(_build_express_events(express_df))
    events.extend(_build_forecast_events(forecast_frames))
    events.extend(_build_suspension_events(suspend_df))
    daily_bars = _apply_bar_flags(dataset.daily_bars, suspend_df=suspend_df, namechange_df=namechange_df)

    return ImportedDataset(
        dataset_id=dataset.dataset_id,
        market_id=dataset.market_id,
        name=dataset.name,
        source_type=dataset.source_type,
        benchmark_symbol=dataset.benchmark_symbol,
        instruments=dataset.instruments,
        trade_calendar=dataset.trade_calendar,
        daily_bars=daily_bars,
        daily_basics=dataset.daily_basics,
        financial_indicators=financial_indicators,
        events=events,
        index_bars=dataset.index_bars,
        notes=[
            *dataset.notes,
            f"补齐财务指标 {len(financial_indicators)} 条。",
            f"补齐结构化事件 {len(events)} 条。",
        ],
    )


def _build_financial_indicators(financial_frames: Dict[str, object]) -> list[FinancialIndicatorRecord]:
    records: list[FinancialIndicatorRecord] = []
    for symbol, frame in financial_frames.items():
        if frame is None or frame.empty:
            continue
        for item in frame.sort_values("ann_date").itertuples(index=False):
            if not getattr(item, "ann_date", None) or not getattr(item, "end_date", None):
                continue
            records.append(
                FinancialIndicatorRecord(
                    symbol=symbol,
                    ann_date=datetime.strptime(str(item.ann_date), "%Y%m%d").date(),
                    end_date=datetime.strptime(str(item.end_date), "%Y%m%d").date(),
                    roe=float(getattr(item, "roe", 0) or 0),
                    roa=float(getattr(item, "roa", 0) or 0),
                    grossprofit_margin=float(getattr(item, "grossprofit_margin", 0) or 0),
                    netprofit_yoy=float(getattr(item, "netprofit_yoy", 0) or 0),
                    revenue_yoy=float(getattr(item, "or_yoy", 0) or 0),
                    ocf_to_or=float(getattr(item, "ocf_to_or", 0) or 0),
                )
            )
    return records


def _build_dividend_events(dividend_df) -> list[DatasetEventRecord]:
    if dividend_df is None or dividend_df.empty:
        return []
    events = []
    for item in dividend_df.itertuples(index=False):
        event_date = getattr(item, "ann_date", None) or getattr(item, "ex_date", None)
        if not event_date:
            continue
        cash_div = float(getattr(item, "cash_div_tax", 0) or 0)
        stk_div = float(getattr(item, "stk_div", 0) or 0)
        if cash_div <= 0 and stk_div <= 0:
            continue
        events.append(
            DatasetEventRecord(
                symbol=str(item.ts_code),
                event_date=datetime.strptime(str(event_date), "%Y%m%d").date(),
                event_type="dividend",
                source="tushare.dividend",
                title="现金分红" if cash_div > 0 else "送转方案",
                sentiment="positive",
                score=0.58,
                value=cash_div or stk_div,
            )
        )
    return events


def _build_disclosure_events(disclosure_df) -> list[DatasetEventRecord]:
    if disclosure_df is None or disclosure_df.empty:
        return []
    events = []
    for item in disclosure_df.itertuples(index=False):
        event_date = getattr(item, "actual_date", None) or getattr(item, "pre_date", None)
        if not event_date:
            continue
        events.append(
            DatasetEventRecord(
                symbol=str(item.ts_code),
                event_date=datetime.strptime(str(event_date), "%Y%m%d").date(),
                event_type="disclosure",
                source="tushare.disclosure_date",
                title="财报披露计划",
                sentiment="neutral",
                score=0.42,
            )
        )
    return events


def _build_express_events(express_df) -> list[DatasetEventRecord]:
    if express_df is None or express_df.empty:
        return []
    events = []
    for item in express_df.itertuples(index=False):
        event_date = getattr(item, "ann_date", None)
        if not event_date:
            continue
        roe = float(getattr(item, "diluted_roe", 0) or 0)
        events.append(
            DatasetEventRecord(
                symbol=str(item.ts_code),
                event_date=datetime.strptime(str(event_date), "%Y%m%d").date(),
                event_type="express",
                source="tushare.express",
                title=str(getattr(item, "perf_summary", "") or "业绩快报"),
                sentiment="positive" if roe >= 8 else "neutral",
                score=0.64 if roe >= 8 else 0.48,
                value=roe if roe else None,
            )
        )
    return events


def _build_forecast_events(forecast_frames: Dict[str, object]) -> list[DatasetEventRecord]:
    events = []
    for symbol, frame in forecast_frames.items():
        if frame is None or frame.empty:
            continue
        for item in frame.itertuples(index=False):
            event_date = getattr(item, "ann_date", None)
            if not event_date:
                continue
            forecast_type = str(getattr(item, "type", "") or "").strip()
            sentiment = "neutral"
            score = 0.55
            if any(keyword in forecast_type for keyword in ("预增", "扭亏", "续盈", "略增")):
                sentiment = "positive"
                score = 0.72
            elif any(keyword in forecast_type for keyword in ("预减", "首亏", "续亏", "略减")):
                sentiment = "negative"
                score = 0.74
            events.append(
                DatasetEventRecord(
                    symbol=symbol,
                    event_date=datetime.strptime(str(event_date), "%Y%m%d").date(),
                    event_type="forecast",
                    source="tushare.forecast",
                    title=str(getattr(item, "summary", "") or forecast_type or "业绩预告"),
                    sentiment=sentiment,
                    score=score,
                )
            )
    return events


def _build_suspension_events(suspend_df) -> list[DatasetEventRecord]:
    if suspend_df is None or suspend_df.empty:
        return []
    events = []
    for item in suspend_df.itertuples(index=False):
        trade_date = getattr(item, "trade_date", None) or getattr(item, "suspend_date", None)
        if not trade_date:
            continue
        title = str(getattr(item, "suspend_type", "") or "停牌")
        events.append(
            DatasetEventRecord(
                symbol=str(item.ts_code),
                event_date=datetime.strptime(str(trade_date), "%Y%m%d").date(),
                event_type="suspension",
                source="tushare.suspend_d",
                title=title,
                sentiment="negative",
                score=0.62,
            )
        )
    return events


def _apply_bar_flags(daily_bars: list[DailyBar], *, suspend_df, namechange_df) -> list[DailyBar]:
    suspended = _build_suspended_dates(suspend_df)
    st_ranges = _build_st_ranges(namechange_df)
    updated = []
    for bar in daily_bars:
        updated.append(
            DailyBar(
                trade_date=bar.trade_date,
                symbol=bar.symbol,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                turnover=bar.turnover,
                adj_factor=bar.adj_factor,
                is_suspended=bar.is_suspended or bar.trade_date in suspended.get(bar.symbol, set()),
                is_st=bar.is_st or _is_in_ranges(bar.trade_date, st_ranges.get(bar.symbol, [])),
                up_limit=bar.up_limit,
                down_limit=bar.down_limit,
            )
        )
    return updated


def _build_suspended_dates(suspend_df) -> dict[str, set[date]]:
    if suspend_df is None or suspend_df.empty:
        return {}
    result: dict[str, set[date]] = defaultdict(set)
    for item in suspend_df.itertuples(index=False):
        trade_date = getattr(item, "trade_date", None) or getattr(item, "suspend_date", None)
        if not trade_date:
            continue
        result[str(item.ts_code)].add(datetime.strptime(str(trade_date), "%Y%m%d").date())
    return result


def _build_st_ranges(namechange_df) -> dict[str, list[tuple[date, date]]]:
    if namechange_df is None or namechange_df.empty:
        return {}
    ranges: dict[str, list[tuple[date, date]]] = defaultdict(list)
    for item in namechange_df.itertuples(index=False):
        name = str(getattr(item, "name", "") or "").upper()
        if "ST" not in name:
            continue
        start_raw = getattr(item, "start_date", None) or getattr(item, "ann_date", None)
        if not start_raw:
            continue
        start = datetime.strptime(str(start_raw), "%Y%m%d").date()
        end_raw = getattr(item, "end_date", None)
        end = datetime.strptime(str(end_raw), "%Y%m%d").date() if end_raw else date.max
        ranges[str(item.ts_code)].append((start, end))
    return ranges


def _is_in_ranges(trade_day: date, ranges: list[tuple[date, date]]) -> bool:
    return any(start <= trade_day <= end for start, end in ranges)
