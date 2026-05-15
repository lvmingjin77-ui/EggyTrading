from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Callable, List, Set
from uuid import uuid4

import requests

from ..config import Settings
from ..schemas import (
    DatasetEventRecord,
    DataImportRequest,
    DailyBar,
    DailyBasicRecord,
    FinancialIndicatorRecord,
    InstrumentRecord,
    MarketId,
    TradeCalendarDay,
)
from .base import ImportedDataset


class TushareProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def fetch_dataset(self, request: DataImportRequest) -> ImportedDataset:
        pro = self._build_client()
        universe = self._fetch_universe(pro, request)

        instruments: List[InstrumentRecord] = []
        daily_bars: List[DailyBar] = []
        daily_basics: List[DailyBasicRecord] = []
        financial_indicators: List[FinancialIndicatorRecord] = []
        events: List[DatasetEventRecord] = []
        financial_loaded_symbols = 0
        event_loaded_symbols = 0

        for row in universe.itertuples(index=False):
            symbol = row.ts_code
            instruments.append(
                InstrumentRecord(
                    symbol=symbol,
                    name=row.name,
                    industry=row.industry or "未知",
                    listed_date=datetime.strptime(row.list_date, "%Y%m%d").date(),
                    market=row.market or "A股",
                    delisted_date=datetime.strptime(row.delist_date, "%Y%m%d").date()
                    if getattr(row, "delist_date", None)
                    else None,
                    list_status=getattr(row, "list_status", "L") or "L",
                )
            )

            symbol_payload = self._fetch_symbol_payload(pro, request, symbol)
            bars, basics = self._normalize_bars(symbol, symbol_payload, request)
            daily_bars.extend(bars)
            daily_basics.extend(basics)

            symbol_financials = self._normalize_financials(symbol, symbol_payload["fina_df"])
            if symbol_financials:
                financial_loaded_symbols += 1
                financial_indicators.extend(symbol_financials)

            symbol_events = self._normalize_events(symbol, symbol_payload, request)
            if symbol_events:
                event_loaded_symbols += 1
                events.extend(symbol_events)

        if not daily_bars:
            raise ValueError("Tushare 数据导入成功，但指定股票在目标区间没有日线数据。")

        trade_calendar = self._fetch_trade_calendar(pro, request)
        index_bars = self._fetch_benchmark(pro, request)
        dataset_id = f"tushare_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
        st_bar_count = sum(1 for bar in daily_bars if bar.is_st)
        limit_bar_count = sum(1 for bar in daily_bars if bar.up_limit is not None and bar.down_limit is not None)
        delisted_symbol_count = sum(1 for item in instruments if item.delisted_date is not None)

        return ImportedDataset(
            dataset_id=dataset_id,
            market_id=MarketId.A_SHARE,
            name=request.name or f"A股数据集 {request.start_date.isoformat()}~{request.end_date.isoformat()}",
            source_type="tushare",
            benchmark_symbol=request.benchmark_symbol,
            instruments=instruments,
            trade_calendar=trade_calendar,
            daily_bars=daily_bars,
            daily_basics=daily_basics,
            financial_indicators=financial_indicators,
            events=events,
            index_bars=index_bars,
            notes=self._build_notes(
                request=request,
                symbol_count=len(instruments),
                bar_count=len(daily_bars),
                daily_basic_count=len(daily_basics),
                financial_count=len(financial_indicators),
                event_count=len(events),
                financial_loaded_symbols=financial_loaded_symbols,
                event_loaded_symbols=event_loaded_symbols,
                st_bar_count=st_bar_count,
                limit_bar_count=limit_bar_count,
                delisted_symbol_count=delisted_symbol_count,
            ),
        )

    def _build_client(self):
        if not self.settings.tushare_token:
            raise ValueError("未检测到 TUSHARE_TOKEN，请先在 backend/.env 或系统环境变量中配置。")

        try:
            import tushare as ts
        except ImportError as exc:
            raise ValueError("当前环境未安装 tushare，请先更新后端依赖。") from exc

        pro = ts.pro_api(self.settings.tushare_token)
        pro._DataApi__token = self.settings.tushare_token
        if self.settings.tushare_base_url:
            pro._DataApi__http_url = self.settings.tushare_base_url
        return pro

    def _fetch_universe(self, pro, request: DataImportRequest):
        try:
            stock_basic = pro.stock_basic(
                exchange="",
                list_status="L,D,P",
                fields="ts_code,name,industry,list_date,delist_date,market,list_status",
            )
        except requests.RequestException as exc:
            endpoint = self.settings.tushare_base_url or "Tushare 官方地址"
            raise ValueError(f"Tushare 数据源连接失败，请检查网络或地址是否可达：{endpoint}") from exc
        except Exception as exc:
            raise ValueError(f"Tushare 返回异常：{str(exc)}") from exc

        if stock_basic is None or stock_basic.empty:
            raise ValueError("Tushare 未返回股票基础信息。")

        stock_basic = stock_basic[
            stock_basic["list_date"].notna()
            & stock_basic["list_date"].astype(str).le(request.end_date.strftime("%Y%m%d"))
        ]
        if "delist_date" in stock_basic.columns:
            stock_basic = stock_basic[
                stock_basic["delist_date"].isna()
                | stock_basic["delist_date"].astype(str).ge(request.start_date.strftime("%Y%m%d"))
            ]

        if request.symbols:
            target_symbols = set(request.symbols)
            stock_basic = stock_basic[stock_basic["ts_code"].isin(target_symbols)]
        else:
            stock_basic = stock_basic.sort_values(["list_status", "ts_code"]).head(request.symbol_limit)

        if stock_basic.empty:
            raise ValueError("指定条件下没有可导入的 A 股股票。")
        return stock_basic.sort_values("ts_code")

    def _fetch_symbol_payload(self, pro, request: DataImportRequest, symbol: str) -> dict[str, object]:
        try:
            price_df = pro.daily(
                ts_code=symbol,
                start_date=request.start_date.strftime("%Y%m%d"),
                end_date=request.end_date.strftime("%Y%m%d"),
            )
            basic_df = pro.daily_basic(
                ts_code=symbol,
                start_date=request.start_date.strftime("%Y%m%d"),
                end_date=request.end_date.strftime("%Y%m%d"),
                fields="ts_code,trade_date,turnover_rate,pe_ttm,pb,total_mv,circ_mv",
            )
            adj_df = pro.adj_factor(
                ts_code=symbol,
                start_date=request.start_date.strftime("%Y%m%d"),
                end_date=request.end_date.strftime("%Y%m%d"),
            )
        except requests.RequestException as exc:
            raise ValueError(f"Tushare 拉取股票 {symbol} 数据失败。") from exc
        except Exception as exc:
            raise ValueError(f"Tushare 拉取股票 {symbol} 数据失败：{str(exc)}") from exc

        return {
            "price_df": price_df,
            "basic_df": basic_df,
            "adj_df": adj_df,
            "limit_df": self._safe_call(
                lambda: pro.stk_limit(
                    ts_code=symbol,
                    start_date=request.start_date.strftime("%Y%m%d"),
                    end_date=request.end_date.strftime("%Y%m%d"),
                )
            ),
            "namechange_df": self._safe_call(
                lambda: pro.namechange(
                    ts_code=symbol,
                    start_date=request.start_date.strftime("%Y%m%d"),
                    end_date=request.end_date.strftime("%Y%m%d"),
                )
            ),
            "fina_df": self._safe_call(
                lambda: pro.fina_indicator(
                    ts_code=symbol,
                    start_date=(request.start_date.replace(year=max(request.start_date.year - 1, 1990))).strftime("%Y%m%d"),
                    end_date=request.end_date.strftime("%Y%m%d"),
                    fields="ts_code,ann_date,end_date,roe,roa,grossprofit_margin,netprofit_yoy,or_yoy,ocf_to_or",
                )
            ),
            "suspend_df": self._safe_call(
                lambda: pro.suspend_d(
                    ts_code=symbol,
                    start_date=request.start_date.strftime("%Y%m%d"),
                    end_date=request.end_date.strftime("%Y%m%d"),
                )
            ),
            "dividend_df": self._safe_call(lambda: pro.dividend(ts_code=symbol)),
            "disclosure_df": self._safe_call(
                lambda: pro.disclosure_date(
                    ts_code=symbol,
                    start_date=request.start_date.strftime("%Y%m%d"),
                    end_date=request.end_date.strftime("%Y%m%d"),
                )
            ),
            "forecast_df": self._safe_call(
                lambda: pro.forecast(
                    ts_code=symbol,
                    start_date=request.start_date.strftime("%Y%m%d"),
                    end_date=request.end_date.strftime("%Y%m%d"),
                )
            ),
            "express_df": self._safe_call(
                lambda: pro.express(
                    ts_code=symbol,
                    start_date=request.start_date.strftime("%Y%m%d"),
                    end_date=request.end_date.strftime("%Y%m%d"),
                )
            ),
        }

    def _normalize_bars(self, symbol: str, payload: dict[str, object], request: DataImportRequest) -> tuple[List[DailyBar], List[DailyBasicRecord]]:
        price_df = payload["price_df"]
        if price_df is None or price_df.empty:
            return [], []

        basic_df = payload["basic_df"]
        adj_df = payload["adj_df"]
        suspend_df = payload["suspend_df"]
        limit_df = payload["limit_df"]
        namechange_df = payload["namechange_df"]
        adj_map = {item.trade_date: float(item.adj_factor) for item in adj_df.itertuples(index=False)} if adj_df is not None and not adj_df.empty else {}
        basic_map = {item.trade_date: item for item in basic_df.itertuples(index=False)} if basic_df is not None and not basic_df.empty else {}
        limit_map = {
            item.trade_date: (
                float(getattr(item, "up_limit", 0) or 0) or None,
                float(getattr(item, "down_limit", 0) or 0) or None,
            )
            for item in limit_df.itertuples(index=False)
        } if limit_df is not None and not limit_df.empty else {}
        suspended_dates = self._build_suspended_dates(suspend_df)
        st_ranges = self._build_st_ranges(namechange_df, request)

        bars: List[DailyBar] = []
        basics: List[DailyBasicRecord] = []
        for item in price_df.sort_values("trade_date").itertuples(index=False):
            trade_day = datetime.strptime(item.trade_date, "%Y%m%d").date()
            basic_row = basic_map.get(item.trade_date)
            up_limit, down_limit = limit_map.get(item.trade_date, (None, None))
            bars.append(
                DailyBar(
                    trade_date=trade_day,
                    symbol=symbol,
                    open=float(item.open),
                    high=float(item.high),
                    low=float(item.low),
                    close=float(item.close),
                    volume=int(float(item.vol) * 100),
                    turnover=float(item.amount) * 1000,
                    adj_factor=adj_map.get(item.trade_date, 1.0),
                    is_suspended=trade_day in suspended_dates,
                    is_st=self._is_in_ranges(trade_day, st_ranges),
                    up_limit=up_limit,
                    down_limit=down_limit,
                )
            )
            basics.append(
                DailyBasicRecord(
                    trade_date=trade_day,
                    symbol=symbol,
                    turnover_rate=float(getattr(basic_row, "turnover_rate", 0) or 0),
                    pe_ttm=float(getattr(basic_row, "pe_ttm", 0) or 0),
                    pb=float(getattr(basic_row, "pb", 0) or 0),
                    total_mv=float(getattr(basic_row, "total_mv", 0) or 0),
                    circ_mv=float(getattr(basic_row, "circ_mv", 0) or 0),
                )
            )
        return bars, basics

    def _normalize_financials(self, symbol: str, fina_df) -> List[FinancialIndicatorRecord]:
        if fina_df is None or fina_df.empty:
            return []

        records: List[FinancialIndicatorRecord] = []
        for item in fina_df.sort_values("ann_date").itertuples(index=False):
            if not getattr(item, "ann_date", None) or not getattr(item, "end_date", None):
                continue
            records.append(
                FinancialIndicatorRecord(
                    symbol=symbol,
                    ann_date=datetime.strptime(item.ann_date, "%Y%m%d").date(),
                    end_date=datetime.strptime(item.end_date, "%Y%m%d").date(),
                    roe=float(getattr(item, "roe", 0) or 0),
                    roa=float(getattr(item, "roa", 0) or 0),
                    grossprofit_margin=float(getattr(item, "grossprofit_margin", 0) or 0),
                    netprofit_yoy=float(getattr(item, "netprofit_yoy", 0) or 0),
                    revenue_yoy=float(getattr(item, "or_yoy", 0) or 0),
                    ocf_to_or=float(getattr(item, "ocf_to_or", 0) or 0),
                )
            )
        return records

    def _normalize_events(self, symbol: str, payload: dict[str, object], request: DataImportRequest) -> List[DatasetEventRecord]:
        symbol_events: List[DatasetEventRecord] = []
        symbol_events.extend(self._build_suspension_events(symbol, payload["suspend_df"]))
        symbol_events.extend(self._build_dividend_events(symbol, payload["dividend_df"]))
        symbol_events.extend(self._build_disclosure_events(symbol, payload["disclosure_df"]))
        symbol_events.extend(self._build_forecast_events(symbol, payload["forecast_df"]))
        symbol_events.extend(self._build_express_events(symbol, payload["express_df"]))
        return [item for item in symbol_events if request.start_date <= item.event_date <= request.end_date]

    def _fetch_trade_calendar(self, pro, request: DataImportRequest) -> List[TradeCalendarDay]:
        try:
            calendar_df = pro.trade_cal(
                exchange="",
                start_date=request.start_date.strftime("%Y%m%d"),
                end_date=request.end_date.strftime("%Y%m%d"),
                is_open="1",
                fields="cal_date,is_open,pretrade_date",
            )
        except requests.RequestException as exc:
            raise ValueError("Tushare 拉取交易日历失败。") from exc
        except Exception as exc:
            raise ValueError(f"Tushare 拉取交易日历失败：{str(exc)}") from exc

        if calendar_df is None or calendar_df.empty:
            raise ValueError("Tushare 未返回交易日历。")

        return [
            TradeCalendarDay(
                trade_date=datetime.strptime(row.cal_date, "%Y%m%d").date(),
                is_open=bool(int(row.is_open)),
                pretrade_date=datetime.strptime(row.pretrade_date, "%Y%m%d").date() if row.pretrade_date else None,
            )
            for row in calendar_df.sort_values("cal_date").itertuples(index=False)
        ]

    def _fetch_benchmark(self, pro, request: DataImportRequest) -> List[DailyBar]:
        try:
            index_df = pro.index_daily(
                ts_code=request.benchmark_symbol,
                start_date=request.start_date.strftime("%Y%m%d"),
                end_date=request.end_date.strftime("%Y%m%d"),
            )
        except requests.RequestException as exc:
            raise ValueError(f"Tushare 拉取基准指数 {request.benchmark_symbol} 数据失败。") from exc
        except Exception as exc:
            raise ValueError(f"Tushare 拉取基准指数 {request.benchmark_symbol} 数据失败：{str(exc)}") from exc

        if index_df is None or index_df.empty:
            raise ValueError(f"基准指数 {request.benchmark_symbol} 未返回有效行情。")

        return [
            DailyBar(
                trade_date=datetime.strptime(item.trade_date, "%Y%m%d").date(),
                symbol=request.benchmark_symbol,
                open=float(item.open),
                high=float(item.high),
                low=float(item.low),
                close=float(item.close),
                volume=int(float(getattr(item, "vol", 0) or 0) * 100),
                turnover=float(getattr(item, "amount", 0) or 0) * 1000,
            )
            for item in index_df.sort_values("trade_date").itertuples(index=False)
        ]

    def _build_notes(
        self,
        *,
        request: DataImportRequest,
        symbol_count: int,
        bar_count: int,
        daily_basic_count: int,
        financial_count: int,
        event_count: int,
        financial_loaded_symbols: int,
        event_loaded_symbols: int,
        st_bar_count: int,
        limit_bar_count: int,
        delisted_symbol_count: int,
    ) -> List[str]:
        symbol_mode = "显式候选股票" if request.symbols else f"前 {request.symbol_limit} 只候选股票"
        notes = [
            f"Tushare A 股数据源已完成导入：{request.start_date.isoformat()} ~ {request.end_date.isoformat()}。",
            f"候选股票 {symbol_count} 只，日线 {bar_count} 条，daily_basic {daily_basic_count} 条，基准指数 {request.benchmark_symbol}。",
            f"选股范围来自 {symbol_mode}；股票池已按导入区间过滤上市/退市时间。",
            f"涨跌停价格已覆盖 {limit_bar_count} 条日线，ST 标记命中 {st_bar_count} 条，区间内包含 {delisted_symbol_count} 只退市股票。",
        ]
        if self.settings.tushare_base_url:
            notes.append(f"使用自定义 Tushare HTTP 地址：{self.settings.tushare_base_url}")
        if financial_count:
            notes.append(f"财务指标已覆盖 {financial_loaded_symbols} 只股票，共 {financial_count} 条记录。")
        else:
            notes.append("若部分股票未返回财务指标，平台会保留价格与基础面数据继续回测。")
        if event_count:
            notes.append(f"结构化事件已覆盖 {event_loaded_symbols} 只股票，共 {event_count} 条记录。")
        else:
            notes.append("当前导入区间未获得结构化事件，平台仍可使用价格和财务数据回测。")
        return notes

    def _safe_call(self, func: Callable[[], object]):
        try:
            return func()
        except Exception:
            return None

    def _build_suspended_dates(self, suspend_df) -> Set[date]:
        suspended: Set[date] = set()
        if suspend_df is None or suspend_df.empty:
            return suspended
        for item in suspend_df.itertuples(index=False):
            suspend_date = getattr(item, "suspend_date", None)
            if not suspend_date:
                continue
            start = datetime.strptime(suspend_date, "%Y%m%d").date()
            resume_date = getattr(item, "resume_date", None)
            if resume_date:
                end = datetime.strptime(resume_date, "%Y%m%d").date()
                cursor = start
                while cursor < end:
                    suspended.add(cursor)
                    cursor += timedelta(days=1)
            else:
                suspended.add(start)
        return suspended

    def _build_st_ranges(self, namechange_df, request: DataImportRequest) -> List[tuple[date, date]]:
        if namechange_df is None or namechange_df.empty:
            return []
        ranges: List[tuple[date, date]] = []
        for item in namechange_df.itertuples(index=False):
            name = str(getattr(item, "name", "") or "").upper()
            if "ST" not in name:
                continue
            start_raw = getattr(item, "start_date", None) or getattr(item, "ann_date", None)
            if not start_raw:
                continue
            start = datetime.strptime(start_raw, "%Y%m%d").date()
            end_raw = getattr(item, "end_date", None)
            end = datetime.strptime(end_raw, "%Y%m%d").date() if end_raw else request.end_date
            if end < request.start_date or start > request.end_date:
                continue
            ranges.append((max(start, request.start_date), min(end, request.end_date)))
        return ranges

    def _is_in_ranges(self, trade_day: date, ranges: List[tuple[date, date]]) -> bool:
        return any(start <= trade_day <= end for start, end in ranges)

    def _build_suspension_events(self, symbol: str, suspend_df) -> List[DatasetEventRecord]:
        if suspend_df is None or suspend_df.empty:
            return []
        events: List[DatasetEventRecord] = []
        for item in suspend_df.itertuples(index=False):
            suspend_date = getattr(item, "suspend_date", None)
            if not suspend_date:
                continue
            title = str(getattr(item, "suspend_type", "") or "停牌")
            events.append(
                DatasetEventRecord(
                    symbol=symbol,
                    event_date=datetime.strptime(suspend_date, "%Y%m%d").date(),
                    event_type="suspension",
                    source="tushare.suspend_d",
                    title=title,
                    sentiment="negative",
                    score=0.62,
                )
            )
        return events

    def _build_dividend_events(self, symbol: str, dividend_df) -> List[DatasetEventRecord]:
        if dividend_df is None or dividend_df.empty:
            return []
        events: List[DatasetEventRecord] = []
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
                    symbol=symbol,
                    event_date=datetime.strptime(event_date, "%Y%m%d").date(),
                    event_type="dividend",
                    source="tushare.dividend",
                    title="现金分红" if cash_div > 0 else "送转方案",
                    sentiment="positive",
                    score=0.58,
                    value=cash_div or stk_div,
                )
            )
        return events

    def _build_disclosure_events(self, symbol: str, disclosure_df) -> List[DatasetEventRecord]:
        if disclosure_df is None or disclosure_df.empty:
            return []
        events: List[DatasetEventRecord] = []
        for item in disclosure_df.itertuples(index=False):
            event_date = getattr(item, "actual_date", None) or getattr(item, "pre_date", None)
            if not event_date:
                continue
            events.append(
                DatasetEventRecord(
                    symbol=symbol,
                    event_date=datetime.strptime(event_date, "%Y%m%d").date(),
                    event_type="disclosure",
                    source="tushare.disclosure_date",
                    title="财报披露计划",
                    sentiment="neutral",
                    score=0.42,
                )
            )
        return events

    def _build_forecast_events(self, symbol: str, forecast_df) -> List[DatasetEventRecord]:
        if forecast_df is None or forecast_df.empty:
            return []
        events: List[DatasetEventRecord] = []
        for item in forecast_df.itertuples(index=False):
            event_date = getattr(item, "ann_date", None)
            if not event_date:
                continue
            forecast_type = str(getattr(item, "type", "") or "").strip()
            summary = str(getattr(item, "summary", "") or "").strip()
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
                    event_date=datetime.strptime(event_date, "%Y%m%d").date(),
                    event_type="forecast",
                    source="tushare.forecast",
                    title=summary or forecast_type or "业绩预告",
                    sentiment=sentiment,
                    score=score,
                )
            )
        return events

    def _build_express_events(self, symbol: str, express_df) -> List[DatasetEventRecord]:
        if express_df is None or express_df.empty:
            return []
        events: List[DatasetEventRecord] = []
        for item in express_df.itertuples(index=False):
            event_date = getattr(item, "ann_date", None)
            if not event_date:
                continue
            roe = float(getattr(item, "roe", 0) or 0)
            sentiment = "positive" if roe >= 8 else "neutral"
            score = 0.64 if sentiment == "positive" else 0.48
            events.append(
                DatasetEventRecord(
                    symbol=symbol,
                    event_date=datetime.strptime(event_date, "%Y%m%d").date(),
                    event_type="express",
                    source="tushare.express",
                    title="业绩快报",
                    sentiment=sentiment,
                    score=score,
                    value=roe,
                )
            )
        return events
