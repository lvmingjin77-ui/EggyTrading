from __future__ import annotations

import json
from datetime import date, datetime
from typing import Dict, List, Optional

from ..database import Database
from ..providers.base import ImportedDataset
from ..schemas import (
    DatasetCoverage,
    DatasetDetail,
    DatasetEventRecord,
    DailyBar,
    DailyBasicRecord,
    DatasetBundle,
    DatasetSummary,
    FinancialIndicatorRecord,
    InstrumentRecord,
    TradeCalendarDay,
)


class MarketDataRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    def save_imported_dataset(self, dataset: ImportedDataset) -> None:
        start_date = min(bar.trade_date for bar in dataset.daily_bars)
        end_date = max(bar.trade_date for bar in dataset.daily_bars)
        deduped_financials = {}
        for item in dataset.financial_indicators:
            deduped_financials[(item.symbol, item.ann_date, item.end_date)] = item
        deduped_events = {}
        for item in dataset.events:
            key = (item.symbol, item.event_date, item.event_type, item.title)
            existing = deduped_events.get(key)
            deduped_events[key] = self._prefer_event(existing, item)
        with self.database.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO dataset_versions (
                    dataset_id, market_id, name, source_type, status, benchmark_symbol,
                    start_date, end_date, symbol_count, notes_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset.dataset_id,
                    dataset.market_id.value,
                    dataset.name,
                    dataset.source_type,
                    "ready",
                    dataset.benchmark_symbol,
                    start_date.isoformat(),
                    end_date.isoformat(),
                    len({item.symbol for item in dataset.instruments}),
                    json.dumps(dataset.notes, ensure_ascii=False),
                    datetime.utcnow().isoformat(),
                ),
            )
            conn.execute("DELETE FROM instruments WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT INTO instruments (dataset_id, market_id, symbol, name, industry, listed_date, delisted_date, market, list_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        dataset.market_id.value,
                        instrument.symbol,
                        instrument.name,
                        instrument.industry,
                        instrument.listed_date.isoformat(),
                        instrument.delisted_date.isoformat() if instrument.delisted_date else None,
                        instrument.market,
                        instrument.list_status,
                    )
                    for instrument in dataset.instruments
                ],
            )

            conn.execute("DELETE FROM trade_calendar WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT INTO trade_calendar (dataset_id, market_id, trade_date, is_open, pretrade_date)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        dataset.market_id.value,
                        item.trade_date.isoformat(),
                        1 if item.is_open else 0,
                        item.pretrade_date.isoformat() if item.pretrade_date else None,
                    )
                    for item in dataset.trade_calendar
                ],
            )

            conn.execute("DELETE FROM daily_bars WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT INTO daily_bars (
                    dataset_id, market_id, symbol, trade_date, open, high, low, close,
                    volume, turnover, adj_factor, is_suspended, is_st, up_limit, down_limit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        dataset.market_id.value,
                        bar.symbol,
                        bar.trade_date.isoformat(),
                        bar.open,
                        bar.high,
                        bar.low,
                        bar.close,
                        bar.volume,
                        bar.turnover,
                        bar.adj_factor,
                        1 if bar.is_suspended else 0,
                        1 if bar.is_st else 0,
                        bar.up_limit,
                        bar.down_limit,
                    )
                    for bar in dataset.daily_bars
                ],
            )

            conn.execute("DELETE FROM daily_basic WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT INTO daily_basic (
                    dataset_id, market_id, symbol, trade_date, turnover_rate, pe_ttm, pb, total_mv, circ_mv
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        dataset.market_id.value,
                        item.symbol,
                        item.trade_date.isoformat(),
                        item.turnover_rate,
                        item.pe_ttm,
                        item.pb,
                        item.total_mv,
                        item.circ_mv,
                    )
                    for item in dataset.daily_basics
                ],
            )

            conn.execute("DELETE FROM financial_indicators WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT INTO financial_indicators (
                    dataset_id, market_id, symbol, ann_date, end_date, roe, roa, grossprofit_margin,
                    netprofit_yoy, revenue_yoy, ocf_to_or
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        dataset.market_id.value,
                        item.symbol,
                        item.ann_date.isoformat(),
                        item.end_date.isoformat(),
                        item.roe,
                        item.roa,
                        item.grossprofit_margin,
                        item.netprofit_yoy,
                        item.revenue_yoy,
                        item.ocf_to_or,
                    )
                    for item in deduped_financials.values()
                ],
            )

            conn.execute("DELETE FROM dataset_events WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT INTO dataset_events (
                    dataset_id, market_id, symbol, event_date, event_type, source, title, published_at,
                    summary, sentiment, score, value, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        dataset.market_id.value,
                        item.symbol,
                        item.event_date.isoformat(),
                        item.event_type,
                        item.source,
                        item.title,
                        item.published_at.isoformat() if item.published_at else None,
                        item.summary,
                        item.sentiment,
                        item.score,
                        item.value,
                        json.dumps(item.metadata or {}, ensure_ascii=False),
                    )
                    for item in deduped_events.values()
                ],
            )

            conn.execute("DELETE FROM index_bars WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT INTO index_bars (
                    dataset_id, market_id, symbol, trade_date, open, high, low, close, volume, turnover
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        dataset.market_id.value,
                        bar.symbol,
                        bar.trade_date.isoformat(),
                        bar.open,
                        bar.high,
                        bar.low,
                        bar.close,
                        bar.volume,
                        bar.turnover,
                    )
                    for bar in dataset.index_bars
                ],
            )

    def list_datasets(self, market_id: str | None = None) -> List[DatasetSummary]:
        with self.database.connection() as conn:
            if market_id:
                rows = conn.execute(
                    """
                    SELECT dataset_id, market_id, name, source_type, status, benchmark_symbol,
                           start_date, end_date, symbol_count, created_at, notes_json
                    FROM dataset_versions
                    WHERE market_id = ?
                    ORDER BY created_at DESC
                    """,
                    (market_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT dataset_id, market_id, name, source_type, status, benchmark_symbol,
                           start_date, end_date, symbol_count, created_at, notes_json
                    FROM dataset_versions
                    ORDER BY created_at DESC
                    """
                ).fetchall()
        return [
            DatasetSummary(
                dataset_id=row["dataset_id"],
                market_id=row["market_id"],
                name=row["name"],
                source_type=row["source_type"],
                status=row["status"],
                benchmark_symbol=row["benchmark_symbol"],
                start_date=date.fromisoformat(row["start_date"]),
                end_date=date.fromisoformat(row["end_date"]),
                symbol_count=row["symbol_count"],
                created_at=datetime.fromisoformat(row["created_at"]),
                notes=json.loads(row["notes_json"]),
            )
            for row in rows
        ]

    def get_dataset_summary(self, dataset_id: str) -> Optional[DatasetSummary]:
        with self.database.connection() as conn:
            row = conn.execute(
                """
                SELECT dataset_id, market_id, name, source_type, status, benchmark_symbol,
                       start_date, end_date, symbol_count, created_at, notes_json
                FROM dataset_versions
                WHERE dataset_id = ?
                """,
                (dataset_id,),
            ).fetchone()
        if not row:
            return None
        return DatasetSummary(
            dataset_id=row["dataset_id"],
            market_id=row["market_id"],
            name=row["name"],
            source_type=row["source_type"],
            status=row["status"],
            benchmark_symbol=row["benchmark_symbol"],
            start_date=date.fromisoformat(row["start_date"]),
            end_date=date.fromisoformat(row["end_date"]),
            symbol_count=row["symbol_count"],
            created_at=datetime.fromisoformat(row["created_at"]),
            notes=json.loads(row["notes_json"]),
        )

    def get_dataset_detail(self, dataset_id: str) -> Optional[DatasetDetail]:
        summary = self.get_dataset_summary(dataset_id)
        if summary is None:
            return None
        with self.database.connection() as conn:
            bar_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM daily_bars WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()["cnt"]
            daily_basic_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM daily_basic WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()["cnt"]
            financial_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM financial_indicators WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()["cnt"]
            event_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()["cnt"]
            news_event_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ? AND event_type = 'news'",
                (dataset_id,),
            ).fetchone()["cnt"]
            earnings_event_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ? AND event_type = 'earnings'",
                (dataset_id,),
            ).fetchone()["cnt"]
            transcript_event_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ? AND event_type = 'transcript'",
                (dataset_id,),
            ).fetchone()["cnt"]
            estimate_event_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ? AND event_type = 'estimate'",
                (dataset_id,),
            ).fetchone()["cnt"]
            suspension_days = conn.execute(
                "SELECT COUNT(*) AS cnt FROM daily_bars WHERE dataset_id = ? AND is_suspended = 1",
                (dataset_id,),
            ).fetchone()["cnt"]
            st_bar_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM daily_bars WHERE dataset_id = ? AND is_st = 1",
                (dataset_id,),
            ).fetchone()["cnt"]
            limit_price_bar_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM daily_bars WHERE dataset_id = ? AND up_limit IS NOT NULL AND down_limit IS NOT NULL",
                (dataset_id,),
            ).fetchone()["cnt"]
            delisted_symbol_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM instruments WHERE dataset_id = ? AND delisted_date IS NOT NULL",
                (dataset_id,),
            ).fetchone()["cnt"]
            dividend_events = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ? AND event_type = 'dividend'",
                (dataset_id,),
            ).fetchone()["cnt"]
            earnings_events = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ? AND event_type IN ('forecast', 'express')",
                (dataset_id,),
            ).fetchone()["cnt"]
            disclosure_events = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dataset_events WHERE dataset_id = ? AND event_type = 'disclosure'",
                (dataset_id,),
            ).fetchone()["cnt"]

        return DatasetDetail(
            summary=summary,
            coverage=DatasetCoverage(
                bar_count=bar_count,
                daily_basic_count=daily_basic_count,
                financial_count=financial_count,
                event_count=event_count,
                news_event_count=news_event_count,
                earnings_event_count=earnings_event_count,
                transcript_event_count=transcript_event_count,
                estimate_event_count=estimate_event_count,
                suspension_days=suspension_days,
                st_bar_count=st_bar_count,
                limit_price_bar_count=limit_price_bar_count,
                delisted_symbol_count=delisted_symbol_count,
                dividend_events=dividend_events,
                earnings_events=earnings_events,
                disclosure_events=disclosure_events,
            ),
        )

    def load_imported_dataset(self, dataset_id: str) -> ImportedDataset:
        summary = self.get_dataset_summary(dataset_id)
        if summary is None:
            raise ValueError(f"未找到数据集：{dataset_id}")

        with self.database.connection() as conn:
            instrument_rows = conn.execute(
                """
                SELECT symbol, name, industry, listed_date, delisted_date, market, list_status
                FROM instruments
                WHERE dataset_id = ?
                ORDER BY symbol
                """,
                (dataset_id,),
            ).fetchall()
            calendar_rows = conn.execute(
                """
                SELECT trade_date, is_open, pretrade_date
                FROM trade_calendar
                WHERE dataset_id = ?
                ORDER BY trade_date
                """,
                (dataset_id,),
            ).fetchall()
            bar_rows = conn.execute(
                """
                SELECT symbol, trade_date, open, high, low, close, volume, turnover, adj_factor, is_suspended, is_st,
                       up_limit, down_limit
                FROM daily_bars
                WHERE dataset_id = ?
                ORDER BY symbol, trade_date
                """,
                (dataset_id,),
            ).fetchall()
            daily_basic_rows = conn.execute(
                """
                SELECT symbol, trade_date, turnover_rate, pe_ttm, pb, total_mv, circ_mv
                FROM daily_basic
                WHERE dataset_id = ?
                ORDER BY symbol, trade_date
                """,
                (dataset_id,),
            ).fetchall()
            financial_rows = conn.execute(
                """
                SELECT symbol, ann_date, end_date, roe, roa, grossprofit_margin, netprofit_yoy, revenue_yoy, ocf_to_or
                FROM financial_indicators
                WHERE dataset_id = ?
                ORDER BY symbol, ann_date
                """,
                (dataset_id,),
            ).fetchall()
            event_rows = conn.execute(
                """
                SELECT symbol, event_date, event_type, source, title, published_at, summary, sentiment, score, value,
                       metadata_json
                FROM dataset_events
                WHERE dataset_id = ?
                ORDER BY symbol, COALESCE(published_at, event_date), event_type, title
                """,
                (dataset_id,),
            ).fetchall()
            index_rows = conn.execute(
                """
                SELECT symbol, trade_date, open, high, low, close, volume, turnover
                FROM index_bars
                WHERE dataset_id = ?
                ORDER BY trade_date
                """,
                (dataset_id,),
            ).fetchall()

        return ImportedDataset(
            dataset_id=summary.dataset_id,
            market_id=summary.market_id,
            name=summary.name,
            source_type=summary.source_type,
            benchmark_symbol=summary.benchmark_symbol,
            instruments=[
                InstrumentRecord(
                    symbol=row["symbol"],
                    name=row["name"],
                    industry=row["industry"],
                    listed_date=date.fromisoformat(row["listed_date"]),
                    delisted_date=date.fromisoformat(row["delisted_date"]) if row["delisted_date"] else None,
                    market=row["market"],
                    list_status=row["list_status"],
                )
                for row in instrument_rows
            ],
            trade_calendar=[
                TradeCalendarDay(
                    trade_date=date.fromisoformat(row["trade_date"]),
                    is_open=bool(row["is_open"]),
                    pretrade_date=date.fromisoformat(row["pretrade_date"]) if row["pretrade_date"] else None,
                )
                for row in calendar_rows
            ],
            daily_bars=[
                DailyBar(
                    trade_date=date.fromisoformat(row["trade_date"]),
                    symbol=row["symbol"],
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                    turnover=row["turnover"],
                    adj_factor=row["adj_factor"],
                    is_suspended=bool(row["is_suspended"]),
                    is_st=bool(row["is_st"]),
                    up_limit=row["up_limit"],
                    down_limit=row["down_limit"],
                )
                for row in bar_rows
            ],
            daily_basics=[
                DailyBasicRecord(
                    trade_date=date.fromisoformat(row["trade_date"]),
                    symbol=row["symbol"],
                    turnover_rate=row["turnover_rate"],
                    pe_ttm=row["pe_ttm"],
                    pb=row["pb"],
                    total_mv=row["total_mv"],
                    circ_mv=row["circ_mv"],
                )
                for row in daily_basic_rows
            ],
            financial_indicators=[
                FinancialIndicatorRecord(
                    symbol=row["symbol"],
                    ann_date=date.fromisoformat(row["ann_date"]),
                    end_date=date.fromisoformat(row["end_date"]),
                    roe=row["roe"],
                    roa=row["roa"],
                    grossprofit_margin=row["grossprofit_margin"],
                    netprofit_yoy=row["netprofit_yoy"],
                    revenue_yoy=row["revenue_yoy"],
                    ocf_to_or=row["ocf_to_or"],
                )
                for row in financial_rows
            ],
            events=[
                DatasetEventRecord(
                    symbol=row["symbol"],
                    event_date=date.fromisoformat(row["event_date"]),
                    event_type=row["event_type"],
                    source=row["source"],
                    title=row["title"],
                    published_at=datetime.fromisoformat(row["published_at"]) if row["published_at"] else None,
                    summary=row["summary"] or "",
                    sentiment=row["sentiment"],
                    score=row["score"],
                    value=row["value"],
                    metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
                )
                for row in event_rows
            ],
            index_bars=[
                DailyBar(
                    trade_date=date.fromisoformat(row["trade_date"]),
                    symbol=row["symbol"],
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                    turnover=row["turnover"],
                )
                for row in index_rows
            ],
            notes=summary.notes,
        )

    def load_dataset_bundle(
        self,
        dataset_id: str,
        start_date: Optional[date],
        end_date: Optional[date],
    ) -> DatasetBundle:
        summary = self.get_dataset_summary(dataset_id)
        if summary is None:
            raise ValueError(f"未找到数据集：{dataset_id}")

        query_params = [dataset_id]
        date_clause = ""
        if start_date:
            date_clause += " AND trade_date >= ?"
            query_params.append(start_date.isoformat())
        if end_date:
            date_clause += " AND trade_date <= ?"
            query_params.append(end_date.isoformat())

        with self.database.connection() as conn:
            instrument_rows = conn.execute(
                """
                SELECT symbol, name, industry, listed_date, delisted_date, market, list_status
                FROM instruments
                WHERE dataset_id = ?
                ORDER BY symbol
                """,
                (dataset_id,),
            ).fetchall()
            bar_rows = conn.execute(
                f"""
                SELECT symbol, trade_date, open, high, low, close, volume, turnover, adj_factor, is_suspended, is_st,
                       up_limit, down_limit
                FROM daily_bars
                WHERE dataset_id = ? {date_clause}
                ORDER BY symbol, trade_date
                """,
                query_params,
            ).fetchall()
            index_rows = conn.execute(
                f"""
                SELECT symbol, trade_date, open, high, low, close, volume, turnover
                FROM index_bars
                WHERE dataset_id = ? AND symbol = ? {date_clause.replace(' AND trade_date', ' AND trade_date')}
                ORDER BY trade_date
                """,
                [dataset_id, summary.benchmark_symbol, *query_params[1:]],
            ).fetchall()
            daily_basic_rows = conn.execute(
                f"""
                SELECT symbol, trade_date, turnover_rate, pe_ttm, pb, total_mv, circ_mv
                FROM daily_basic
                WHERE dataset_id = ? {date_clause}
                ORDER BY symbol, trade_date
                """,
                query_params,
            ).fetchall()
            financial_rows = conn.execute(
                """
                SELECT symbol, ann_date, end_date, roe, roa, grossprofit_margin, netprofit_yoy, revenue_yoy, ocf_to_or
                FROM financial_indicators
                WHERE dataset_id = ?
                ORDER BY symbol, ann_date
                """,
                (dataset_id,),
            ).fetchall()
            event_rows = conn.execute(
                """
                SELECT symbol, event_date, event_type, source, title, published_at, summary, sentiment, score, value,
                       metadata_json
                FROM dataset_events
                WHERE dataset_id = ?
                ORDER BY symbol, COALESCE(published_at, event_date), event_type, title
                """,
                (dataset_id,),
            ).fetchall()
            calendar_rows = conn.execute(
                f"""
                SELECT trade_date
                FROM trade_calendar
                WHERE dataset_id = ? AND is_open = 1 {date_clause}
                ORDER BY trade_date
                """,
                query_params,
            ).fetchall()

        instruments = {
            row["symbol"]: InstrumentRecord(
                symbol=row["symbol"],
                name=row["name"],
                industry=row["industry"],
                listed_date=date.fromisoformat(row["listed_date"]),
                delisted_date=date.fromisoformat(row["delisted_date"]) if row["delisted_date"] else None,
                market=row["market"],
                list_status=row["list_status"],
            )
            for row in instrument_rows
        }
        price_history: Dict[str, List[DailyBar]] = {}
        for row in bar_rows:
            price_history.setdefault(row["symbol"], []).append(
                DailyBar(
                    trade_date=date.fromisoformat(row["trade_date"]),
                    symbol=row["symbol"],
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                    turnover=row["turnover"],
                    adj_factor=row["adj_factor"],
                    is_suspended=bool(row["is_suspended"]),
                    is_st=bool(row["is_st"]),
                    up_limit=row["up_limit"],
                    down_limit=row["down_limit"],
                )
            )
        benchmark_history = [
            DailyBar(
                trade_date=date.fromisoformat(row["trade_date"]),
                symbol=row["symbol"],
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
                turnover=row["turnover"],
            )
            for row in index_rows
        ]
        daily_basic_history: Dict[str, Dict[date, DailyBasicRecord]] = {}
        for row in daily_basic_rows:
            trade_date = date.fromisoformat(row["trade_date"])
            daily_basic_history.setdefault(row["symbol"], {})[trade_date] = DailyBasicRecord(
                trade_date=trade_date,
                symbol=row["symbol"],
                turnover_rate=row["turnover_rate"],
                pe_ttm=row["pe_ttm"],
                pb=row["pb"],
                total_mv=row["total_mv"],
                circ_mv=row["circ_mv"],
            )
        financial_history: Dict[str, List[FinancialIndicatorRecord]] = {}
        for row in financial_rows:
            financial_history.setdefault(row["symbol"], []).append(
                FinancialIndicatorRecord(
                    symbol=row["symbol"],
                    ann_date=date.fromisoformat(row["ann_date"]),
                    end_date=date.fromisoformat(row["end_date"]),
                    roe=row["roe"],
                    roa=row["roa"],
                    grossprofit_margin=row["grossprofit_margin"],
                    netprofit_yoy=row["netprofit_yoy"],
                    revenue_yoy=row["revenue_yoy"],
                    ocf_to_or=row["ocf_to_or"],
                )
            )
        event_history: Dict[str, Dict[date, List[DatasetEventRecord]]] = {}
        for row in event_rows:
            source_event_date = date.fromisoformat(row["event_date"])
            published_at = datetime.fromisoformat(row["published_at"]) if row["published_at"] else None
            availability_date = self._event_available_date(source_event_date, published_at)
            event_history.setdefault(row["symbol"], {}).setdefault(availability_date, []).append(
                DatasetEventRecord(
                    symbol=row["symbol"],
                    event_date=source_event_date,
                    event_type=row["event_type"],
                    source=row["source"],
                    title=row["title"],
                    published_at=published_at,
                    summary=row["summary"] or "",
                    sentiment=row["sentiment"],
                    score=row["score"],
                    value=row["value"],
                    metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
                )
            )
        return DatasetBundle(
            dataset_id=dataset_id,
            benchmark_symbol=summary.benchmark_symbol,
            trade_dates=[date.fromisoformat(row["trade_date"]) for row in calendar_rows],
            price_history=price_history,
            daily_basic_history=daily_basic_history,
            financial_history=financial_history,
            event_history=event_history,
            benchmark_history=benchmark_history,
            instruments=instruments,
        )

    def _prefer_event(
        self,
        existing: DatasetEventRecord | None,
        candidate: DatasetEventRecord,
    ) -> DatasetEventRecord:
        if existing is None:
            return candidate
        existing_score = self._event_information_score(existing)
        candidate_score = self._event_information_score(candidate)
        if candidate_score >= existing_score:
            return candidate
        return existing

    def _event_information_score(self, event: DatasetEventRecord) -> int:
        metadata_size = len(event.metadata or {})
        summary_len = len(event.summary or "")
        return (
            (10000 if event.published_at else 0)
            + metadata_size * 100
            + summary_len
        )

    def _event_available_date(
        self,
        source_event_date: date,
        published_at: datetime | None,
    ) -> date:
        if published_at is None:
            return source_event_date
        published_date = published_at.date()
        return published_date if published_date > source_event_date else source_event_date
