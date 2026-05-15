from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dataset_versions (
    dataset_id TEXT PRIMARY KEY,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    status TEXT NOT NULL,
    benchmark_symbol TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    symbol_count INTEGER NOT NULL DEFAULT 0,
    notes_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS instruments (
    dataset_id TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    industry TEXT NOT NULL,
    listed_date TEXT NOT NULL,
    delisted_date TEXT,
    market TEXT NOT NULL,
    list_status TEXT NOT NULL DEFAULT 'L',
    PRIMARY KEY (dataset_id, symbol),
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS trade_calendar (
    dataset_id TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    trade_date TEXT NOT NULL,
    is_open INTEGER NOT NULL,
    pretrade_date TEXT,
    PRIMARY KEY (dataset_id, trade_date),
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS daily_bars (
    dataset_id TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER NOT NULL,
    turnover REAL NOT NULL,
    adj_factor REAL NOT NULL DEFAULT 1,
    is_suspended INTEGER NOT NULL DEFAULT 0,
    is_st INTEGER NOT NULL DEFAULT 0,
    up_limit REAL,
    down_limit REAL,
    PRIMARY KEY (dataset_id, symbol, trade_date),
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS daily_basic (
    dataset_id TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    turnover_rate REAL,
    pe_ttm REAL,
    pb REAL,
    total_mv REAL,
    circ_mv REAL,
    PRIMARY KEY (dataset_id, symbol, trade_date),
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS financial_indicators (
    dataset_id TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    symbol TEXT NOT NULL,
    ann_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    roe REAL,
    roa REAL,
    grossprofit_margin REAL,
    netprofit_yoy REAL,
    revenue_yoy REAL,
    ocf_to_or REAL,
    PRIMARY KEY (dataset_id, symbol, ann_date, end_date),
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dataset_events (
    dataset_id TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    symbol TEXT NOT NULL,
    event_date TEXT NOT NULL,
    event_type TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    published_at TEXT,
    summary TEXT NOT NULL DEFAULT '',
    sentiment TEXT NOT NULL DEFAULT 'neutral',
    score REAL NOT NULL DEFAULT 0.5,
    value REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (dataset_id, symbol, event_date, event_type, title),
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS index_bars (
    dataset_id TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER NOT NULL,
    turnover REAL NOT NULL,
    PRIMARY KEY (dataset_id, symbol, trade_date),
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_beliefs (
    belief_id TEXT PRIMARY KEY,
    market_id TEXT NOT NULL DEFAULT 'us_stock',
    scope TEXT NOT NULL DEFAULT 'general',
    regime TEXT,
    industry TEXT,
    pattern TEXT NOT NULL DEFAULT '',
    lesson TEXT NOT NULL,
    support_count INTEGER NOT NULL DEFAULT 1,
    avg_return REAL NOT NULL DEFAULT 0.0,
    win_rate REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_agent_beliefs_lookup
    ON agent_beliefs (market_id, regime, industry, scope);

CREATE TABLE IF NOT EXISTS agent_episodes (
    episode_id TEXT PRIMARY KEY,
    market_id TEXT NOT NULL DEFAULT 'us_stock',
    dataset_id TEXT NOT NULL DEFAULT '',
    run_id TEXT NOT NULL DEFAULT '',
    trade_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    industry TEXT NOT NULL DEFAULT '',
    regime TEXT NOT NULL DEFAULT '',
    pattern TEXT NOT NULL DEFAULT '',
    stance TEXT NOT NULL,
    horizon_days INTEGER NOT NULL DEFAULT 0,
    bull_evidence_json TEXT NOT NULL DEFAULT '[]',
    bear_evidence_json TEXT NOT NULL DEFAULT '[]',
    invalidation_json TEXT NOT NULL DEFAULT '[]',
    realized_return REAL,
    outcome_label TEXT,
    settled_at TEXT,
    created_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_agent_episodes_lookup
    ON agent_episodes (market_id, regime, industry, pattern);
CREATE INDEX IF NOT EXISTS idx_agent_episodes_symbol
    ON agent_episodes (market_id, symbol);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    market_id TEXT NOT NULL DEFAULT 'a_share',
    name TEXT,
    dataset_id TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    total_return REAL NOT NULL,
    annual_return REAL NOT NULL,
    max_drawdown REAL NOT NULL,
    sharpe_ratio REAL NOT NULL,
    request_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    risk_report_json TEXT NOT NULL DEFAULT '{}',
    robustness_report_json TEXT NOT NULL DEFAULT '{}',
    agent_insight_json TEXT NOT NULL DEFAULT '{}',
    agent_decisions_json TEXT NOT NULL DEFAULT '[]',
    market_contexts_json TEXT NOT NULL DEFAULT '[]',
    risk_overlays_json TEXT NOT NULL DEFAULT '[]',
    event_tags_json TEXT NOT NULL DEFAULT '[]',
    overlay_benchmark_json TEXT NOT NULL DEFAULT '{}',
    research_runs_json TEXT NOT NULL DEFAULT '[]',
    notes_json TEXT NOT NULL,
    equity_curve_json TEXT NOT NULL,
    trades_json TEXT NOT NULL,
    positions_json TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES dataset_versions(dataset_id)
);
"""


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)
            self._ensure_column(conn, "dataset_versions", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "instruments", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "instruments", "list_status", "TEXT NOT NULL DEFAULT 'L'")
            self._ensure_column(conn, "trade_calendar", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "daily_bars", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "daily_bars", "up_limit", "REAL")
            self._ensure_column(conn, "daily_bars", "down_limit", "REAL")
            self._ensure_column(conn, "daily_basic", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "financial_indicators", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "dataset_events", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "dataset_events", "published_at", "TEXT")
            self._ensure_column(conn, "dataset_events", "summary", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "dataset_events", "metadata_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "index_bars", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "experiments", "market_id", "TEXT NOT NULL DEFAULT 'a_share'")
            self._ensure_column(conn, "experiments", "risk_report_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "experiments", "robustness_report_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "experiments", "agent_insight_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "experiments", "agent_decisions_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "experiments", "market_contexts_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "experiments", "risk_overlays_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "experiments", "event_tags_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "experiments", "overlay_benchmark_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "experiments", "research_runs_json", "TEXT NOT NULL DEFAULT '[]'")
            self._backfill_market_id(conn)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _backfill_market_id(self, conn: sqlite3.Connection) -> None:
        tables = [
            "dataset_versions",
            "instruments",
            "trade_calendar",
            "daily_bars",
            "daily_basic",
            "financial_indicators",
            "dataset_events",
            "index_bars",
            "experiments",
        ]
        for table in tables:
            conn.execute(f"UPDATE {table} SET market_id = 'a_share' WHERE market_id IS NULL OR market_id = ''")
