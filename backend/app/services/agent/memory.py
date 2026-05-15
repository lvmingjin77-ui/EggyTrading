"""三层记忆：working（本次回测内）/ episodic（历史案例）/ reflective（原则性 belief）。

- working：进程内 ring buffer，存放最近 K 次 PlanBundle 与其产出的 TradeIntent。
- episodic：持久化到 SQLite 的 `agent_episodes` 表，记录每一次开仓 thesis 与落地后的实际收益。
- reflective：复用现有 `agent_beliefs` 表，经过 Reflect 聚合后才写入。
"""

from __future__ import annotations

import json
from collections import deque
from datetime import date, datetime
from hashlib import sha1
from typing import Deque, Iterable, List, Optional

from ...database import Database
from ...repositories.beliefs import BeliefRepository
from ...schemas import MarketId, ReflectionBelief
from .contracts import EpisodeMemory, PlanBundle


class EpisodeRepository:
    """持久化每次 bullish/bearish thesis 的落地结果，用于后续 few-shot 检索。"""

    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def build_episode_id(
        *,
        market_id: str,
        dataset_id: str,
        run_id: str,
        trade_date: date,
        symbol: str,
        stance: str,
    ) -> str:
        raw = "||".join([market_id, dataset_id, run_id, trade_date.isoformat(), symbol, stance])
        return sha1(raw.encode("utf-8")).hexdigest()[:20]

    def upsert(
        self,
        episode: EpisodeMemory,
        *,
        market_id: MarketId,
        dataset_id: str,
        run_id: str,
    ) -> EpisodeMemory:
        now = datetime.utcnow()
        episode_id = episode.episode_id or self.build_episode_id(
            market_id=market_id.value,
            dataset_id=dataset_id,
            run_id=run_id,
            trade_date=episode.trade_date,
            symbol=episode.symbol,
            stance=episode.stance,
        )
        with self.database.connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_episodes (
                    episode_id, market_id, dataset_id, run_id, trade_date, symbol,
                    industry, regime, pattern, stance, horizon_days,
                    bull_evidence_json, bear_evidence_json, invalidation_json,
                    realized_return, outcome_label, settled_at, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    realized_return = excluded.realized_return,
                    outcome_label   = excluded.outcome_label,
                    settled_at      = excluded.settled_at,
                    metadata_json   = excluded.metadata_json
                """,
                (
                    episode_id,
                    market_id.value,
                    dataset_id,
                    run_id,
                    episode.trade_date.isoformat(),
                    episode.symbol,
                    episode.industry,
                    episode.regime,
                    episode.pattern,
                    episode.stance,
                    episode.horizon_days,
                    json.dumps(episode.bull_evidence, ensure_ascii=False),
                    json.dumps(episode.bear_evidence, ensure_ascii=False),
                    json.dumps(episode.invalidation_triggers, ensure_ascii=False),
                    episode.realized_return,
                    episode.outcome_label,
                    episode.settled_at.isoformat() if episode.settled_at else None,
                    (episode.created_at or now).isoformat(),
                    json.dumps(episode.metadata or {}, ensure_ascii=False),
                ),
            )
        return episode.model_copy(update={"episode_id": episode_id, "created_at": episode.created_at or now})

    def purge_market(self, market_id: MarketId) -> int:
        """删除指定市场的所有 episode，用于"干净复现"实验起点。"""
        with self.database.connection() as conn:
            cursor = conn.execute(
                "DELETE FROM agent_episodes WHERE market_id = ?",
                (market_id.value,),
            )
            return cursor.rowcount or 0

    def list_similar(
        self,
        *,
        market_id: MarketId,
        regime: Optional[str] = None,
        industries: Optional[Iterable[str]] = None,
        pattern: Optional[str] = None,
        symbol: Optional[str] = None,
        limit: int = 5,
    ) -> List[EpisodeMemory]:
        clauses = ["market_id = ?", "outcome_label IS NOT NULL"]
        params: List[object] = [market_id.value]
        if regime:
            clauses.append("(regime = '' OR regime = ?)")
            params.append(regime)
        industries_list = [item for item in (industries or []) if item]
        if industries_list:
            clauses.append(
                "(industry = '' OR industry IN ({placeholders}))".format(
                    placeholders=",".join(["?"] * len(industries_list))
                )
            )
            params.extend(industries_list)
        if pattern:
            clauses.append("(pattern = '' OR pattern = ?)")
            params.append(pattern)
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        params.append(limit)
        sql = f"""
            SELECT episode_id, trade_date, symbol, industry, regime, pattern, stance,
                   horizon_days, bull_evidence_json, bear_evidence_json, invalidation_json,
                   realized_return, outcome_label, settled_at, created_at, metadata_json
              FROM agent_episodes
             WHERE {' AND '.join(clauses)}
          ORDER BY settled_at DESC, created_at DESC
             LIMIT ?
        """
        with self.database.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_episode(row) for row in rows]

    @staticmethod
    def _row_to_episode(row) -> EpisodeMemory:
        return EpisodeMemory(
            episode_id=row["episode_id"],
            trade_date=date.fromisoformat(row["trade_date"]),
            symbol=row["symbol"],
            industry=row["industry"] or "",
            regime=row["regime"] or "",
            pattern=row["pattern"] or "",
            stance=row["stance"],
            horizon_days=int(row["horizon_days"] or 0),
            bull_evidence=_loads_list(row["bull_evidence_json"]),
            bear_evidence=_loads_list(row["bear_evidence_json"]),
            invalidation_triggers=_loads_list(row["invalidation_json"]),
            realized_return=row["realized_return"],
            outcome_label=row["outcome_label"],
            settled_at=date.fromisoformat(row["settled_at"]) if row["settled_at"] else None,
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            metadata=_loads_dict(row["metadata_json"]),
        )


def _loads_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
        return [str(item) for item in value] if isinstance(value, list) else []
    except json.JSONDecodeError:
        return []


def _loads_dict(raw: Optional[str]) -> dict:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return dict(value) if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


class MemoryStore:
    """三层记忆的统一门面；一次回测对应一个实例。"""

    def __init__(
        self,
        *,
        belief_repository: BeliefRepository,
        episode_repository: EpisodeRepository,
        market_id: MarketId,
        dataset_id: str,
        run_id: str,
        working_buffer: int = 8,
    ) -> None:
        self.belief_repository = belief_repository
        self.episode_repository = episode_repository
        self.market_id = market_id
        self.dataset_id = dataset_id
        self.run_id = run_id
        # LLM 上下文 ring buffer（保留最近 K 个，控制 prompt 长度）
        self._working: Deque[PlanBundle] = deque(maxlen=working_buffer)
        # 完整历史，供 ReflectService 匹配每笔 round-trip 的 entry plan（不发给 LLM）
        self._full_history: List[PlanBundle] = []

    # ----- working ----------------------------------------------------
    def append_working(self, bundle: PlanBundle) -> None:
        self._working.append(bundle)
        self._full_history.append(bundle)

    def latest_plan(self) -> Optional[PlanBundle]:
        return self._working[-1] if self._working else None

    def iter_plans(self) -> Iterable[PlanBundle]:
        """返回完整历史，供 ReflectService 使用；LLM 上下文用 working_summary。"""
        return list(self._full_history)

    def working_summary(self, limit: int = 3) -> List[dict]:
        """给 LLM 消费的浓缩版工作记忆。"""
        summary: List[dict] = []
        for bundle in list(self._working)[-limit:]:
            summary.append(
                {
                    "date": bundle.plan.trade_date.isoformat(),
                    "regime": bundle.plan.regime_label,
                    "cash_bias": round(bundle.plan.cash_bias, 3),
                    "actions": [
                        {
                            "symbol": item.symbol,
                            "stance": item.final_stance,
                            "target_weight": round(item.target_weight, 3),
                        }
                        for item in bundle.plan.per_symbol
                        if item.final_stance not in {"pass", "watch"}
                    ][:6],
                }
            )
        return summary

    # ----- episodic ---------------------------------------------------
    def list_episodes(
        self,
        *,
        regime: Optional[str] = None,
        industries: Optional[Iterable[str]] = None,
        pattern: Optional[str] = None,
        symbol: Optional[str] = None,
        limit: int = 5,
    ) -> List[EpisodeMemory]:
        return self.episode_repository.list_similar(
            market_id=self.market_id,
            regime=regime,
            industries=industries,
            pattern=pattern,
            symbol=symbol,
            limit=limit,
        )

    def write_episode(self, episode: EpisodeMemory) -> EpisodeMemory:
        return self.episode_repository.upsert(
            episode,
            market_id=self.market_id,
            dataset_id=self.dataset_id,
            run_id=self.run_id,
        )

    # ----- reflective -------------------------------------------------
    def list_beliefs(
        self,
        *,
        industries: Optional[Iterable[str]] = None,
        limit: int = 6,
    ) -> List[ReflectionBelief]:
        industries_list = sorted({item for item in (industries or []) if item})
        try:
            return self.belief_repository.list_relevant(
                market_id=self.market_id,
                industries=industries_list or None,
                limit=limit,
            )
        except Exception:
            return []

    def write_belief(self, belief: ReflectionBelief) -> ReflectionBelief:
        return self.belief_repository.upsert(belief)
