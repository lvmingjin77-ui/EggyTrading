from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha1
from typing import List, Optional

from ..database import Database
from ..schemas import MarketId, ReflectionBelief


class BeliefRepository:
    """持久化 Post-hoc Reflection 产生的 belief。

    为避免同一条经验反复入库，按 (market_id, scope, regime, industry, pattern, lesson)
    的确定性哈希作为 belief_id：重复命中会做 support_count 自增与 avg/win_rate 滑动更新。
    """

    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def build_belief_id(
        *,
        market_id: str,
        scope: str,
        regime: Optional[str],
        industry: Optional[str],
        pattern: str,
        lesson: str,
    ) -> str:
        raw = "||".join(
            [
                market_id or "",
                scope or "",
                regime or "",
                industry or "",
                pattern or "",
                lesson.strip().lower()[:240],
            ]
        )
        return sha1(raw.encode("utf-8")).hexdigest()[:24]

    def upsert(self, belief: ReflectionBelief) -> ReflectionBelief:
        now = datetime.utcnow()
        belief_id = belief.belief_id or self.build_belief_id(
            market_id=belief.market_id.value,
            scope=belief.scope,
            regime=belief.regime,
            industry=belief.industry,
            pattern=belief.pattern,
            lesson=belief.lesson,
        )
        with self.database.connection() as conn:
            row = conn.execute(
                "SELECT support_count, avg_return, win_rate, created_at FROM agent_beliefs WHERE belief_id = ?",
                (belief_id,),
            ).fetchone()
            metadata_json = json.dumps(belief.metadata or {}, ensure_ascii=False)
            if row is None:
                conn.execute(
                    """
                    INSERT INTO agent_beliefs (
                        belief_id, market_id, scope, regime, industry, pattern, lesson,
                        support_count, avg_return, win_rate, created_at, last_seen_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        belief_id,
                        belief.market_id.value,
                        belief.scope,
                        belief.regime,
                        belief.industry,
                        belief.pattern,
                        belief.lesson,
                        max(1, belief.support_count),
                        float(belief.avg_return),
                        float(belief.win_rate),
                        now.isoformat(),
                        now.isoformat(),
                        metadata_json,
                    ),
                )
                return belief.model_copy(
                    update={
                        "belief_id": belief_id,
                        "created_at": now,
                        "last_seen_at": now,
                    }
                )

            prev_support = int(row["support_count"]) or 1
            new_support = prev_support + max(1, belief.support_count)
            prev_avg = float(row["avg_return"] or 0.0)
            prev_wr = float(row["win_rate"] or 0.0)
            new_avg = (prev_avg * prev_support + belief.avg_return * belief.support_count) / max(
                new_support, 1
            )
            new_wr = (prev_wr * prev_support + belief.win_rate * belief.support_count) / max(
                new_support, 1
            )
            conn.execute(
                """
                UPDATE agent_beliefs
                   SET support_count = ?,
                       avg_return = ?,
                       win_rate = ?,
                       last_seen_at = ?,
                       metadata_json = ?
                 WHERE belief_id = ?
                """,
                (
                    new_support,
                    round(new_avg, 6),
                    round(new_wr, 6),
                    now.isoformat(),
                    metadata_json,
                    belief_id,
                ),
            )
            created_at = row["created_at"]
            return belief.model_copy(
                update={
                    "belief_id": belief_id,
                    "support_count": new_support,
                    "avg_return": round(new_avg, 6),
                    "win_rate": round(new_wr, 6),
                    "created_at": datetime.fromisoformat(created_at) if created_at else now,
                    "last_seen_at": now,
                }
            )

    def purge_market(self, market_id: MarketId) -> int:
        """删除指定市场的所有 belief，用于"干净复现"实验起点。"""
        with self.database.connection() as conn:
            cursor = conn.execute(
                "DELETE FROM agent_beliefs WHERE market_id = ?",
                (market_id.value,),
            )
            return cursor.rowcount or 0

    def list_relevant(
        self,
        *,
        market_id: MarketId,
        regimes: Optional[List[str]] = None,
        industries: Optional[List[str]] = None,
        limit: int = 12,
    ) -> List[ReflectionBelief]:
        clauses = ["market_id = ?"]
        params: List[object] = [market_id.value]
        if regimes:
            clauses.append(
                "(regime IS NULL OR regime IN ({placeholders}))".format(
                    placeholders=",".join(["?"] * len(regimes))
                )
            )
            params.extend(regimes)
        if industries:
            clauses.append(
                "(industry IS NULL OR industry IN ({placeholders}))".format(
                    placeholders=",".join(["?"] * len(industries))
                )
            )
            params.extend(industries)
        where_sql = " AND ".join(clauses)
        params.append(limit)
        sql = f"""
            SELECT belief_id, market_id, scope, regime, industry, pattern, lesson,
                   support_count, avg_return, win_rate, created_at, last_seen_at, metadata_json
              FROM agent_beliefs
             WHERE {where_sql}
          ORDER BY support_count DESC, last_seen_at DESC
             LIMIT ?
        """
        with self.database.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_belief(row) for row in rows]

    def _row_to_belief(self, row) -> ReflectionBelief:
        metadata = {}
        raw_metadata = row["metadata_json"] or "{}"
        try:
            parsed = json.loads(raw_metadata)
            if isinstance(parsed, dict):
                metadata = parsed
        except json.JSONDecodeError:
            metadata = {}
        market_id_value = row["market_id"] or MarketId.US_STOCK.value
        try:
            market_id = MarketId(market_id_value)
        except ValueError:
            market_id = MarketId.US_STOCK
        return ReflectionBelief(
            belief_id=row["belief_id"],
            market_id=market_id,
            scope=row["scope"] or "general",
            regime=row["regime"],
            industry=row["industry"],
            pattern=row["pattern"] or "",
            lesson=row["lesson"],
            support_count=int(row["support_count"] or 0),
            avg_return=float(row["avg_return"] or 0.0),
            win_rate=float(row["win_rate"] or 0.0),
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            last_seen_at=datetime.fromisoformat(row["last_seen_at"]) if row["last_seen_at"] else None,
            metadata=metadata,
        )
