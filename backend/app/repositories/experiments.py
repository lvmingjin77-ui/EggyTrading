from __future__ import annotations

import json
from datetime import datetime
from typing import List, Optional

from ..database import Database
from ..schemas import BacktestResponse, ExperimentDetail, ExperimentSummary, StrategyId


class ExperimentRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    def save_experiment(self, response: BacktestResponse) -> None:
        metrics = response.metrics.model_dump()
        experiment_name = self._resolve_experiment_name(response)
        with self.database.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, market_id, name, dataset_id, strategy_id, status, created_at, completed_at,
                    total_return, annual_return, max_drawdown, sharpe_ratio,
                    request_json, metrics_json, risk_report_json, robustness_report_json, agent_insight_json,
                    agent_decisions_json, market_contexts_json, risk_overlays_json, event_tags_json,
                    overlay_benchmark_json,
                    research_runs_json,
                    notes_json, equity_curve_json, trades_json, positions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.experiment_id,
                    response.request.market_id.value,
                    experiment_name,
                    response.request.dataset_id,
                    response.request.strategy_id.value,
                    "completed",
                    datetime.utcnow().isoformat(),
                    datetime.utcnow().isoformat(),
                    metrics["total_return"],
                    metrics["annual_return"],
                    metrics["max_drawdown"],
                    metrics["sharpe_ratio"],
                    response.request.model_dump_json(),
                    response.metrics.model_dump_json(),
                    response.risk_report.model_dump_json(),
                    response.robustness_report.model_dump_json(),
                    response.agent_insight.model_dump_json(),
                    json.dumps(
                        [item.model_dump(mode="json") for item in response.agent_decisions],
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        [item.model_dump(mode="json") for item in response.market_contexts],
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        [item.model_dump(mode="json") for item in response.risk_overlays],
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        [item.model_dump(mode="json") for item in response.event_tags],
                        ensure_ascii=False,
                    ),
                    response.overlay_benchmark.model_dump_json() if response.overlay_benchmark else "{}",
                    json.dumps(
                        {
                            "reflection_beliefs": [
                                item.model_dump(mode="json") for item in response.reflection_beliefs
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(response.notes, ensure_ascii=False),
                    json.dumps([point.model_dump(mode="json") for point in response.equity_curve], ensure_ascii=False),
                    json.dumps([trade.model_dump(mode="json") for trade in response.trades], ensure_ascii=False),
                    json.dumps([item.model_dump(mode="json") for item in response.latest_positions], ensure_ascii=False),
                ),
            )

    def _resolve_experiment_name(self, response: BacktestResponse) -> str:
        raw_name = (response.request.experiment_name or "").strip()
        if raw_name:
            return raw_name
        dataset_id = response.request.dataset_id
        strategy_id = response.request.strategy_id.value
        return f"{strategy_id} · {dataset_id}"

    def list_experiments(self, limit: int = 50, market_id: str | None = None) -> List[ExperimentSummary]:
        with self.database.connection() as conn:
            if market_id:
                rows = conn.execute(
                    """
                    SELECT experiment_id, market_id, name, dataset_id, strategy_id, created_at,
                           total_return, annual_return, max_drawdown, sharpe_ratio
                    FROM experiments
                    WHERE market_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (market_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT experiment_id, market_id, name, dataset_id, strategy_id, created_at,
                           total_return, annual_return, max_drawdown, sharpe_ratio
                    FROM experiments
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [
            ExperimentSummary(
                experiment_id=row["experiment_id"],
                market_id=row["market_id"],
                name=row["name"],
                dataset_id=row["dataset_id"],
                strategy_id=StrategyId(row["strategy_id"]),
                created_at=datetime.fromisoformat(row["created_at"]),
                total_return=row["total_return"],
                annual_return=row["annual_return"],
                max_drawdown=row["max_drawdown"],
                sharpe_ratio=row["sharpe_ratio"],
            )
            for row in rows
        ]

    def get_experiment(self, experiment_id: str) -> Optional[ExperimentDetail]:
        with self.database.connection() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
        if not row:
            return None
        risk_payload = json.loads(row["risk_report_json"]) if row["risk_report_json"] else {}
        robustness_payload = json.loads(row["robustness_report_json"]) if row["robustness_report_json"] else {}
        if not risk_payload:
            risk_payload = {
                "avg_position_count": 0.0,
                "peak_position_weight": 0.0,
                "turnover_ratio": 0.0,
                "liquidity_filtered_signals": 0,
                "listing_filtered_signals": 0,
                "limit_blocked_buys": 0,
                "limit_blocked_sells": 0,
                "one_price_blocked_buys": 0,
                "one_price_blocked_sells": 0,
                "weight_capped_orders": 0,
                "drawdown_windows": [],
            }
        if not robustness_payload:
            robustness_payload = {
                "in_sample_return": 0.0,
                "out_of_sample_return": 0.0,
                "full_period_benchmark_return": 0.0,
                "positive_months": 0,
                "negative_months": 0,
                "yearly_returns": [],
                "monthly_returns": [],
            }
        agent_payload = json.loads(row["agent_insight_json"]) if row["agent_insight_json"] else {}
        decisions_payload = json.loads(row["agent_decisions_json"]) if row["agent_decisions_json"] else []
        market_contexts_payload = json.loads(row["market_contexts_json"]) if row["market_contexts_json"] else []
        risk_overlays_payload = json.loads(row["risk_overlays_json"]) if row["risk_overlays_json"] else []
        event_tags_payload = json.loads(row["event_tags_json"]) if row["event_tags_json"] else []
        overlay_benchmark_payload = (
            json.loads(row["overlay_benchmark_json"]) if row["overlay_benchmark_json"] else {}
        )
        research_runs_raw = row["research_runs_json"] if "research_runs_json" in row.keys() else None
        try:
            research_runs_payload = json.loads(research_runs_raw) if research_runs_raw else {}
        except (TypeError, json.JSONDecodeError):
            research_runs_payload = {}
        reflection_payload = []
        if isinstance(research_runs_payload, dict):
            reflection_payload = research_runs_payload.get("reflection_beliefs") or []
        elif isinstance(research_runs_payload, list):
            reflection_payload = research_runs_payload
        if not agent_payload:
            agent_payload = {
                "headline": "历史实验尚无研究助手结论。",
                "summary": "该实验创建时尚未保存研究助手输出。",
                "strengths": [],
                "risks": [],
                "next_steps": [],
                "confidence": 0.0,
            }
        result = BacktestResponse.model_validate(
            {
                "experiment_id": row["experiment_id"],
                "request": json.loads(row["request_json"]),
                "metrics": json.loads(row["metrics_json"]),
                "risk_report": risk_payload,
                "robustness_report": robustness_payload,
                "agent_insight": agent_payload,
                "agent_decisions": decisions_payload,
                "market_contexts": market_contexts_payload,
                "risk_overlays": risk_overlays_payload,
                "event_tags": event_tags_payload,
                "overlay_benchmark": overlay_benchmark_payload or None,
                "equity_curve": json.loads(row["equity_curve_json"]),
                "trades": json.loads(row["trades_json"]),
                "latest_positions": json.loads(row["positions_json"]),
                "reflection_beliefs": reflection_payload,
                "notes": json.loads(row["notes_json"]),
            }
        )
        summary = ExperimentSummary(
            experiment_id=row["experiment_id"],
            market_id=row["market_id"],
            name=row["name"],
            dataset_id=row["dataset_id"],
            strategy_id=StrategyId(row["strategy_id"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            total_return=row["total_return"],
            annual_return=row["annual_return"],
            max_drawdown=row["max_drawdown"],
            sharpe_ratio=row["sharpe_ratio"],
        )
        return ExperimentDetail(summary=summary, result=result)

    def get_experiments(self, experiment_ids: List[str]) -> List[ExperimentDetail]:
        details: List[ExperimentDetail] = []
        for experiment_id in experiment_ids:
            detail = self.get_experiment(experiment_id)
            if detail is not None:
                details.append(detail)
        return details
