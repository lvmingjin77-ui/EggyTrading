from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import ensure_runtime_dirs, get_settings  # noqa: E402
from app.schemas import BacktestRequest, MarketId, StrategyId  # noqa: E402
from app.services.factory import build_services  # noqa: E402


DEFAULT_DATASET_ID = "tushare_2025_a_share_20260425_160455"


@dataclass(frozen=True)
class ExperimentCase:
    name: str
    start_date: str
    end_date: str
    parameters: dict[str, float]
    max_positions: int = 4
    agent_max_candidates: int = 8
    max_position_weight: float = 0.3
    max_gross_exposure: float = 0.95
    max_industry_weight: float = 0.45
    rebalance_interval: int = 5


CORE_PARAMETERS: dict[str, float] = {
    "lookback": 20,
    "short_window": 10,
    "long_window": 30,
    "vol_lookback": 20,
    "momentum_weight": 0.30,
    "trend_weight": 0.25,
    "low_vol_weight": 0.15,
    "turnover_weight": 0.12,
    "value_weight": 0.08,
    "size_weight": 0.04,
    "quality_weight": 0.16,
    "growth_weight": 0.12,
    "cashflow_weight": 0.08,
}

REPAIR_PARAMETERS: dict[str, float] = {
    **CORE_PARAMETERS,
    "lookback": 15,
    "momentum_weight": 0.22,
    "trend_weight": 0.18,
    "low_vol_weight": 0.18,
    "value_weight": 0.10,
    "quality_weight": 0.18,
    "growth_weight": 0.10,
    "cashflow_weight": 0.10,
}


def _suite_cases(suite: str) -> list[ExperimentCase]:
    if suite == "micro":
        return [
            ExperimentCase(
                name="micro_single_rebalance_apr_2025",
                start_date="2025-04-01",
                end_date="2025-04-09",
                parameters=REPAIR_PARAMETERS,
                rebalance_interval=20,
            )
        ]
    if suite == "smoke":
        return [
            ExperimentCase(
                name="smoke_apr_2025",
                start_date="2025-04-01",
                end_date="2025-04-30",
                parameters=REPAIR_PARAMETERS,
            )
        ]
    if suite == "apr_may":
        return [
            ExperimentCase(
                name="apr_may_2025",
                start_date="2025-04-01",
                end_date="2025-05-31",
                parameters=REPAIR_PARAMETERS,
            )
        ]
    if suite == "quarterly":
        return [
            ExperimentCase("q1_rebound_2025", "2025-01-02", "2025-03-31", REPAIR_PARAMETERS),
            ExperimentCase("q2_repair_2025", "2025-04-01", "2025-06-30", REPAIR_PARAMETERS),
            ExperimentCase("q3_rotation_2025", "2025-07-01", "2025-09-30", CORE_PARAMETERS),
            ExperimentCase("q4_late_2025", "2025-10-01", "2025-12-31", CORE_PARAMETERS),
        ]
    if suite == "full":
        return [
            ExperimentCase("full_2025", "2025-01-02", "2025-12-31", CORE_PARAMETERS),
        ]
    if suite == "full_repair":
        return [
            ExperimentCase("full_2025_repair", "2025-01-02", "2025-12-31", REPAIR_PARAMETERS),
        ]
    if suite == "cycle":
        return [
            *_suite_cases("quarterly"),
            *_suite_cases("full"),
        ]
    raise ValueError(f"unknown suite: {suite}")


def _build_request(
    *,
    case: ExperimentCase,
    dataset_id: str,
    tag: str,
    agent_model: str | None,
    reset_agent_memory: bool,
) -> BacktestRequest:
    return BacktestRequest(
        experiment_name=f"a_share_multi_agent::{tag}::{case.name}",
        market_id=MarketId.A_SHARE,
        dataset_id=dataset_id,
        strategy_id=StrategyId.MULTI_FACTOR,
        start_date=case.start_date,
        end_date=case.end_date,
        max_positions=case.max_positions,
        rebalance_interval=case.rebalance_interval,
        max_position_weight=case.max_position_weight,
        max_gross_exposure=case.max_gross_exposure,
        max_industry_weight=case.max_industry_weight,
        agent_max_candidates=case.agent_max_candidates,
        agent_model=agent_model,
        enable_agent_overlay=True,
        enable_holding_guard=True,
        enable_reflection=True,
        enable_belief_injection=True,
        reset_agent_memory=reset_agent_memory,
        parameters=case.parameters,
    )


def _summarize_response(response: Any) -> dict[str, Any]:
    overlay = response.overlay_benchmark
    decision_summaries = []
    fallback_count = 0
    for decision in response.agent_decisions:
        if decision.used_fallback:
            fallback_count += 1
        trace = decision.multi_agent_trace
        bottom_views = []
        if trace:
            for view in trace.bottom_signals:
                bottom_views.append(
                    {
                        "agent_id": view.agent_id,
                        "label": view.agent_label,
                        "cash_bias": view.cash_bias,
                        "confidence": view.confidence,
                        "position_count": view.position_count,
                        "in_market_ratio": view.in_market_ratio,
                        "virtual_alpha_30d": view.virtual_alpha_30d,
                        "virtual_return_30d": view.virtual_return_30d,
                        "stance_distribution": view.stance_distribution,
                        "top_picks": view.top_picks,
                    }
                )
        decision_summaries.append(
            {
                "date": decision.rebalance_date.isoformat(),
                "selected_symbols": decision.selected_symbols,
                "target_weights": decision.target_weights,
                "cash_weight": decision.portfolio_cash_weight,
                "confidence": decision.confidence,
                "used_fallback": decision.used_fallback,
                "fallback_reason": decision.fallback_reason,
                "summary": decision.summary,
                "market_view": decision.market_view,
                "regime_label": decision.regime_label,
                "constructor_notes": decision.constructor_notes,
                "top": {
                    "credibility_ranking": trace.credibility_ranking if trace else [],
                    "consensus_symbols": trace.consensus_symbols if trace else [],
                    "divergence_symbols": trace.divergence_symbols if trace else [],
                    "key_reasoning": trace.key_reasoning if trace else "",
                    "phase": trace.top_trace.phase if trace and trace.top_trace else "",
                    "replan_trigger": trace.top_trace.replan_trigger if trace and trace.top_trace else "",
                },
                "bottom_agents": bottom_views,
            }
        )

    metrics = response.metrics.model_dump(mode="json")
    risk_report = response.risk_report.model_dump(mode="json")
    robustness = response.robustness_report.model_dump(mode="json")
    baseline = overlay.baseline_metrics.model_dump(mode="json") if overlay else None
    overlay_summary = overlay.model_dump(mode="json") if overlay else None
    return {
        "experiment_id": response.experiment_id,
        "name": response.request.experiment_name,
        "period": {
            "start": response.request.start_date.isoformat() if response.request.start_date else None,
            "end": response.request.end_date.isoformat() if response.request.end_date else None,
        },
        "metrics": metrics,
        "baseline_metrics": baseline,
        "overlay_benchmark": overlay_summary,
        "risk_report": risk_report,
        "robustness_report": robustness,
        "decision_count": len(response.agent_decisions),
        "fallback_count": fallback_count,
        "trade_count": response.metrics.trade_count,
        "notes": response.notes,
        "agent_decisions": decision_summaries,
        "rebalance_executions": [
            item.model_dump(mode="json") for item in getattr(response, "rebalance_executions", [])
        ],
    }


def _write_report(payload: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"a_share_multi_agent_run_{payload['tag']}_{payload['started_at'].replace(':', '')}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real A-share multi-agent LLM backtest suites.")
    parser.add_argument(
        "--suite",
        choices=["micro", "smoke", "apr_may", "quarterly", "full", "full_repair", "cycle"],
        default="quarterly",
    )
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--agent-model", default=None)
    parser.add_argument("--keep-agent-memory", action="store_true")
    parser.add_argument("--require-no-fallback", action="store_true")
    parser.add_argument("--output-dir", default=str(BACKEND_DIR / "data" / "experiment_runs"))
    parser.add_argument("--case", default=None, help="Run only one case name from the selected suite.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started_at = datetime.now().isoformat(timespec="seconds")
    settings = get_settings()
    ensure_runtime_dirs(settings)
    services = build_services(settings)

    cases = _suite_cases(args.suite)
    if args.case:
        cases = [case for case in cases if case.name == args.case]
        if not cases:
            raise ValueError(f"case not found in suite {args.suite}: {args.case}")

    summaries: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] running {case.name} {case.start_date}..{case.end_date}", flush=True)
        request = _build_request(
            case=case,
            dataset_id=args.dataset_id,
            tag=args.tag,
            agent_model=args.agent_model,
            reset_agent_memory=not args.keep_agent_memory,
        )
        response = services.backtest_service.run(request)
        summary = _summarize_response(response)
        summary["case"] = case.name
        summaries.append(summary)
        metrics = summary["metrics"]
        print(
            "[done] "
            f"{case.name} id={summary['experiment_id']} "
            f"annual={metrics['annual_return']:.2%} "
            f"total={metrics['total_return']:.2%} "
            f"mdd={metrics['max_drawdown']:.2%} "
            f"fallbacks={summary['fallback_count']}",
            flush=True,
        )

    payload = {
        "tag": args.tag,
        "suite": args.suite,
        "dataset_id": args.dataset_id,
        "started_at": started_at,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "cases": summaries,
    }
    report_path = _write_report(payload, Path(args.output_dir))
    print(f"[report] {report_path}", flush=True)
    if args.require_no_fallback:
        fallback_cases = [case for case in summaries if case["fallback_count"]]
        if fallback_cases:
            labels = ", ".join(f"{case['case']}={case['fallback_count']}" for case in fallback_cases)
            raise RuntimeError(f"fallback used in required-clean run: {labels}; report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
