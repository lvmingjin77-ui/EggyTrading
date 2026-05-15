from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _load_run(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _case_scorecard(case: dict[str, Any]) -> dict[str, Any]:
    metrics = case["metrics"]
    baseline = case.get("baseline_metrics") or {}
    overlay = case.get("overlay_benchmark") or {}
    agent_adoption = Counter()
    agent_open_counts = Counter()
    agent_watch_counts = Counter()
    all_cash_count = 0
    high_divergence_count = 0
    selected_not_in_bottom_top_picks = 0

    for decision in case.get("agent_decisions", []):
        selected = set(decision.get("selected_symbols") or [])
        if not selected:
            all_cash_count += 1
        top = decision.get("top") or {}
        if top.get("divergence_symbols"):
            high_divergence_count += 1

        bottom_pick_map: dict[str, set[str]] = defaultdict(set)
        for bottom in decision.get("bottom_agents") or []:
            agent_id = bottom.get("agent_id", "")
            for pick in bottom.get("top_picks") or []:
                symbol = pick.get("symbol")
                stance = pick.get("final_stance")
                if not symbol:
                    continue
                bottom_pick_map[agent_id].add(symbol)
                if stance in {"open", "add", "hold"}:
                    agent_open_counts[agent_id] += 1
                if stance in {"watch", "pass", "reduce", "exit"}:
                    agent_watch_counts[agent_id] += 1
            for symbol in selected & bottom_pick_map[agent_id]:
                agent_adoption[agent_id] += 1

        bottom_union = set().union(*bottom_pick_map.values()) if bottom_pick_map else set()
        selected_not_in_bottom_top_picks += len(selected - bottom_union)

    return {
        "case": case.get("case"),
        "experiment_id": case.get("experiment_id"),
        "period": case.get("period"),
        "metrics": metrics,
        "baseline_total_return": baseline.get("total_return"),
        "baseline_annual_return": baseline.get("annual_return"),
        "baseline_max_drawdown": baseline.get("max_drawdown"),
        "annual_return_delta": overlay.get("annual_return_delta"),
        "total_return_delta": overlay.get("total_return_delta"),
        "max_drawdown_delta": overlay.get("max_drawdown_delta"),
        "fallback_count": case.get("fallback_count", 0),
        "decision_count": case.get("decision_count", 0),
        "trade_count": case.get("trade_count", 0),
        "all_cash_count": all_cash_count,
        "high_divergence_count": high_divergence_count,
        "selected_not_in_bottom_top_picks": selected_not_in_bottom_top_picks,
        "agent_adoption": dict(agent_adoption),
        "agent_open_counts": dict(agent_open_counts),
        "agent_watch_counts": dict(agent_watch_counts),
    }


def _diagnose(scorecards: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[str] = []
    strengths: list[str] = []
    full = next((item for item in scorecards if item["case"] == "full_2025"), None)
    evaluated = full or (scorecards[-1] if scorecards else None)

    if evaluated:
        metrics = evaluated["metrics"]
        if metrics["annual_return"] >= 0.30:
            strengths.append("主评价窗口年化收益率达到 30% 阈值。")
        else:
            issues.append("主评价窗口年化收益率未达到 30%，需要继续改进 bottom alpha 与 top 配置。")
        if metrics["max_drawdown"] < -0.20:
            issues.append("主评价窗口最大回撤超过 20%，top 风险预算或 bottom 失效退出需要重审。")
        if evaluated.get("annual_return_delta") is not None and evaluated["annual_return_delta"] < 0:
            issues.append("agent overlay 年化收益低于规则基线，top 未能有效利用 bottom 信息。")
        if evaluated.get("fallback_count", 0):
            issues.append("存在 fallback 决策，实验不能作为真实 LLM 策略结论。")

    for card in scorecards:
        if card["decision_count"] and card["all_cash_count"] / card["decision_count"] > 0.35:
            issues.append(f"{card['case']} 空仓决策比例偏高，bottom 或 top 仍可能过度保守。")
        if card["decision_count"] and card["selected_not_in_bottom_top_picks"] > card["decision_count"]:
            issues.append(f"{card['case']} top 选股与 bottom top-picks 脱节，需要检查裁决链路。")
        adoption = card.get("agent_adoption") or {}
        if adoption:
            dominant_agent, dominant_count = max(adoption.items(), key=lambda item: item[1])
            total = sum(adoption.values())
            if total and dominant_count / total > 0.70:
                issues.append(f"{card['case']} top 过度依赖 {dominant_agent}，异质 agent 信息利用不足。")

    return {
        "stop_criteria": {
            "annual_return_30pct": bool(evaluated and evaluated["metrics"]["annual_return"] >= 0.30),
            "max_drawdown_within_20pct": bool(evaluated and evaluated["metrics"]["max_drawdown"] >= -0.20),
            "no_fallback": bool(evaluated and evaluated.get("fallback_count", 0) == 0),
            "beats_rule_baseline": bool(
                evaluated
                and evaluated.get("annual_return_delta") is not None
                and evaluated["annual_return_delta"] >= 0
            ),
        },
        "strengths": strengths,
        "issues": issues,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze A-share multi-agent experiment run reports.")
    parser.add_argument("run_report", help="Path to run_a_share_multi_agent_experiments JSON output.")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run = _load_run(Path(args.run_report))
    scorecards = [_case_scorecard(case) for case in run.get("cases", [])]
    payload = {
        "source_report": str(Path(args.run_report).resolve()),
        "suite": run.get("suite"),
        "dataset_id": run.get("dataset_id"),
        "scorecards": scorecards,
        "diagnosis": _diagnose(scorecards),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
