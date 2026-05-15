"""ReflectService：回测结束后把每笔 round-trip 与当时的 Plan 对齐，生成 episode 与 belief。

原则：
- 只在 trade 实际落地后写 episode（避免对"从未成交的意图"学教训）。
- belief 必须**区分 win/loss**：同一 (regime,industry,pattern) 里赢笔和亏笔各自成条，
  lesson 带上"最常出现的 key_evidence"与"胜率/均持仓/均收益"，避免"X 型 thesis 倾向 profitable"
  这类只有方向没有情形的死 belief。
- 单股/单轮回测也能看见学习信号：阈值设为 2，够形成一个共性画像即落地。
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from datetime import date
from typing import Dict, Iterable, List, Optional, Tuple

from ...schemas import AgentDecisionRecord, MarketId, ReflectionBelief, TradeRecord
from .contracts import DualThesis, EpisodeMemory, PlanBundle
from .memory import MemoryStore


class ReflectService:
    EPISODE_THRESHOLD = 2
    TOP_EVIDENCE_K = 2

    def reflect(
        self,
        *,
        memory: MemoryStore,
        trades: List[TradeRecord],
        agent_decisions: List[AgentDecisionRecord],
        plan_bundles: List[PlanBundle],
    ) -> List[ReflectionBelief]:
        if not plan_bundles:
            return []
        plan_map = {bundle.plan.trade_date: bundle for bundle in plan_bundles}
        decision_map = {record.rebalance_date: record for record in agent_decisions}

        round_trips = _build_round_trips(trades)
        new_episodes: List[EpisodeMemory] = []
        for trip in round_trips:
            bundle = _find_plan_for_entry(plan_map, trip.entry_date)
            if bundle is None:
                continue
            dual = _find_dual(bundle.plan.per_symbol, trip.symbol)
            if dual is None:
                continue
            decision = decision_map.get(bundle.plan.trade_date)
            industry = _industry_from_decision(decision, trip.symbol) or _industry_from_observation(bundle, trip.symbol)
            pattern = _pattern_from_bundle(bundle, trip.symbol)
            episode = EpisodeMemory(
                episode_id="",
                trade_date=bundle.plan.trade_date,
                symbol=trip.symbol,
                industry=industry or "",
                regime=bundle.plan.regime_label,
                pattern=pattern,
                stance=dual.final_stance,
                horizon_days=dual.horizon_days,
                bull_evidence=list(dual.bull.key_evidence),
                bear_evidence=list(dual.bear.key_evidence),
                invalidation_triggers=list(dual.invalidation_triggers),
                realized_return=round(trip.realized_return, 4),
                outcome_label=_label_outcome(trip.realized_return),
                settled_at=trip.exit_date,
                metadata={"holding_days": trip.holding_days},
            )
            memory.write_episode(episode)
            new_episodes.append(episode)

        if not new_episodes:
            return []
        return _promote_beliefs(new_episodes, memory.market_id, memory)


# ======================================================================
# 支持函数
# ======================================================================

class _RoundTrip:
    __slots__ = ("symbol", "entry_date", "exit_date", "realized_return", "holding_days")

    def __init__(
        self,
        *,
        symbol: str,
        entry_date: date,
        exit_date: date,
        realized_return: float,
        holding_days: int,
    ) -> None:
        self.symbol = symbol
        self.entry_date = entry_date
        self.exit_date = exit_date
        self.realized_return = realized_return
        self.holding_days = holding_days


def _build_round_trips(trades: List[TradeRecord]) -> List[_RoundTrip]:
    """用 FIFO 近似匹配 BUY/SELL，得到一条条 round-trip。"""
    trips: List[_RoundTrip] = []
    opens: Dict[str, List[Tuple[date, float, int]]] = defaultdict(list)
    for trade in sorted(trades, key=lambda item: item.trade_date):
        if trade.side == "BUY":
            opens[trade.symbol].append((trade.trade_date, trade.price, trade.quantity))
        elif trade.side == "SELL":
            remaining = trade.quantity
            while remaining > 0 and opens.get(trade.symbol):
                entry_date, entry_price, entry_qty = opens[trade.symbol][0]
                matched = min(remaining, entry_qty)
                realized_return = (trade.price - entry_price) / entry_price if entry_price > 0 else 0.0
                trips.append(
                    _RoundTrip(
                        symbol=trade.symbol,
                        entry_date=entry_date,
                        exit_date=trade.trade_date,
                        realized_return=realized_return,
                        holding_days=max(0, (trade.trade_date - entry_date).days),
                    )
                )
                remaining -= matched
                if matched >= entry_qty:
                    opens[trade.symbol].pop(0)
                else:
                    opens[trade.symbol][0] = (entry_date, entry_price, entry_qty - matched)
    return trips


def _find_plan_for_entry(plan_map: Dict[date, PlanBundle], entry_date: date) -> Optional[PlanBundle]:
    """找到产生该仓位开仓意图的最近 Plan（回测中仓位在决策日之后一个交易日成交）。"""
    closest: Optional[PlanBundle] = None
    for bundle_date, bundle in plan_map.items():
        if bundle_date > entry_date:
            continue
        if closest is None or bundle_date > closest.plan.trade_date:
            closest = bundle
    return closest


def _find_dual(duals: List[DualThesis], symbol: str) -> Optional[DualThesis]:
    for dual in duals:
        if dual.symbol == symbol:
            return dual
    return None


def _industry_from_decision(decision: Optional[AgentDecisionRecord], symbol: str) -> str:
    if decision is None:
        return ""
    for candidate in decision.candidate_signals:
        if candidate.symbol == symbol:
            return candidate.industry or ""
    return ""


def _industry_from_observation(bundle: PlanBundle, symbol: str) -> str:
    for holding in bundle.observation.holdings:
        if holding.symbol == symbol:
            return holding.industry
    for opportunity in bundle.observation.opportunities:
        if opportunity.symbol == symbol:
            return opportunity.industry
    return ""


def _pattern_from_bundle(bundle: PlanBundle, symbol: str) -> str:
    for opp in bundle.observation.opportunities:
        if opp.symbol == symbol:
            return f"{opp.trend_tag}::{opp.event_readiness}"
    for holding in bundle.observation.holdings:
        if holding.symbol == symbol:
            return f"{holding.trend_tag}::held"
    return ""


def _label_outcome(return_rate: float) -> str:
    if return_rate >= 0.02:
        return "win"
    if return_rate <= -0.02:
        return "loss"
    return "flat"


def _promote_beliefs(
    episodes: List[EpisodeMemory],
    market_id: MarketId,
    memory: MemoryStore,
) -> List[ReflectionBelief]:
    """按 (regime, industry, pattern, outcome_label) 聚合，win / loss 分别成 belief。

    - 同 bucket 下再做一遍 stance 级 refine，让"hold 赢"和"open 赢"分开；
    - lesson 必须带"共性 bull evidence"或"共性 invalidation"，否则对下一轮决策没有信息量。
    """
    groups: Dict[Tuple[str, str, str, str, str], List[EpisodeMemory]] = defaultdict(list)
    for episode in episodes:
        if not episode.outcome_label:
            continue
        key = (
            episode.regime or "",
            episode.industry or "",
            episode.pattern or "",
            episode.stance or "",
            episode.outcome_label,
        )
        groups[key].append(episode)

    written: List[ReflectionBelief] = []
    for (regime, industry, pattern, stance, outcome), items in groups.items():
        if len(items) < ReflectService.EPISODE_THRESHOLD:
            continue
        returns = [item.realized_return or 0.0 for item in items]
        avg_return = statistics.mean(returns)
        win_rate = sum(1 for value in returns if value > 0) / len(returns)
        if abs(avg_return) < 0.01 and outcome == "flat":
            continue
        lesson = _compose_lesson(
            regime=regime,
            industry=industry,
            pattern=pattern,
            stance=stance,
            outcome=outcome,
            items=items,
            avg_return=avg_return,
            win_rate=win_rate,
        )
        belief = ReflectionBelief(
            belief_id="",
            market_id=market_id,
            scope="pattern_outcome",
            regime=regime or None,
            industry=industry or None,
            pattern=pattern,
            lesson=lesson,
            support_count=len(items),
            avg_return=round(avg_return, 4),
            win_rate=round(win_rate, 4),
            metadata={
                "sample_size": len(items),
                "stance": stance,
                "outcome": outcome,
                "median_holding_days": _median_holding_days(items),
            },
        )
        written.append(memory.write_belief(belief))
    return written


def _compose_lesson(
    *,
    regime: str,
    industry: str,
    pattern: str,
    stance: str,
    outcome: str,
    items: List[EpisodeMemory],
    avg_return: float,
    win_rate: float,
) -> str:
    """人话版 belief：带共性证据 + 典型持仓时长，而不是只有'倾向 profitable'。"""
    regime_txt = regime or "任意"
    industry_txt = industry or "行业未知"
    pattern_txt = pattern or "通用"
    hold_d = _median_holding_days(items)
    sample_n = len(items)
    if outcome == "win":
        top_ev = _top_evidence(item.bull_evidence for item in items)
        ev_txt = "；".join(top_ev) if top_ev else "无共性证据"
        return (
            f"[WIN] 在 {regime_txt} / {industry_txt} / {pattern_txt} 形态下，{stance} 型 thesis "
            f"平均 {avg_return*100:+.1f}%，胜率 {win_rate*100:.0f}%（n={sample_n}，中位持仓 {hold_d}d）。"
            f"共性赢笔证据：{ev_txt}。若下一次再见同类情形可沿用。"
        )
    if outcome == "loss":
        top_bear = _top_evidence(item.bear_evidence for item in items)
        top_inv = _top_evidence(item.invalidation_triggers for item in items)
        bear_txt = "；".join(top_bear) if top_bear else "无明显 bear 证据"
        inv_txt = "；".join(top_inv) if top_inv else "未命名 invalidation"
        return (
            f"[LOSS] 在 {regime_txt} / {industry_txt} / {pattern_txt} 形态下，{stance} 型 thesis "
            f"平均 {avg_return*100:+.1f}%，胜率 {win_rate*100:.0f}%（n={sample_n}，中位持仓 {hold_d}d）。"
            f"当时忽视的 bear：{bear_txt}；更早应触发的 invalidation：{inv_txt}。"
            f"下次遇同类情形应提高 bear.confidence 或直接 watch。"
        )
    return (
        f"[FLAT] 在 {regime_txt} / {industry_txt} / {pattern_txt} 形态下，{stance} 型 thesis "
        f"均值 {avg_return*100:+.1f}%，胜率 {win_rate*100:.0f}%（n={sample_n}，中位持仓 {hold_d}d），"
        f"收益不显著，不值得重仓；考虑缩短 horizon 或仅部分仓位参与。"
    )


def _top_evidence(iter_of_lists: Iterable[List[str]]) -> List[str]:
    counter: Counter[str] = Counter()
    for group in iter_of_lists:
        for item in group or []:
            text = str(item).strip()
            if text:
                counter[text] += 1
    return [text for text, _count in counter.most_common(ReflectService.TOP_EVIDENCE_K)]


def _median_holding_days(items: List[EpisodeMemory]) -> int:
    values: List[int] = []
    for item in items:
        meta = item.metadata or {}
        raw = meta.get("holding_days")
        try:
            if raw is not None:
                values.append(int(raw))
        except (TypeError, ValueError):
            continue
    if not values:
        return 0
    values.sort()
    return int(values[len(values) // 2])
