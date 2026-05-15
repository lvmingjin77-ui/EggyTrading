from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, List, Optional

from ..repositories.beliefs import BeliefRepository
from ..schemas import (
    AgentDecisionRecord,
    BacktestRequest,
    DatasetBundle,
    MarketId,
    ReflectionBelief,
    TradeRecord,
)


@dataclass
class _PositionTrade:
    symbol: str
    open_date: date
    close_date: date
    open_price: float
    close_price: float
    quantity: int
    pnl: float
    return_rate: float


class USReflectionAgent:
    """Phase 1: 回测结束后对已闭环的交易做事后归因，沉淀到 agent_beliefs。

    不依赖外部 LLM：用 regime + industry + trade outcome + thesis status 做规则化标签化。
    这样即便 LLM 关闭或失败，回测也能稳定产出 belief。
    """

    POSITIVE_LESSONS = {
        "uptrend_momentum": "在 uptrend_momentum 模式下持仓带来了正 alpha，需要加强延续信号的识别。",
        "uptrend_pullback": "uptrend_pullback 并未破坏趋势，回撤后继续持有仍能跑赢。",
        "downtrend_rebound": "下行趋势中的反弹成功兑现，但注意仅对确认转折的结构有效。",
    }

    NEGATIVE_LESSONS = {
        "downtrend_momentum": "在 downtrend_momentum 中入场亏损明显，应优先触发 invalidation 并退出。",
        "uptrend_pullback": "当 uptrend_pullback 深度超预期时，要警惕结构破坏，不要盲目加仓。",
        "range_bound": "range_bound 下持有性价比低，需要更严格的催化剂证据。",
    }

    def build_and_persist(
        self,
        *,
        request: BacktestRequest,
        bundle: DatasetBundle,
        trades: List[TradeRecord],
        decisions: List[AgentDecisionRecord],
        belief_repository: BeliefRepository,
    ) -> List[ReflectionBelief]:
        if not request.enable_reflection:
            return []
        closed_trades = self._match_round_trips(trades)
        if not closed_trades:
            return []
        decision_regime_timeline = self._build_regime_timeline(decisions)
        beliefs: Dict[str, ReflectionBelief] = {}
        for trade in closed_trades:
            industry = self._industry_for(bundle=bundle, symbol=trade.symbol)
            regime = self._regime_for(decision_regime_timeline, trade.open_date)
            lesson_key, lesson_text = self._describe_outcome(trade=trade, regime=regime)
            scope = "trade_outcome"
            raw_belief = ReflectionBelief(
                belief_id="",
                market_id=MarketId(request.market_id.value) if isinstance(request.market_id, MarketId) else MarketId.US_STOCK,
                scope=scope,
                regime=regime,
                industry=industry,
                pattern=lesson_key,
                lesson=lesson_text,
                support_count=1,
                avg_return=round(trade.return_rate, 6),
                win_rate=1.0 if trade.return_rate > 0 else 0.0,
                created_at=datetime.utcnow(),
                last_seen_at=datetime.utcnow(),
                metadata={
                    "symbol": trade.symbol,
                    "open_date": trade.open_date.isoformat(),
                    "close_date": trade.close_date.isoformat(),
                    "pnl": round(trade.pnl, 2),
                },
            )
            stored = belief_repository.upsert(raw_belief)
            beliefs[stored.belief_id] = stored
        return list(beliefs.values())

    def _match_round_trips(self, trades: List[TradeRecord]) -> List[_PositionTrade]:
        """FIFO 匹配买卖对以还原仓位的闭环 PnL。"""
        queue: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        closed: List[_PositionTrade] = []
        for trade in sorted(trades, key=lambda item: (item.trade_date, 0 if item.side == "BUY" else 1)):
            if trade.quantity <= 0:
                continue
            if trade.side.upper() == "BUY":
                queue[trade.symbol].append(
                    {
                        "date": trade.trade_date,
                        "price": trade.price,
                        "remaining": trade.quantity,
                    }
                )
                continue
            if trade.side.upper() != "SELL":
                continue
            remaining_sell = trade.quantity
            while remaining_sell > 0 and queue[trade.symbol]:
                lot = queue[trade.symbol][0]
                take = min(remaining_sell, lot["remaining"])
                pnl = (trade.price - lot["price"]) * take
                return_rate = (trade.price / lot["price"] - 1) if lot["price"] > 0 else 0.0
                closed.append(
                    _PositionTrade(
                        symbol=trade.symbol,
                        open_date=lot["date"],
                        close_date=trade.trade_date,
                        open_price=lot["price"],
                        close_price=trade.price,
                        quantity=take,
                        pnl=round(pnl, 4),
                        return_rate=round(return_rate, 6),
                    )
                )
                lot["remaining"] -= take
                remaining_sell -= take
                if lot["remaining"] <= 0:
                    queue[trade.symbol].pop(0)
        return closed

    def _build_regime_timeline(
        self,
        decisions: List[AgentDecisionRecord],
    ) -> List[tuple[date, str]]:
        timeline: List[tuple[date, str]] = []
        for decision in decisions:
            label = (decision.regime_label or "").strip().lower() or "unknown"
            timeline.append((decision.rebalance_date, label))
        timeline.sort(key=lambda item: item[0])
        return timeline

    def _regime_for(
        self,
        timeline: List[tuple[date, str]],
        open_date: date,
    ) -> Optional[str]:
        last_regime: Optional[str] = None
        for decision_date, label in timeline:
            if decision_date <= open_date:
                last_regime = label
            else:
                break
        return last_regime

    def _industry_for(self, *, bundle: DatasetBundle, symbol: str) -> Optional[str]:
        instrument = bundle.instruments.get(symbol)
        if instrument is None:
            return None
        industry = (instrument.industry or "").strip()
        return industry or None

    def _describe_outcome(
        self,
        *,
        trade: _PositionTrade,
        regime: Optional[str],
    ) -> tuple[str, str]:
        r = trade.return_rate
        holding_days = max((trade.close_date - trade.open_date).days, 1)
        if r > 0.05:
            pattern = "winner_sustained"
            lesson = (
                f"{regime or 'unknown'} regime 下该类交易 {holding_days} 天内跑赢 {r*100:.1f}%，"
                "可将该成功模式归纳为可复用的 edge。"
            )
        elif r > 0.0:
            pattern = "winner_small"
            lesson = (
                f"{regime or 'unknown'} regime 下取得温和正收益 {r*100:.1f}%，"
                "但需要判断是否覆盖成本与机会成本。"
            )
        elif r > -0.05:
            pattern = "loser_controlled"
            lesson = (
                f"{regime or 'unknown'} regime 下亏损 {abs(r)*100:.1f}%，"
                "止损纪律生效但入场逻辑需要复盘。"
            )
        else:
            pattern = "loser_breakdown"
            lesson = (
                f"{regime or 'unknown'} regime 下亏损扩大到 {abs(r)*100:.1f}%，"
                "说明 invalidation 未被及时触发，需要加强 holding guard 规则。"
            )
        return pattern, lesson
