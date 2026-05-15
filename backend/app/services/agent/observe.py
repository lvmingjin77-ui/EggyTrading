"""ObserveService：把行情/事件/组合状态压成一份结构化日观察。

确定性逻辑，不调用 LLM。做的事：
- 根据 market context 算一个 regime 提示
- 为每个持仓算：持有天数、浮盈、从峰值的回撤、均线位置、趋势标签、近期事件得分
- 为每个候选算：排名分、趋势标签、leadership/quality/valuation/event 状态、crowding 风险
- 与上一份观察对比，列出"自上次以来的新事件"（避免 LLM 重看陈年事件）
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from statistics import pstdev
from typing import Dict, List, Mapping, Optional, Sequence

from ...schemas import (
    CandidateSignal,
    DailyBar,
    DatasetBundle,
    DatasetEventRecord,
    FinancialIndicatorRecord,
    MarketContextSnapshot,
)
from .contracts import (
    DailyObservation,
    EventObservation,
    HoldingObservation,
    MarketTrajectory,
    MomentumFeatures,
    OpportunityObservation,
    PortfolioSnapshotV2,
    PriorPlanReview,
)


class ObserveService:
    def __init__(self, *, event_lookback_days: int = 21) -> None:
        self.event_lookback_days = event_lookback_days

    def observe(
        self,
        *,
        trade_date: date,
        current_index: int,
        bundle: DatasetBundle,
        candidate_signals: List[CandidateSignal],
        market_context: MarketContextSnapshot,
        portfolio_state: Mapping[str, object],
        previous_observation: Optional[DailyObservation] = None,
        entry_dates: Mapping[str, date] | None = None,
        last_thesis_by_symbol: Mapping[str, "_HoldingThesisView"] | None = None,
        prior_plan_review: Optional[PriorPlanReview] = None,
    ) -> DailyObservation:
        entry_dates = entry_dates or {}
        last_thesis_by_symbol = last_thesis_by_symbol or {}

        portfolio = self._portfolio_snapshot(portfolio_state)
        incumbent_map = {
            str(item.get("symbol")): item
            for item in (portfolio_state.get("positions") or [])
            if isinstance(item, dict) and item.get("symbol")
        }

        candidate_index = {signal.symbol: signal for signal in candidate_signals}
        holdings: List[HoldingObservation] = []
        opportunities: List[OpportunityObservation] = []

        for symbol, info in incumbent_map.items():
            signal = candidate_index.get(symbol)
            industry = (
                bundle.instruments[symbol].industry
                if symbol in bundle.instruments
                else (signal.industry if signal else "")
            )
            holding_obs = self._build_holding(
                symbol=symbol,
                industry=industry,
                position_info=info,
                signal=signal,
                current_index=current_index,
                bundle=bundle,
                trade_date=trade_date,
                entry_date=entry_dates.get(symbol),
                last_thesis=last_thesis_by_symbol.get(symbol),
            )
            if holding_obs is not None:
                holdings.append(holding_obs)

        for signal in candidate_signals:
            if signal.symbol in incumbent_map:
                continue
            opp = self._build_opportunity(
                signal=signal,
                current_index=current_index,
                bundle=bundle,
                trade_date=trade_date,
            )
            if opp is not None:
                opportunities.append(opp)

        new_events = self._collect_new_events(
            trade_date=trade_date,
            previous_trade_date=previous_observation.trade_date if previous_observation else None,
            bundle=bundle,
            watched_symbols=list(incumbent_map.keys()) + [signal.symbol for signal in candidate_signals],
        )

        regime_hint, regime_evidence = self._regime_hint(market_context, candidate_signals)
        market_trajectory = _build_market_trajectory(market_context, bundle, current_index)
        return DailyObservation(
            trade_date=trade_date,
            regime_hint=regime_hint,
            regime_evidence=regime_evidence,
            market_trajectory=market_trajectory,
            portfolio=portfolio,
            holdings=holdings,
            opportunities=opportunities,
            new_events=new_events,
            prior_plan_review=prior_plan_review,
        )

    # ------------------------------------------------------------------
    def _portfolio_snapshot(self, portfolio_state: Mapping[str, object]) -> PortfolioSnapshotV2:
        positions = portfolio_state.get("positions") or []
        return PortfolioSnapshotV2(
            cash=float(portfolio_state.get("cash") or 0.0),
            cash_weight=float(portfolio_state.get("cash_weight") or 0.0),
            gross_exposure=float(portfolio_state.get("gross_exposure") or 0.0),
            position_count=len(positions),
        )

    def _build_holding(
        self,
        *,
        symbol: str,
        industry: str,
        position_info: Mapping[str, object],
        signal: Optional[CandidateSignal],
        current_index: int,
        bundle: DatasetBundle,
        trade_date: date,
        entry_date: Optional[date],
        last_thesis: Optional["_HoldingThesisView"],
    ) -> Optional[HoldingObservation]:
        history = bundle.price_history.get(symbol)
        if not history or current_index >= len(history):
            return None
        bar = history[current_index]
        close = bar.close
        ma20 = _average_close(history, current_index, 20)
        ma50 = _average_close(history, current_index, 50)
        trend_tag = _trend_tag(history, current_index)

        days_held = 0
        if entry_date is not None:
            days_held = max(0, (trade_date - entry_date).days)

        # drawdown 从 entry 之后的峰值算，避免新开仓就继承 60 日回看的"历史高点"
        # 导致 fresh 仓位一上线就显示 -10%+ 回撤。
        peak_lookback = min(days_held, 60) if entry_date is not None else 60
        peak_close = _peak_close(history, current_index, lookback=max(1, peak_lookback))
        drawdown_from_peak = (close / peak_close - 1) if peak_close > 0 else 0.0

        events = _recent_events(bundle.event_history.get(symbol, {}), trade_date, self.event_lookback_days)
        event_score = _weighted_event_score(events, trade_date)
        dominant_sentiment = _dominant_sentiment(events)
        lead_event_type = events[0].event_type if events else ""

        unrealized_return = float(position_info.get("unrealized_return") or 0.0)
        prior_invalidation = list(last_thesis.invalidation) if last_thesis else []
        invalidation_hit, invalidation_reason = _evaluate_invalidation(
            prior_invalidation,
            close_vs_ma20=(close / ma20 - 1) if ma20 > 0 else 0.0,
            close_vs_ma50=(close / ma50 - 1) if ma50 > 0 else 0.0,
            drawdown_from_peak=drawdown_from_peak,
            unrealized_return=unrealized_return,
            trend_tag=trend_tag,
            event_score=event_score,
            dominant_sentiment=dominant_sentiment,
        )

        return HoldingObservation(
            symbol=symbol,
            industry=industry,
            weight=float(position_info.get("weight") or 0.0),
            rank_score=round(signal.total_score, 4) if signal else 0.0,
            baseline_rank=int(signal.baseline_rank or 0) if signal else 0,
            baseline_score_percentile=round(signal.baseline_score_percentile or 0.0, 4) if signal else 0.0,
            days_held=days_held,
            unrealized_return=round(unrealized_return, 4),
            drawdown_from_peak=round(drawdown_from_peak, 4),
            close_vs_ma20=round((close / ma20 - 1) if ma20 > 0 else 0.0, 4),
            close_vs_ma50=round((close / ma50 - 1) if ma50 > 0 else 0.0, 4),
            trend_tag=trend_tag,
            momentum=_momentum_features(history, current_index),
            recent_event_score=round(event_score, 4),
            recent_event_sentiment=dominant_sentiment,
            lead_event_type=lead_event_type,
            original_thesis=(last_thesis.thesis if last_thesis else ""),
            prior_invalidation=prior_invalidation,
            invalidation_hit=invalidation_hit,
            invalidation_hit_reason=invalidation_reason,
            factor_breakdown={
                key: round(value, 4)
                for key, value in sorted((signal.factor_scores if signal else {}).items(), key=lambda item: item[1], reverse=True)[:6]
            },
        )

    def _build_opportunity(
        self,
        *,
        signal: CandidateSignal,
        current_index: int,
        bundle: DatasetBundle,
        trade_date: date,
    ) -> Optional[OpportunityObservation]:
        history = bundle.price_history.get(signal.symbol)
        if not history or current_index >= len(history):
            return None
        close = history[current_index].close
        ma20 = _average_close(history, current_index, 20)
        ma50 = _average_close(history, current_index, 50)
        trend_tag = _trend_tag(history, current_index)
        stock_20d = _lookback_return(history, current_index, 20)

        daily_basic = bundle.daily_basic_history.get(signal.symbol, {}).get(trade_date)
        financial = _latest_financial(bundle.financial_history.get(signal.symbol, []), trade_date)
        events = _recent_events(bundle.event_history.get(signal.symbol, {}), trade_date, self.event_lookback_days)
        event_score = _weighted_event_score(events, trade_date)
        lead_event_type = events[0].event_type if events else ""
        upcoming = _known_upcoming_events(bundle.event_history.get(signal.symbol, {}), trade_date)

        return OpportunityObservation(
            symbol=signal.symbol,
            industry=signal.industry,
            rank_score=round(signal.total_score, 4),
            baseline_rank=int(signal.baseline_rank or 0),
            baseline_score_percentile=round(signal.baseline_score_percentile or 0.0, 4),
            close_vs_ma20=round((close / ma20 - 1) if ma20 > 0 else 0.0, 4),
            close_vs_ma50=round((close / ma50 - 1) if ma50 > 0 else 0.0, 4),
            trend_tag=trend_tag,
            momentum=_momentum_features(history, current_index),
            leadership_state=_leadership_state(signal),
            quality_state=_quality_state(financial),
            valuation_state=_valuation_state(daily_basic),
            event_readiness=_event_readiness(events, upcoming),
            crowding_risk=_crowding_risk(stock_20d, history[current_index].turnover, signal),
            recent_event_score=round(event_score, 4),
            lead_event_type=lead_event_type,
            factor_breakdown={
                key: round(value, 4)
                for key, value in sorted(signal.factor_scores.items(), key=lambda item: item[1], reverse=True)[:6]
            },
        )

    def _collect_new_events(
        self,
        *,
        trade_date: date,
        previous_trade_date: Optional[date],
        bundle: DatasetBundle,
        watched_symbols: Sequence[str],
    ) -> List[EventObservation]:
        cutoff = previous_trade_date or trade_date - timedelta(days=3)
        deduped: List[EventObservation] = []
        seen: set[tuple[str, str, str]] = set()
        for symbol in watched_symbols:
            events = bundle.event_history.get(symbol) or {}
            for event_date, records in events.items():
                if event_date <= cutoff or event_date > trade_date:
                    continue
                for record in records:
                    if not _event_visible_on_trade_date(record, trade_date):
                        continue
                    key = (symbol, record.event_type, record.title[:40])
                    if key in seen:
                        continue
                    seen.add(key)
                    deduped.append(
                        EventObservation(
                            symbol=symbol,
                            event_relative_day=_relative_tag((record.event_date - trade_date).days),
                            event_type=record.event_type,
                            sentiment=record.sentiment or "neutral",
                            score=round(float(record.score or 0.5), 3),
                            importance=str((record.metadata or {}).get("importance") or ""),
                            summary=(record.summary or "")[:180],
                        )
                    )
        deduped.sort(key=lambda item: (-item.score, item.symbol))
        return deduped[:16]

    def _regime_hint(
        self,
        market_context: MarketContextSnapshot,
        candidate_signals: List[CandidateSignal],
    ) -> tuple[str, Dict[str, float]]:
        evidence = {
            "benchmark_20d": round(market_context.benchmark_20d_return, 4),
            "benchmark_60d": round(market_context.benchmark_60d_return, 4),
            "breadth": round(market_context.universe_breadth, 4),
            "vix": round(market_context.vix or 0.0, 2),
        }
        b20 = market_context.benchmark_20d_return
        b60 = market_context.benchmark_60d_return
        breadth = market_context.universe_breadth
        vix = market_context.vix or 0.0
        if b20 > 0.03 and b60 > 0.0 and breadth >= 0.5 and vix < 22:
            return "risk_on", evidence
        if b20 < -0.04 or breadth <= 0.3 or vix >= 28:
            return "defensive", evidence
        return "selective", evidence


# ======================================================================
# 下面是一些无状态的工具函数：保持小而纯，让 Observe 逻辑可单元测试。
# ======================================================================


class _HoldingThesisView:
    """给 ObserveService 用的轻量视图：从上一日 PlanBundle 中抽取某 symbol 的 thesis + invalidation。"""

    __slots__ = ("thesis", "invalidation")

    def __init__(self, *, thesis: str, invalidation: Sequence[str]) -> None:
        self.thesis = thesis
        self.invalidation = list(invalidation)


def _average_close(history: List[DailyBar], current_index: int, window: int) -> float:
    if current_index + 1 < window:
        return 0.0
    window_slice = history[current_index - window + 1 : current_index + 1]
    return sum(bar.close for bar in window_slice) / len(window_slice) if window_slice else 0.0


def _lookback_return(history: List[DailyBar], current_index: int, lookback: int) -> float:
    if current_index < lookback:
        return 0.0
    base = history[current_index - lookback].close
    if base <= 0:
        return 0.0
    return history[current_index].close / base - 1


def _peak_close(history: List[DailyBar], current_index: int, *, lookback: int) -> float:
    start = max(0, current_index - lookback)
    window = history[start : current_index + 1]
    return max((bar.close for bar in window), default=0.0)


def _trend_tag(history: List[DailyBar], current_index: int) -> str:
    r20 = _lookback_return(history, current_index, 20)
    r5 = _lookback_return(history, current_index, 5)
    if r20 > 0.04 and r5 > 0.0:
        return "uptrend_momentum"
    if r20 > 0.04 and r5 <= 0.0:
        return "uptrend_pullback"
    if r20 < -0.04 and r5 < 0.0:
        return "downtrend_momentum"
    if r20 < -0.04 and r5 >= 0.0:
        return "downtrend_rebound"
    return "range_bound"


def _recent_events(
    event_history: Mapping[date, List[DatasetEventRecord]],
    trade_date: date,
    lookback_days: int,
) -> List[DatasetEventRecord]:
    recent: List[DatasetEventRecord] = []
    for event_date, records in event_history.items():
        if event_date > trade_date or (trade_date - event_date).days > lookback_days:
            continue
        for record in records:
            if _event_visible_on_trade_date(record, trade_date):
                recent.append(record)
    recent.sort(
        key=lambda item: (
            item.published_at.isoformat() if item.published_at else "",
            item.event_date,
            item.score,
        ),
        reverse=True,
    )
    return recent[:6]


def _known_upcoming_events(
    event_history: Mapping[date, List[DatasetEventRecord]],
    trade_date: date,
) -> List[DatasetEventRecord]:
    known: List[DatasetEventRecord] = []
    cutoff = trade_date + timedelta(days=21)
    for event_date, records in event_history.items():
        if event_date < trade_date or event_date > cutoff:
            continue
        for record in records:
            if _event_visible_on_trade_date(record, trade_date):
                known.append(record)
    return known


def _event_visible_on_trade_date(record: DatasetEventRecord, trade_date: date) -> bool:
    if record.published_at is not None:
        published_date = record.published_at.date()
        if published_date < trade_date:
            return True
        if published_date > trade_date:
            return False
        return record.published_at.hour < 16
    return record.event_date < trade_date


def _weighted_event_score(events: List[DatasetEventRecord], trade_date: date) -> float:
    if not events:
        return 0.0
    score = 0.0
    total_weight = 0.0
    for record in events:
        age = max(0, (trade_date - record.event_date).days)
        weight = max(0.2, 1.0 - age / 30)
        polarity = 1.0 if record.sentiment == "positive" else (-1.0 if record.sentiment == "negative" else 0.0)
        score += polarity * float(record.score or 0.5) * weight
        total_weight += weight
    return score / total_weight if total_weight > 0 else 0.0


def _dominant_sentiment(events: List[DatasetEventRecord]) -> str:
    if not events:
        return "neutral"
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for record in events:
        counts[record.sentiment if record.sentiment in counts else "neutral"] += 1
    return max(counts.items(), key=lambda item: item[1])[0]


def _latest_financial(
    financial_records: List[FinancialIndicatorRecord],
    trade_date: date,
) -> Optional[FinancialIndicatorRecord]:
    latest = None
    for item in financial_records:
        if item.ann_date <= trade_date:
            latest = item
        else:
            break
    return latest


def _leadership_state(signal: CandidateSignal) -> str:
    momentum = signal.factor_scores.get("momentum", 0.0)
    trend = signal.factor_scores.get("trend", 0.0)
    if momentum >= 0.05 and trend >= 0.03:
        return "confirmed_uptrend"
    if momentum > 0 or trend > 0:
        return "developing_trend"
    return "weak_or_broken"


def _quality_state(financial: Optional[FinancialIndicatorRecord]) -> str:
    if financial is None:
        return "unknown"
    hits = 0
    if financial.roe is not None and financial.roe >= 12:
        hits += 1
    if financial.roa is not None and financial.roa >= 4:
        hits += 1
    if financial.grossprofit_margin is not None and financial.grossprofit_margin >= 35:
        hits += 1
    if financial.ocf_to_or is not None and financial.ocf_to_or > 0:
        hits += 1
    if hits >= 3:
        return "high_quality"
    if hits >= 1:
        return "mixed_quality"
    return "fragile_quality"


def _valuation_state(daily_basic) -> str:
    if daily_basic is None:
        return "unknown"
    if daily_basic.pe_ttm and daily_basic.pe_ttm > 45:
        return "demanding"
    if daily_basic.pb and daily_basic.pb > 8:
        return "demanding"
    if daily_basic.pe_ttm and daily_basic.pe_ttm < 18:
        return "supported"
    if daily_basic.pb and daily_basic.pb < 3:
        return "supported"
    return "neutral"


def _event_readiness(
    recent_events: List[DatasetEventRecord],
    upcoming_events: List[DatasetEventRecord],
) -> str:
    if recent_events:
        return "active_catalyst"
    if upcoming_events:
        return "known_upcoming_catalyst"
    return "thin_catalyst"


def _crowding_risk(stock_20d_return: float, turnover: float, signal: CandidateSignal) -> str:
    if stock_20d_return >= 0.2 and turnover >= 500_000_000 and signal.total_score >= 0.12:
        return "crowded"
    if stock_20d_return >= 0.1:
        return "elevated"
    return "contained"


def _relative_tag(day_offset: int) -> str:
    if day_offset == 0:
        return "T"
    if day_offset > 0:
        return f"T+{day_offset}"
    return f"T{day_offset}"


def _evaluate_invalidation(
    prior_invalidation: List[str],
    *,
    close_vs_ma20: float,
    close_vs_ma50: float,
    drawdown_from_peak: float,
    unrealized_return: float,
    trend_tag: str,
    event_score: float,
    dominant_sentiment: str,
) -> tuple[bool, str]:
    """以"真实成本基础浮亏"为主轴的 invalidation 判定。

    设计原则：
      1. LLM 的 invalidation 文本只决定**启用哪些维度**（解析数字不可靠，忽略）。
      2. 仓位实际风险的唯一可信度量是 `unrealized_return`（成本基础浮亏）和 `drawdown_from_peak`
         （从 entry 之后的峰值回看）——这两个都需要 entry_date 修正的 peak 才有意义。
      3. 触发 invalidation 需要"结构破坏 + 浮亏确认"两类信号同时存在，或存在压倒性止损。
    """
    if not prior_invalidation:
        return False, ""
    lowered = " ".join(item.lower() for item in prior_invalidation)

    # 压倒性止损：不看文本，纯粹基于成本基础的浮亏
    if unrealized_return <= -0.12:
        return True, f"unrealized={unrealized_return:+.3f}"
    if drawdown_from_peak <= -0.15:
        return True, f"drawdown={drawdown_from_peak:+.3f}"

    # 结构破坏维度（至少一个）
    structural_breaks: List[str] = []
    trend_is_down = trend_tag.startswith("downtrend")
    has_ma20_keyword = "ma20" in lowered or "moving average" in lowered
    has_ma50_keyword = "ma50" in lowered
    has_trend_keyword = "trend" in lowered or "breakdown" in lowered
    has_event_keyword = any(k in lowered for k in ("earnings miss", "guidance cut", "sec", "adverse"))
    if has_ma20_keyword and close_vs_ma20 <= -0.05 and trend_is_down:
        structural_breaks.append(f"close_vs_ma20={close_vs_ma20:+.3f}")
    if has_ma50_keyword and close_vs_ma50 <= -0.05 and trend_is_down:
        structural_breaks.append(f"close_vs_ma50={close_vs_ma50:+.3f}")
    if has_trend_keyword and trend_is_down:
        structural_breaks.append(f"trend={trend_tag}")
    if has_event_keyword and dominant_sentiment == "negative" and event_score <= -0.25:
        structural_breaks.append(f"adverse_event={event_score:+.3f}")

    # 浮亏确认维度：只有真的赔钱才算 invalidation，不赔钱就是"技术指标抖动"
    confirmed_loss = unrealized_return <= -0.06 or drawdown_from_peak <= -0.08

    if structural_breaks and confirmed_loss:
        reasons = structural_breaks + [f"unrealized={unrealized_return:+.3f}"]
        return True, "; ".join(reasons)
    return False, ""


def _momentum_features(history: List[DailyBar], current_index: int) -> MomentumFeatures:
    """多时间尺度动量 + 波动 + ma20 斜率：让 LLM 能分清'刚破位'和'跌透反转'。"""
    r5 = _lookback_return(history, current_index, 5)
    r20 = _lookback_return(history, current_index, 20)
    r60 = _lookback_return(history, current_index, 60)
    vol20 = _annualized_volatility(history, current_index, 20)
    ma20_now = _average_close(history, current_index, 20)
    ma20_prev = _average_close(history, current_index - 20, 20) if current_index >= 20 else 0.0
    slope = (ma20_now / ma20_prev - 1) if (ma20_prev > 0 and ma20_now > 0) else 0.0
    return MomentumFeatures(
        return_5d=round(r5, 4),
        return_20d=round(r20, 4),
        return_60d=round(r60, 4),
        volatility_20d=round(vol20, 4),
        ma20_slope_20d=round(slope, 4),
    )


def _annualized_volatility(history: List[DailyBar], current_index: int, window: int) -> float:
    if current_index + 1 < window + 1:
        return 0.0
    start = current_index - window
    rets: List[float] = []
    for i in range(start + 1, current_index + 1):
        prev_close = history[i - 1].close
        if prev_close <= 0:
            continue
        rets.append(history[i].close / prev_close - 1)
    if len(rets) < 2:
        return 0.0
    return pstdev(rets) * math.sqrt(252)


def _build_market_trajectory(
    market_context: MarketContextSnapshot,
    bundle: DatasetBundle,
    current_index: int,
) -> MarketTrajectory:
    benchmark_history = getattr(bundle, "benchmark_history", None) or []
    idx = min(current_index, len(benchmark_history) - 1) if benchmark_history else -1
    r5 = _lookback_return(benchmark_history, idx, 5) if idx >= 0 else 0.0
    vol20 = _annualized_volatility(benchmark_history, idx, 20) if idx >= 0 else 0.0
    return MarketTrajectory(
        benchmark_5d=round(r5, 4),
        benchmark_20d=round(market_context.benchmark_20d_return or 0.0, 4),
        benchmark_60d=round(market_context.benchmark_60d_return or 0.0, 4),
        benchmark_volatility_20d=round(vol20, 4),
        breadth=round(market_context.universe_breadth or 0.0, 4),
        vix=round(market_context.vix or 0.0, 2),
    )
