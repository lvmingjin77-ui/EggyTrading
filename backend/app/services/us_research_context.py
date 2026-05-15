from __future__ import annotations

from datetime import date, time, timedelta
from statistics import pstdev
from typing import Dict, List, Mapping

from ..schemas import (
    BearCaseRecord,
    CandidateSignal,
    DatasetBundle,
    DatasetEventRecord,
    DailyBar,
    FinancialIndicatorRecord,
    ReflectionBelief,
)


class USResearchContextBuilder:
    MAX_RECENT_EVENTS = 3
    MAX_UPCOMING_EVENTS = 2
    MARKET_CLOSE_CUTOFF = time(hour=16, minute=0)

    def build(
        self,
        *,
        trade_date: date,
        current_index: int,
        bundle: DatasetBundle,
        candidate_signals: List[CandidateSignal],
        portfolio_state: Dict[str, object] | None = None,
        execution_context: Dict[str, object] | None = None,
        bear_case_pack: List[BearCaseRecord] | None = None,
        relevant_beliefs: List[ReflectionBelief] | None = None,
        anonymize_symbols: bool = False,
        relative_time_framing: bool = False,
    ) -> Dict[str, object]:
        portfolio_state = portfolio_state or {}
        execution_context = execution_context or {}
        symbol_alias = self._build_symbol_alias(candidate_signals) if anonymize_symbols else {}
        packets = [
            self._build_symbol_packet(
                trade_date=trade_date,
                current_index=current_index,
                bundle=bundle,
                signal=signal,
                portfolio_state=portfolio_state,
                symbol_alias=symbol_alias,
                relative_time_framing=relative_time_framing,
            )
            for signal in candidate_signals
        ]
        bear_index = {item.symbol: item for item in (bear_case_pack or [])}
        for packet in packets:
            real_symbol = packet.get("_real_symbol") or packet["symbol"]
            bear = bear_index.get(real_symbol)
            if bear is not None:
                packet["bear_case"] = self._bear_case_payload(bear, symbol_alias)
        holdings = [packet for packet in packets if packet["incumbent_state"]["is_incumbent"]]
        opportunities = [packet for packet in packets if not packet["incumbent_state"]["is_incumbent"]]
        for packet in packets:
            packet.pop("_real_symbol", None)
        trader_memory = execution_context.get("trader_memory") or {}
        return {
            "trade_date": "T" if relative_time_framing else trade_date.isoformat(),
            "trader_identity": self._trader_identity(execution_context),
            "portfolio_state": self._portfolio_state(
                portfolio_state, candidate_signals, symbol_alias=symbol_alias
            ),
            "holdings": holdings,
            "opportunities": opportunities,
            "memory_context": self._memory_context(trader_memory, symbol_alias=symbol_alias),
            "relevant_beliefs": self._beliefs_payload(relevant_beliefs or []),
            "symbol_alias": symbol_alias,
            "relative_time_framing": bool(relative_time_framing),
        }

    @staticmethod
    def _build_symbol_alias(candidate_signals: List[CandidateSignal]) -> Dict[str, str]:
        alias: Dict[str, str] = {}
        for index, signal in enumerate(candidate_signals, start=1):
            alias[signal.symbol] = f"A{index:02d}"
        return alias

    @staticmethod
    def _alias_for(symbol: str, symbol_alias: Dict[str, str]) -> str:
        return symbol_alias.get(symbol, symbol)

    @staticmethod
    def _bear_case_payload(
        bear: BearCaseRecord,
        symbol_alias: Dict[str, str],
    ) -> Dict[str, object]:
        return {
            "symbol": USResearchContextBuilder._alias_for(bear.symbol, symbol_alias),
            "bear_probability": round(bear.bear_probability, 4),
            "thesis_flaws": list(bear.thesis_flaws[:4]),
            "invalidation_evidence": list(bear.invalidation_evidence[:4]),
            "downside_risks": list(bear.downside_risks[:4]),
            "summary": bear.summary,
        }

    @staticmethod
    def _beliefs_payload(beliefs: List[ReflectionBelief]) -> List[Dict[str, object]]:
        payload: List[Dict[str, object]] = []
        for belief in beliefs:
            payload.append(
                {
                    "pattern": belief.pattern,
                    "lesson": belief.lesson,
                    "regime": belief.regime,
                    "industry": belief.industry,
                    "support_count": belief.support_count,
                    "avg_return": round(belief.avg_return, 4),
                    "win_rate": round(belief.win_rate, 4),
                    "scope": belief.scope,
                }
            )
        return payload

    def _trader_identity(self, execution_context: Dict[str, object]) -> Dict[str, object]:
        return {
            "profile": str(execution_context.get("trader_profile") or "event_quality_single_trader"),
            "horizon": str(execution_context.get("trader_horizon") or "swing_10_20d"),
            "style": str(execution_context.get("trader_style") or "quality_catalyst"),
            "cash_tolerance": str(execution_context.get("cash_tolerance") or "moderate"),
            "turnover_preference": str(execution_context.get("turnover_preference") or "moderate"),
        }

    def _portfolio_state(
        self,
        portfolio_state: Dict[str, object],
        candidate_signals: List[CandidateSignal],
        *,
        symbol_alias: Dict[str, str] | None = None,
    ) -> Dict[str, object]:
        symbol_alias = symbol_alias or {}
        positions = []
        for item in (portfolio_state.get("positions") or []):
            if not isinstance(item, dict):
                continue
            if not symbol_alias:
                positions.append(item)
                continue
            copy = dict(item)
            copy["symbol"] = self._alias_for(str(item.get("symbol") or ""), symbol_alias)
            positions.append(copy)
        return {
            "cash": portfolio_state.get("cash"),
            "cash_weight": portfolio_state.get("cash_weight"),
            "gross_exposure": portfolio_state.get("gross_exposure"),
            "position_count": len(positions),
            "candidate_count": len(candidate_signals),
            "positions": positions,
        }

    def _memory_context(
        self,
        trader_memory: Dict[str, object],
        *,
        symbol_alias: Dict[str, str] | None = None,
    ) -> Dict[str, object]:
        symbol_alias = symbol_alias or {}
        focus_symbols = [
            self._alias_for(str(item), symbol_alias)
            for item in (trader_memory.get("focus_symbols") or [])
        ][:6]
        open_theses = {
            self._alias_for(str(symbol), symbol_alias): str(thesis)
            for symbol, thesis in (trader_memory.get("open_theses") or {}).items()
        }
        return {
            "focus_symbols": focus_symbols,
            "open_theses": open_theses,
            "lessons": [str(item) for item in (trader_memory.get("lessons") or [])][:6],
            "caution_flags": [str(item) for item in (trader_memory.get("caution_flags") or [])][:6],
        }

    def _build_symbol_packet(
        self,
        *,
        trade_date: date,
        current_index: int,
        bundle: DatasetBundle,
        signal: CandidateSignal,
        portfolio_state: Dict[str, object],
        symbol_alias: Dict[str, str] | None = None,
        relative_time_framing: bool = False,
    ) -> Dict[str, object]:
        symbol_alias = symbol_alias or {}
        price_history = bundle.price_history[signal.symbol]
        current_bar = price_history[current_index]
        daily_basic = bundle.daily_basic_history.get(signal.symbol, {}).get(trade_date)
        financial = self._latest_financial(bundle.financial_history.get(signal.symbol, []), trade_date)
        recent_events = self._recent_events(bundle.event_history.get(signal.symbol, {}), trade_date)
        upcoming_events = self._known_upcoming_events(bundle.event_history.get(signal.symbol, {}), trade_date)
        lead_event = recent_events[0] if recent_events else None
        incumbent_map = {
            str(item.get("symbol")): item
            for item in (portfolio_state.get("positions") or [])
            if isinstance(item, dict) and item.get("symbol")
        }
        incumbent = incumbent_map.get(signal.symbol) or {}
        benchmark_history = bundle.benchmark_history
        benchmark_20d = self._lookback_return(benchmark_history, current_index, 20)
        benchmark_60d = self._lookback_return(benchmark_history, current_index, 60)
        stock_20d = self._lookback_return(price_history, current_index, 20)
        stock_60d = self._lookback_return(price_history, current_index, 60)
        display_symbol = self._alias_for(signal.symbol, symbol_alias)
        display_name = display_symbol if symbol_alias else signal.name
        price_pattern = self._price_pattern(price_history, current_index)
        return {
            "symbol": display_symbol,
            "_real_symbol": signal.symbol,
            "candidate": {
                "name": display_name,
                "industry": signal.industry,
                "latest_close": round(signal.latest_close, 4),
                "latest_turnover": round(signal.latest_turnover, 2),
                "total_score": round(signal.total_score, 4),
                "recent_event_count": signal.recent_event_count,
                "recent_event_types": signal.recent_event_types[:3],
                "event_tags": signal.event_tags[:4],
            },
            "price_pattern": price_pattern,
            "incumbent_state": {
                "is_incumbent": bool(incumbent),
                "current_weight": incumbent.get("weight"),
                "market_value": incumbent.get("market_value"),
                "average_cost": incumbent.get("average_cost"),
                "unrealized_return": incumbent.get("unrealized_return"),
            },
            "factor_breakdown": {
                key: round(value, 4)
                for key, value in sorted(signal.factor_scores.items(), key=lambda item: item[1], reverse=True)
            },
            "company_state": {
                "latest_close": current_bar.close,
                "turnover": current_bar.turnover,
                "one_day_return": round(self._lookback_return(price_history, current_index, 1), 4),
                "five_day_return": round(self._lookback_return(price_history, current_index, 5), 4),
                "twenty_day_return": round(stock_20d, 4),
                "sixty_day_return": round(stock_60d, 4),
                "benchmark_relative_20d": round(stock_20d - benchmark_20d, 4),
                "benchmark_relative_60d": round(stock_60d - benchmark_60d, 4),
                "volatility_20d": round(self._volatility(price_history, current_index, 20), 4),
                "turnover_rate": daily_basic.turnover_rate if daily_basic else None,
                "pe_ttm": daily_basic.pe_ttm if daily_basic else None,
                "pb": daily_basic.pb if daily_basic else None,
                "total_mv": daily_basic.total_mv if daily_basic else None,
                "roe": financial.roe if financial else None,
                "roa": financial.roa if financial else None,
                "grossprofit_margin": financial.grossprofit_margin if financial else None,
                "netprofit_yoy": financial.netprofit_yoy if financial else None,
                "revenue_yoy": financial.revenue_yoy if financial else None,
                "ocf_to_or": financial.ocf_to_or if financial else None,
            },
            "context_flags": {
                "leadership_state": self._leadership_state(signal),
                "quality_state": self._quality_state(financial),
                "valuation_state": self._valuation_state(daily_basic),
                "event_readiness": self._event_readiness(recent_events, upcoming_events),
                "crowding_risk": self._crowding_risk(stock_20d, current_bar.turnover, signal),
            },
            "recent_events": [
                self._event_payload(
                    item,
                    trade_date=trade_date,
                    relative_time_framing=relative_time_framing,
                )
                for item in recent_events[: self.MAX_RECENT_EVENTS]
            ],
            "known_upcoming_events": [
                self._event_payload(
                    item,
                    trade_date=trade_date,
                    relative_time_framing=relative_time_framing,
                )
                for item in upcoming_events[: self.MAX_UPCOMING_EVENTS]
            ],
            "lead_event_type": lead_event.event_type if lead_event else "",
            "lead_event_title": lead_event.title if (lead_event and not symbol_alias) else "",
        }

    def _recent_events(
        self,
        event_history: Mapping[date, List[DatasetEventRecord]],
        trade_date: date,
    ) -> List[DatasetEventRecord]:
        recent: List[DatasetEventRecord] = []
        for event_date, records in event_history.items():
            if event_date > trade_date or (trade_date - event_date).days > 45:
                continue
            recent.extend(record for record in records if self._event_visible_on_trade_date(record, trade_date))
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
        self,
        event_history: Mapping[date, List[DatasetEventRecord]],
        trade_date: date,
    ) -> List[DatasetEventRecord]:
        known: List[DatasetEventRecord] = []
        cutoff_date = trade_date + timedelta(days=21)
        for event_date, records in event_history.items():
            if event_date < trade_date or event_date > cutoff_date:
                continue
            for record in records:
                if self._event_visible_on_trade_date(record, trade_date):
                    known.append(record)
        known.sort(
            key=lambda item: (
                item.event_date,
                item.published_at.isoformat() if item.published_at else "",
                item.score,
            )
        )
        return known[:4]

    def _latest_financial(
        self,
        financial_records: List[FinancialIndicatorRecord],
        trade_date: date,
    ) -> FinancialIndicatorRecord | None:
        latest: FinancialIndicatorRecord | None = None
        for item in financial_records:
            if item.ann_date <= trade_date:
                latest = item
            else:
                break
        return latest

    def _lookback_return(self, history: List[DailyBar], current_index: int, lookback: int) -> float:
        if current_index < lookback:
            return 0.0
        base = history[current_index - lookback].close
        if base <= 0:
            return 0.0
        return history[current_index].close / base - 1

    def _volatility(self, history: List[DailyBar], current_index: int, window: int) -> float:
        if current_index < window:
            return 0.0
        returns: List[float] = []
        for index in range(current_index - window + 1, current_index + 1):
            base = history[index - 1].close
            if base <= 0:
                continue
            returns.append(history[index].close / base - 1)
        if len(returns) < 2:
            return 0.0
        return pstdev(returns) * (252 ** 0.5)

    def _event_visible_on_trade_date(self, record: DatasetEventRecord, trade_date: date) -> bool:
        if record.published_at is not None:
            published_date = record.published_at.date()
            if published_date < trade_date:
                return True
            if published_date > trade_date:
                return False
            published_time = record.published_at.timetz().replace(tzinfo=None)
            return published_time < self.MARKET_CLOSE_CUTOFF
        return record.event_date < trade_date

    def _event_payload(
        self,
        record: DatasetEventRecord,
        *,
        trade_date: date | None = None,
        relative_time_framing: bool = False,
    ) -> Dict[str, object]:
        if not relative_time_framing or trade_date is None:
            return {
                "event_date": record.event_date.isoformat(),
                "published_at": record.published_at.isoformat() if record.published_at else None,
                "event_type": record.event_type,
                "title": record.title,
                "summary": record.summary[:220],
                "sentiment": record.sentiment,
                "score": record.score,
                "importance": (record.metadata or {}).get("importance") if record.metadata else None,
            }
        days_offset = (record.event_date - trade_date).days
        published_offset = (
            (record.published_at.date() - trade_date).days
            if record.published_at is not None
            else None
        )
        return {
            "event_relative_day": self._relative_tag(days_offset),
            "event_day_offset": days_offset,
            "published_relative_day": self._relative_tag(published_offset)
            if published_offset is not None
            else None,
            "event_type": record.event_type,
            "summary": record.summary[:220],
            "sentiment": record.sentiment,
            "score": record.score,
            "importance": (record.metadata or {}).get("importance") if record.metadata else None,
        }

    @staticmethod
    def _relative_tag(day_offset: int | None) -> str:
        if day_offset is None:
            return ""
        if day_offset == 0:
            return "T"
        if day_offset > 0:
            return f"T+{day_offset}"
        return f"T{day_offset}"

    def _price_pattern(self, history: List[DailyBar], current_index: int) -> Dict[str, object]:
        def _return(window: int) -> float:
            return round(self._lookback_return(history, current_index, window), 4)

        def _average_close(window: int) -> float:
            if current_index + 1 < window:
                return 0.0
            window_slice = history[current_index - window + 1 : current_index + 1]
            if not window_slice:
                return 0.0
            return round(sum(bar.close for bar in window_slice) / len(window_slice), 4)

        current_close = history[current_index].close if history else 0.0
        ma5 = _average_close(5)
        ma20 = _average_close(20)
        ma50 = _average_close(50)
        return {
            "close_vs_ma20": round((current_close / ma20 - 1) if ma20 else 0.0, 4),
            "close_vs_ma50": round((current_close / ma50 - 1) if ma50 else 0.0, 4),
            "ma5_vs_ma20": round((ma5 / ma20 - 1) if ma20 else 0.0, 4),
            "return_t_minus_1": _return(1),
            "return_t_minus_5": _return(5),
            "return_t_minus_20": _return(20),
            "return_t_minus_60": _return(60),
            "trend_tag": self._classify_trend(history, current_index),
        }

    def _classify_trend(self, history: List[DailyBar], current_index: int) -> str:
        r20 = self._lookback_return(history, current_index, 20)
        r5 = self._lookback_return(history, current_index, 5)
        if r20 > 0.04 and r5 > 0.0:
            return "uptrend_momentum"
        if r20 > 0.04 and r5 <= 0.0:
            return "uptrend_pullback"
        if r20 < -0.04 and r5 < 0.0:
            return "downtrend_momentum"
        if r20 < -0.04 and r5 >= 0.0:
            return "downtrend_rebound"
        return "range_bound"

    def _leadership_state(self, signal: CandidateSignal) -> str:
        momentum = signal.factor_scores.get("momentum", 0.0)
        trend = signal.factor_scores.get("trend", 0.0)
        if momentum >= 0.05 and trend >= 0.03:
            return "confirmed_uptrend"
        if momentum > 0 or trend > 0:
            return "developing_trend"
        return "weak_or_broken"

    def _quality_state(self, financial: FinancialIndicatorRecord | None) -> str:
        if financial is None:
            return "unknown"
        positive_signals = 0
        if financial.roe is not None and financial.roe >= 12:
            positive_signals += 1
        if financial.roa is not None and financial.roa >= 4:
            positive_signals += 1
        if financial.grossprofit_margin is not None and financial.grossprofit_margin >= 35:
            positive_signals += 1
        if financial.ocf_to_or is not None and financial.ocf_to_or > 0:
            positive_signals += 1
        if positive_signals >= 3:
            return "high_quality"
        if positive_signals >= 1:
            return "mixed_quality"
        return "fragile_quality"

    def _valuation_state(self, daily_basic) -> str:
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
        self,
        recent_events: List[DatasetEventRecord],
        upcoming_events: List[DatasetEventRecord],
    ) -> str:
        if recent_events:
            return "active_catalyst"
        if upcoming_events:
            return "known_upcoming_catalyst"
        return "thin_catalyst"

    def _crowding_risk(
        self,
        stock_20d_return: float,
        turnover: float,
        signal: CandidateSignal,
    ) -> str:
        if stock_20d_return >= 0.2 and turnover >= 500_000_000 and signal.total_score >= 0.12:
            return "crowded"
        if stock_20d_return >= 0.1:
            return "elevated"
        return "contained"
