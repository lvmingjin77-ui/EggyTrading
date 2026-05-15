from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Dict, List, Mapping

from ..schemas import (
    CandidateSignal,
    DatasetEventRecord,
    DailyBasicRecord,
    EventTag,
    FinancialIndicatorRecord,
    MarketContextSnapshot,
)
from .sentiment_scorer import SentimentScorer


class EventEngine:
    _TEXT_EVENT_TYPES = {"news", "transcript", "regulation_policy", "litigation", "management_change"}

    def __init__(self, *, sentiment_scorer: SentimentScorer | None = None) -> None:
        self.sentiment_scorer = sentiment_scorer or SentimentScorer()
    def enrich_candidate_signals(
        self,
        *,
        trade_date: date,
        candidate_signals: List[CandidateSignal],
        daily_basic_history: Mapping[str, Mapping[date, DailyBasicRecord]],
        financial_history: Mapping[str, List[FinancialIndicatorRecord]],
        event_history: Mapping[str, Mapping[date, List[DatasetEventRecord]]],
        market_context: MarketContextSnapshot,
        enable_sentiment_scoring: bool = False,
    ) -> tuple[List[CandidateSignal], List[EventTag]]:
        enriched: List[CandidateSignal] = []
        all_tags: List[EventTag] = []
        for signal in candidate_signals:
            daily_basic = daily_basic_history.get(signal.symbol, {}).get(trade_date)
            financial = self._latest_financial(financial_history.get(signal.symbol, []), trade_date)
            dataset_events = self._recent_events(event_history.get(signal.symbol, {}), trade_date)
            if enable_sentiment_scoring and dataset_events:
                dataset_events = [self._score_event(event) for event in dataset_events]
            tags = self._build_tags(
                trade_date=trade_date,
                signal=signal,
                daily_basic=daily_basic,
                financial=financial,
                dataset_events=dataset_events,
                market_context=market_context,
            )
            all_tags.extend(tags)
            enriched.append(
                signal.model_copy(
                    update={
                        "event_tags": [tag.label for tag in tags],
                        "recent_event_count": len(dataset_events),
                        "recent_event_types": sorted({item.event_type for item in dataset_events}),
                    }
                )
            )
        return enriched, all_tags

    def _build_tags(
        self,
        *,
        trade_date: date,
        signal: CandidateSignal,
        daily_basic: DailyBasicRecord | None,
        financial: FinancialIndicatorRecord | None,
        dataset_events: List[DatasetEventRecord],
        market_context: MarketContextSnapshot,
    ) -> List[EventTag]:
        tags: List[EventTag] = []

        if signal.factor_scores.get("momentum", 0) > 0.08 and market_context.benchmark_20d_return > 0:
            tags.append(self._tag(signal.symbol, trade_date, "market", "趋势共振", "positive", 0.72))
        if signal.factor_scores.get("value", 0) > 0.03:
            tags.append(self._tag(signal.symbol, trade_date, "valuation", "估值支撑", "positive", 0.66))
        if signal.factor_scores.get("quality", 0) > 0.03:
            tags.append(self._tag(signal.symbol, trade_date, "quality", "质量偏强", "positive", 0.68))
        if signal.factor_scores.get("growth", 0) > 0.025:
            tags.append(self._tag(signal.symbol, trade_date, "growth", "成长改善", "positive", 0.64))

        if daily_basic is not None:
            if daily_basic.pe_ttm and daily_basic.pe_ttm > max(market_context.median_pe_ttm * 1.5, 40):
                tags.append(self._tag(signal.symbol, trade_date, "valuation", "估值偏高", "negative", 0.7))
            if daily_basic.turnover_rate is not None and daily_basic.turnover_rate < 0.35:
                tags.append(self._tag(signal.symbol, trade_date, "liquidity", "流动性偏弱", "negative", 0.62))

        if financial is not None:
            if financial.netprofit_yoy is not None and financial.netprofit_yoy < 0:
                tags.append(self._tag(signal.symbol, trade_date, "earnings", "盈利承压", "negative", 0.72))
            if financial.ocf_to_or is not None and financial.ocf_to_or < 0:
                tags.append(self._tag(signal.symbol, trade_date, "cashflow", "现金流偏弱", "negative", 0.66))
            if financial.roe is not None and financial.roe >= 15:
                tags.append(self._tag(signal.symbol, trade_date, "quality", "高ROE", "positive", 0.58))

        for dataset_event in dataset_events:
            label = self._event_label(dataset_event)
            if label:
                tags.append(
                    self._tag(
                        signal.symbol,
                        trade_date,
                        dataset_event.event_type,
                        label,
                        dataset_event.sentiment,
                        dataset_event.score,
                    )
                )

        deduped: Dict[str, EventTag] = {}
        for tag in tags:
            deduped[tag.label] = tag
        return list(deduped.values())[:5]

    def _score_event(self, event: DatasetEventRecord) -> DatasetEventRecord:
        """对文本型事件进行启发式 sentiment/importance 打分，替换默认的 neutral=0.5。"""
        if event.event_type not in self._TEXT_EVENT_TYPES:
            return event
        sentiment_default = event.sentiment or "neutral"
        score_default = event.score if event.score is not None else SentimentScorer.DEFAULT_SCORE
        if sentiment_default != "neutral" and not self._is_default_score(score_default):
            return event
        result = self.sentiment_scorer.score(
            text=[event.title, event.summary],
            base_score=score_default if self._is_default_score(score_default) else SentimentScorer.DEFAULT_SCORE,
        )
        metadata = dict(event.metadata or {})
        metadata.setdefault("scorer", "heuristic_v1")
        metadata["importance"] = result.importance
        return replace(
            event,
            sentiment=result.sentiment,
            score=result.score,
            metadata=metadata,
        )

    @staticmethod
    def _is_default_score(value: float | None) -> bool:
        if value is None:
            return True
        return abs(value - SentimentScorer.DEFAULT_SCORE) < 1e-3

    def _latest_financial(
        self,
        records: List[FinancialIndicatorRecord],
        trade_date: date,
    ) -> FinancialIndicatorRecord | None:
        latest: FinancialIndicatorRecord | None = None
        for record in records:
            if record.ann_date <= trade_date:
                latest = record
            else:
                break
        return latest

    def _recent_events(
        self,
        event_history: Mapping[date, List[DatasetEventRecord]],
        trade_date: date,
    ) -> List[DatasetEventRecord]:
        recent: List[DatasetEventRecord] = []
        for event_date, records in event_history.items():
            if event_date <= trade_date and (trade_date - event_date).days <= 30:
                recent.extend(records)
        recent.sort(key=lambda item: (item.event_date, item.score), reverse=True)
        return recent[:3]

    def _event_label(self, dataset_event: DatasetEventRecord) -> str | None:
        if dataset_event.event_type == "forecast":
            return f"业绩预告:{dataset_event.title[:10]}"
        if dataset_event.event_type == "express":
            return "业绩快报"
        if dataset_event.event_type == "dividend":
            return "分红事件"
        if dataset_event.event_type == "disclosure":
            return "临近披露窗口"
        if dataset_event.event_type == "earnings":
            return "财报事件"
        if dataset_event.event_type == "transcript":
            return "电话会转录"
        if dataset_event.event_type == "estimate":
            return "预期更新"
        if dataset_event.event_type == "news":
            return f"新闻:{dataset_event.title[:12]}"
        if dataset_event.event_type == "insider":
            return "内幕交易流向"
        if dataset_event.event_type == "management_change":
            return "管理层变动"
        if dataset_event.event_type == "regulation_policy":
            return "监管事件"
        if dataset_event.event_type == "litigation":
            return "诉讼事件"
        if dataset_event.event_type == "material_contract":
            return "重大合同"
        if dataset_event.event_type == "suspension":
            return "停牌风险"
        return None

    def _tag(
        self,
        symbol: str,
        trade_date: date,
        category: str,
        label: str,
        sentiment: str,
        score: float,
    ) -> EventTag:
        return EventTag(
            symbol=symbol,
            trade_date=trade_date,
            category=category,
            label=label,
            sentiment=sentiment,
            score=score,
        )
