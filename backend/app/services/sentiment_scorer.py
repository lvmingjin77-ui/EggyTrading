from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_POSITIVE_STEMS = {
    "beat": 0.28,
    "record": 0.2,
    "surge": 0.26,
    "soar": 0.28,
    "jump": 0.2,
    "upgrade": 0.26,
    "raise": 0.2,
    "exceed": 0.22,
    "strong": 0.18,
    "positive": 0.16,
    "growth": 0.14,
    "approval": 0.24,
    "approve": 0.22,
    "partnership": 0.18,
    "buyback": 0.22,
    "dividend": 0.12,
    "outperform": 0.24,
    "win": 0.2,
    "award": 0.18,
    "breakthrough": 0.24,
    "launch": 0.16,
    "accelerate": 0.16,
    "robust": 0.16,
    "expand": 0.12,
    "rally": 0.2,
    "bullish": 0.22,
}

_NEGATIVE_STEMS = {
    "miss": -0.28,
    "plunge": -0.3,
    "slump": -0.26,
    "drop": -0.18,
    "fell": -0.18,
    "fall": -0.18,
    "downgrade": -0.26,
    "cut": -0.22,
    "warning": -0.26,
    "warn": -0.22,
    "loss": -0.2,
    "probe": -0.24,
    "lawsuit": -0.26,
    "sue": -0.24,
    "fraud": -0.38,
    "investigation": -0.22,
    "recall": -0.24,
    "bankruptcy": -0.4,
    "delay": -0.16,
    "layoff": -0.24,
    "weak": -0.18,
    "negative": -0.18,
    "halt": -0.2,
    "resign": -0.2,
    "suspend": -0.22,
    "shortfall": -0.24,
    "bearish": -0.22,
    "concern": -0.14,
}

_NEGATIVE_PHRASES = {
    "guidance cut": -0.3,
    "missed estimates": -0.1,
    "earnings miss": -0.15,
}

_POSITIVE_PHRASES = {
    "beats estimates": 0.12,
    "raised guidance": 0.12,
    "raises guidance": 0.12,
}

_IMPORTANCE_HIGH = {
    "earnings",
    "guidance",
    "fda",
    "doj",
    "sec",
    "merger",
    "acquisition",
    "acquires",
    "buyout",
    "bankruptcy",
    "lawsuit",
    "downgrade",
    "upgrade",
    "recall",
    "fraud",
    "ceo",
    "cfo",
    "resign",
    "layoff",
}

_IMPORTANCE_MEDIUM = {
    "dividend",
    "buyback",
    "partnership",
    "contract",
    "approval",
    "launch",
    "hiring",
    "strategy",
    "forecast",
}


@dataclass(frozen=True)
class SentimentResult:
    sentiment: str
    score: float
    importance: str


class SentimentScorer:
    """Lightweight lexicon-based sentiment/importance scorer.

    目的：在离线 / 沙箱环境下也能给 news/earnings 类事件打出有分辨力的 sentiment + score
    + importance 标签，替换此前默认的 neutral=0.5，同时不依赖在线模型。
    """

    DEFAULT_SCORE = 0.5

    def score(self, *, text: Iterable[str] | None = None, base_score: float = DEFAULT_SCORE) -> SentimentResult:
        normalized = self._normalize_text(text)
        if not normalized:
            return SentimentResult(sentiment="neutral", score=round(base_score, 3), importance="low")

        tokens = self._tokenize(normalized)
        stems = {self._stem(token) for token in tokens}

        polarity = 0.0
        for stem, weight in _POSITIVE_STEMS.items():
            if stem in stems:
                polarity += weight
        for stem, weight in _NEGATIVE_STEMS.items():
            if stem in stems:
                polarity += weight
        for phrase, weight in _POSITIVE_PHRASES.items():
            if phrase in normalized:
                polarity += weight
        for phrase, weight in _NEGATIVE_PHRASES.items():
            if phrase in normalized:
                polarity += weight
        polarity = max(-1.0, min(1.0, polarity))

        if polarity >= 0.15:
            sentiment = "positive"
        elif polarity <= -0.15:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        importance = self._infer_importance(normalized, stems)
        magnitude_bonus = 0.12 if importance == "high" else 0.05 if importance == "medium" else 0.0
        raw_score = base_score + polarity * 0.35 + (magnitude_bonus if sentiment != "neutral" else 0.0)
        final_score = max(0.05, min(0.95, raw_score))
        return SentimentResult(
            sentiment=sentiment,
            score=round(final_score, 3),
            importance=importance,
        )

    def _normalize_text(self, text: Iterable[str] | None) -> str:
        if text is None:
            return ""
        if isinstance(text, str):
            return text.lower()
        parts = [str(item).lower() for item in text if item]
        return " ".join(parts)

    def _infer_importance(self, text: str, stems: set[str]) -> str:
        if stems & _IMPORTANCE_HIGH:
            return "high"
        if stems & _IMPORTANCE_MEDIUM:
            return "medium"
        return "low"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text)

    @staticmethod
    def _stem(token: str) -> str:
        """Cheap English stemmer covering the suffixes we care about."""
        for suffix in ("ingly", "ing", "edly", "edly", "ies", "iest", "ier", "ed", "es", "s"):
            if token.endswith(suffix) and len(token) > len(suffix) + 2:
                stripped = token[: -len(suffix)]
                if suffix == "ies":
                    stripped += "y"
                return stripped
        return token
