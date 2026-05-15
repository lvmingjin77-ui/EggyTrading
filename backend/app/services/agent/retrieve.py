"""RetrieveService：从三层记忆抓回和当前观察最相似的少量 few-shot。"""

from __future__ import annotations

from typing import List, Optional

from .contracts import DailyObservation, EpisodeMemory, RetrievedMemory
from .memory import MemoryStore


class RetrieveService:
    """只召回 V2 自己沉淀的 pattern-level belief，规避老 V1 单笔亏损 belief 的污染。

    - `allowed_belief_scopes` 默认只留 `pattern_outcome`（V2 的 ReflectService 写入）。
      老 V1 `USReflectionAgent` 写的 `trade_outcome`（每笔一条、support=1）将被过滤。
    - `min_belief_support` 再加一层保险：哪怕未来引入新 scope，也要求有一定累积证据才注入
      LLM 上下文，避免冷启动阶段单条案例形成悲观吸收态。
    """

    DEFAULT_ALLOWED_BELIEF_SCOPES = frozenset({"pattern_outcome"})

    def __init__(
        self,
        *,
        max_episodes: int = 5,
        max_beliefs: int = 6,
        max_working: int = 3,
        allowed_belief_scopes: Optional[frozenset[str]] = None,
        min_belief_support: int = 2,
    ) -> None:
        self.max_episodes = max_episodes
        self.max_beliefs = max_beliefs
        self.max_working = max_working
        self.allowed_belief_scopes = allowed_belief_scopes or self.DEFAULT_ALLOWED_BELIEF_SCOPES
        self.min_belief_support = max(1, min_belief_support)

    def retrieve(
        self,
        *,
        memory: MemoryStore,
        observation: DailyObservation,
    ) -> RetrievedMemory:
        industries = sorted(
            {item.industry for item in observation.holdings if item.industry}
            | {item.industry for item in observation.opportunities if item.industry}
        )
        regime = observation.regime_hint

        episodes: List[EpisodeMemory] = []
        seen_ids: set[str] = set()
        for holding in observation.holdings:
            for episode in memory.list_episodes(
                regime=regime,
                industries=[holding.industry] if holding.industry else None,
                symbol=holding.symbol,
                limit=max(1, self.max_episodes // 2),
            ):
                if episode.episode_id in seen_ids:
                    continue
                episodes.append(_score_episode(episode, regime=regime, industry=holding.industry))
                seen_ids.add(episode.episode_id)
        for signal in observation.opportunities:
            if len(episodes) >= self.max_episodes:
                break
            for episode in memory.list_episodes(
                regime=regime,
                industries=[signal.industry] if signal.industry else None,
                pattern=_pattern_from_opportunity(signal.trend_tag, signal.event_readiness),
                limit=2,
            ):
                if episode.episode_id in seen_ids:
                    continue
                episodes.append(_score_episode(episode, regime=regime, industry=signal.industry))
                seen_ids.add(episode.episode_id)
        episodes.sort(key=lambda item: (-item.similarity, item.settled_at or item.trade_date), reverse=False)
        episodes = episodes[: self.max_episodes]

        raw_beliefs = memory.list_beliefs(industries=industries, limit=self.max_beliefs * 2)
        beliefs = [
            belief
            for belief in raw_beliefs
            if belief.scope in self.allowed_belief_scopes
            and belief.support_count >= self.min_belief_support
        ][: self.max_beliefs]
        working = memory.working_summary(limit=self.max_working)

        return RetrievedMemory(
            working=working,
            episodic=episodes,
            reflective=beliefs,
        )


def _pattern_from_opportunity(trend_tag: str, event_readiness: str) -> str:
    return f"{trend_tag}::{event_readiness}"


def _score_episode(episode: EpisodeMemory, *, regime: str, industry: str) -> EpisodeMemory:
    score = 0.0
    if episode.regime and regime and episode.regime == regime:
        score += 0.4
    if episode.industry and industry and episode.industry == industry:
        score += 0.3
    if episode.outcome_label:
        score += 0.2
    if episode.realized_return is not None:
        score += 0.1
    return episode.model_copy(update={"similarity": round(score, 3)})
