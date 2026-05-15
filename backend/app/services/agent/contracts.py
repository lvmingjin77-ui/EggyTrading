"""V2 agent 的数据契约。

设计原则：
- 结构化、扁平；所有字段都是事后可以直接解释、直接作用的。
- 观察层不含 LLM 判断；LLM 只在 Plan 层出现一次。
- DualThesis 强制"同时写 bull 和 bear 再给出 final_stance"，避免单向叙事偏差。
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ...schemas import ReflectionBelief


class PortfolioSnapshotV2(BaseModel):
    cash: float
    cash_weight: float
    gross_exposure: float
    position_count: int


class MomentumFeatures(BaseModel):
    """多时间尺度动量 / 波动 / 趋势斜率——让 LLM 能够区分"刚下跌"与"跌透"。"""

    return_5d: float = 0.0
    return_20d: float = 0.0
    return_60d: float = 0.0
    volatility_20d: float = 0.0
    ma20_slope_20d: float = 0.0


class HoldingObservation(BaseModel):
    """当前仓位的结构化快照：所有"变坏 / 变好"的证据在这里一次性提取。"""

    symbol: str
    industry: str
    weight: float
    rank_score: float = 0.0
    baseline_rank: int = 0
    baseline_score_percentile: float = 0.0
    days_held: int
    unrealized_return: float
    drawdown_from_peak: float
    close_vs_ma20: float
    close_vs_ma50: float
    trend_tag: str
    momentum: MomentumFeatures = Field(default_factory=MomentumFeatures)
    recent_event_score: float
    recent_event_sentiment: str
    lead_event_type: str = ""
    original_thesis: str = ""
    prior_invalidation: List[str] = Field(default_factory=list)
    invalidation_hit: bool = False
    invalidation_hit_reason: str = ""
    factor_breakdown: Dict[str, float] = Field(default_factory=dict)


class OpportunityObservation(BaseModel):
    """候选股票的结构化快照。所有特征都来自确定性计算，LLM 不需要推断。"""

    symbol: str
    industry: str
    rank_score: float
    baseline_rank: int = 0
    baseline_score_percentile: float = 0.0
    close_vs_ma20: float
    close_vs_ma50: float
    trend_tag: str
    momentum: MomentumFeatures = Field(default_factory=MomentumFeatures)
    leadership_state: str
    quality_state: str
    valuation_state: str
    event_readiness: str
    crowding_risk: str
    recent_event_score: float
    lead_event_type: str
    factor_breakdown: Dict[str, float] = Field(default_factory=dict)


class MarketTrajectory(BaseModel):
    """Benchmark 的时序与宏观噪声参考。"""

    benchmark_5d: float = 0.0
    benchmark_20d: float = 0.0
    benchmark_60d: float = 0.0
    benchmark_volatility_20d: float = 0.0
    breadth: float = 0.0
    vix: float = 0.0


class PriorPlanReview(BaseModel):
    """上一次 plan 的事后回放：LLM 能看见"上次我怎么说、现在怎样"。"""

    prior_trade_date: date
    days_since: int
    prior_regime: str = ""
    prior_cash_bias: float = 0.0
    prior_summary: str = ""
    lines: List[Dict[str, Any]] = Field(default_factory=list)


class EventObservation(BaseModel):
    symbol: str
    event_relative_day: str
    event_type: str
    sentiment: str
    score: float
    importance: str = ""
    summary: str = ""


class DailyObservation(BaseModel):
    """每日观察：可以被缓存、对比、重放。"""

    trade_date: date
    regime_hint: str
    regime_evidence: Dict[str, float] = Field(default_factory=dict)
    market_trajectory: MarketTrajectory = Field(default_factory=MarketTrajectory)
    portfolio: PortfolioSnapshotV2
    holdings: List[HoldingObservation] = Field(default_factory=list)
    opportunities: List[OpportunityObservation] = Field(default_factory=list)
    new_events: List[EventObservation] = Field(default_factory=list)
    prior_plan_review: Optional[PriorPlanReview] = None


class EpisodeMemory(BaseModel):
    episode_id: str
    trade_date: date
    symbol: str
    industry: str = ""
    regime: str = ""
    pattern: str = ""
    stance: str
    horizon_days: int = 0
    bull_evidence: List[str] = Field(default_factory=list)
    bear_evidence: List[str] = Field(default_factory=list)
    invalidation_triggers: List[str] = Field(default_factory=list)
    realized_return: Optional[float] = None
    outcome_label: Optional[str] = None
    settled_at: Optional[date] = None
    created_at: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    similarity: float = 0.0


class RetrievedMemory(BaseModel):
    working: List[Dict[str, Any]] = Field(default_factory=list)
    episodic: List[EpisodeMemory] = Field(default_factory=list)
    reflective: List[ReflectionBelief] = Field(default_factory=list)


class ThesisBranch(BaseModel):
    stance: str
    confidence: float
    key_evidence: List[str] = Field(default_factory=list)
    contradicts: List[str] = Field(default_factory=list)


class DualThesis(BaseModel):
    """对每只股票强制同时给出 bull 与 bear，再选 final_stance。"""

    symbol: str
    bull: ThesisBranch
    bear: ThesisBranch
    final_stance: str  # open / add / hold / reduce / exit / watch / pass / short / cover
    final_confidence: float
    target_weight: float = 0.0
    horizon_days: int = 0
    invalidation_triggers: List[str] = Field(default_factory=list)
    rationale: str = ""


class MemoryCommit(BaseModel):
    focus_symbols: List[str] = Field(default_factory=list)
    principles_to_apply: List[str] = Field(default_factory=list)
    lessons_to_write: List[str] = Field(default_factory=list)


class PlanDecision(BaseModel):
    trade_date: date
    regime_label: str
    market_view: str = ""
    cash_bias: float = 0.0
    per_symbol: List[DualThesis] = Field(default_factory=list)
    summary: str = ""
    confidence: float = 0.0
    memory_commit: MemoryCommit = Field(default_factory=MemoryCommit)
    used_fallback: bool = False
    fallback_reason: Optional[str] = None


class GuardTrigger(BaseModel):
    symbol: str
    reason: str
    severity: str  # "soft" | "hard"
    triggered_at: date


class PlanBundle(BaseModel):
    """Plan 存进 working memory 时携带的完整上下文，反思时使用。"""

    plan: PlanDecision
    observation: DailyObservation
    retrieved: RetrievedMemory


# ======================================================================
# 多智能体专用契约
# ======================================================================


class VirtualPortfolioSnapshot(BaseModel):
    """Bottom Agent 的"影子组合"当日快照。

    与真实执行完全解耦，只按 plan.per_symbol 的 target_weight 模拟仓位，用于：
      1) 给 Top Agent 提供"这个 agent 最近赚没赚"的客观信号；
      2) 作为隐性博弈的业绩度量（Top Agent 据此调整 influence）。
    """

    equity: float = 1.0
    total_return: float = 0.0
    return_7d: float = 0.0
    return_30d: float = 0.0
    sharpe_7d: float = 0.0
    max_drawdown: float = 0.0
    # Alpha（相对基准）—— Top Agent 真正用来评判 bottom 的指标；
    # 空仓在牛市里 alpha 为负，激进持仓在熊市里 alpha 也会被正确惩罚。
    alpha_total: float = 0.0
    alpha_7d: float = 0.0
    alpha_30d: float = 0.0
    in_market_ratio: float = 0.0  # 最近 30 天在市占比，反映"有没有真的下注"
    regime_accuracy: float = 0.5
    position_count: int = 0
    updated_at: Optional[date] = None


class BottomAgentSignal(BaseModel):
    """单个 Bottom Agent 提供给 Top Agent 的浓缩信号。

    只保留 Top Agent 做"套利"所需的最小信息：regime 判断 + 分标的 stance + 业绩记录。
    不重复回传全量 observation / retrieved，避免 Top Agent 被淹没。
    """

    agent_id: str
    agent_label: str
    persona_summary: str
    regime_label: str
    cash_bias: float
    market_view: str = ""
    summary: str = ""
    confidence: float = 0.0
    per_symbol: List[DualThesis] = Field(default_factory=list)
    virtual: VirtualPortfolioSnapshot = Field(default_factory=VirtualPortfolioSnapshot)
    influence_weight: float = 0.0
    used_fallback: bool = False


class HoldingDigest(BaseModel):
    """Top Agent 看见的持仓摘要（去掉事件/momentum 细节，只留资金管理关键字段）。"""

    symbol: str
    industry: str = ""
    weight: float = 0.0
    days_held: int = 0
    unrealized_return: float = 0.0
    drawdown_from_peak: float = 0.0
    trend_tag: str = ""


class OpportunityDigest(BaseModel):
    """Top Agent 看见的候选摘要。"""

    symbol: str
    industry: str = ""
    rank_score: float = 0.0
    trend_tag: str = ""
    event_readiness: str = ""


class CompressedMarketContext(BaseModel):
    """Top Agent 的"粗体市场视图"。

    设计原则：Top Agent 不看事件原文、不看 momentum 全量——那些已被 bottom agents 消化。
    它只看：regime / benchmark 走势 / portfolio / 每仓/每候选的简表。
    这样 Top Agent 的注意力就锁在"信谁、下多重"而不是重复分析基本面。
    """

    trade_date: date
    regime_hint: str
    market_trajectory: MarketTrajectory = Field(default_factory=MarketTrajectory)
    portfolio: PortfolioSnapshotV2
    holdings: List[HoldingDigest] = Field(default_factory=list)
    opportunities: List[OpportunityDigest] = Field(default_factory=list)
    prior_plan_review: Optional[PriorPlanReview] = None


class TopAgentDecisionTrace(BaseModel):
    """Top Agent 的"推理留痕"：存进 agent_decision.trader_memory.lessons 用于复盘。"""

    credibility_ranking: List[str] = Field(default_factory=list)  # agent_id 按可信度排序
    consensus_symbols: List[str] = Field(default_factory=list)
    divergence_symbols: List[str] = Field(default_factory=list)
    key_reasoning: str = ""
    # Plan-and-Execute 状态：replan 表示本日 Top LLM 新出战略，execute 表示沿用旧 plan。
    phase: str = "replan"            # "replan" | "execute"
    strategic_plan_id: str = ""
    strategic_issued_on: Optional[date] = None
    strategic_days_remaining: int = 0
    replan_trigger: str = ""         # none / expired / invalidation / majority_flip / cold_start
