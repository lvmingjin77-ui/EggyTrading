from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class StrategyId(str, Enum):
    BUY_AND_HOLD = "buy_and_hold"
    DUAL_MA = "dual_ma"
    RELATIVE_MOMENTUM = "relative_momentum"
    TREND_LEADER = "trend_leader"
    MULTI_FACTOR = "multi_factor"
    US_SINGLE_AGENT = "us_single_agent"
    US_SINGLE_AGENT_V2 = "us_single_agent_v2"
    US_MULTI_AGENT = "us_multi_agent"


class MarketId(str, Enum):
    A_SHARE = "a_share"
    US_STOCK = "us_stock"


@dataclass(frozen=True)
class DailyBar:
    trade_date: date
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    turnover: float
    adj_factor: float = 1.0
    is_suspended: bool = False
    is_st: bool = False
    up_limit: float | None = None
    down_limit: float | None = None


@dataclass(frozen=True)
class InstrumentRecord:
    symbol: str
    name: str
    industry: str
    listed_date: date
    market: str
    delisted_date: Optional[date] = None
    list_status: str = "L"


@dataclass(frozen=True)
class TradeCalendarDay:
    trade_date: date
    is_open: bool
    pretrade_date: Optional[date] = None


@dataclass(frozen=True)
class DatasetBundle:
    dataset_id: str
    benchmark_symbol: str
    trade_dates: List[date]
    price_history: Dict[str, List[DailyBar]]
    daily_basic_history: Dict[str, Dict[date, "DailyBasicRecord"]]
    financial_history: Dict[str, List["FinancialIndicatorRecord"]]
    event_history: Dict[str, Dict[date, List["DatasetEventRecord"]]]
    benchmark_history: List[DailyBar]
    instruments: Dict[str, InstrumentRecord]


@dataclass(frozen=True)
class DailyBasicRecord:
    trade_date: date
    symbol: str
    turnover_rate: float | None = None
    pe_ttm: float | None = None
    pb: float | None = None
    total_mv: float | None = None
    circ_mv: float | None = None


@dataclass(frozen=True)
class FinancialIndicatorRecord:
    symbol: str
    ann_date: date
    end_date: date
    roe: float | None = None
    roa: float | None = None
    grossprofit_margin: float | None = None
    netprofit_yoy: float | None = None
    revenue_yoy: float | None = None
    ocf_to_or: float | None = None


@dataclass(frozen=True)
class DatasetEventRecord:
    symbol: str
    event_date: date
    event_type: str
    source: str
    title: str
    published_at: Optional[datetime] = None
    summary: str = ""
    sentiment: str = "neutral"
    score: float = 0.5
    value: float | None = None
    metadata: Dict[str, Any] | None = None


class DatasetSummary(BaseModel):
    dataset_id: str
    market_id: MarketId = MarketId.A_SHARE
    name: str
    source_type: str
    status: str
    benchmark_symbol: str
    start_date: date
    end_date: date
    symbol_count: int
    created_at: datetime
    notes: List[str]


class DatasetCoverage(BaseModel):
    bar_count: int
    daily_basic_count: int
    financial_count: int
    event_count: int
    news_event_count: int = 0
    earnings_event_count: int = 0
    transcript_event_count: int = 0
    estimate_event_count: int = 0
    suspension_days: int
    st_bar_count: int = 0
    limit_price_bar_count: int = 0
    delisted_symbol_count: int = 0
    dividend_events: int
    earnings_events: int
    disclosure_events: int


class DatasetDetail(BaseModel):
    summary: DatasetSummary
    coverage: DatasetCoverage


class StrategyDefinition(BaseModel):
    strategy_id: StrategyId
    name: str
    description: str
    parameter_schema: Dict[str, Dict[str, object]]


class DataImportRequest(BaseModel):
    market_id: MarketId = Field(default=MarketId.A_SHARE)
    name: Optional[str] = None
    start_date: date
    end_date: date
    symbols: List[str] = Field(default_factory=list)
    symbol_limit: int = Field(default=20, ge=1, le=500)
    benchmark_symbol: str = Field(default="000300.SH")


class DataImportProfile(BaseModel):
    symbol_count: int
    bar_count: int
    daily_basic_count: int
    financial_count: int
    event_count: int
    benchmark_bar_count: int
    st_bar_count: int = 0
    limit_bar_count: int = 0
    delisted_symbol_count: int = 0


class DataImportResponse(BaseModel):
    dataset_id: str
    market_id: MarketId = MarketId.A_SHARE
    name: str
    source_type: str
    benchmark_symbol: str
    imported_symbols: int
    start_date: date
    end_date: date
    notes: List[str]
    profile: DataImportProfile


class BacktestRequest(BaseModel):
    experiment_name: Optional[str] = None
    market_id: MarketId = Field(default=MarketId.A_SHARE)
    dataset_id: str = Field(default="sample_a_share_v1")
    strategy_id: StrategyId
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    initial_capital: float = Field(default=1_000_000, gt=0)
    commission_rate: float = Field(default=0.0003, ge=0)
    stamp_duty_rate: float = Field(default=0.001, ge=0)
    slippage_rate: float = Field(default=0.0005, ge=0)
    execution_profile: Literal["realistic", "research", "frictionless"] = Field(
        default="research",
        description=(
            "执行成本档位（仅美股链路生效）。"
            "realistic=当前严格成本；research=去掉对美股不适用的 0.1% 印花税 + 5% 终止惩罚、保留手续费/滑点/冲击；"
            "frictionless=零成本，用于与未含成本的学术基线（FinMem/FinAgent/TradingAgents）对齐。"
        ),
    )
    max_positions: int = Field(default=3, ge=1, le=10)
    rebalance_interval: int = Field(default=5, ge=1, le=60)
    min_listing_days: int = Field(default=120, ge=0, le=5000)
    min_turnover: float = Field(default=50_000_000, ge=0)
    max_position_weight: float = Field(default=0.4, gt=0, le=1)
    max_gross_exposure: float = Field(default=0.95, gt=0, le=1)
    max_industry_weight: float = Field(default=0.45, gt=0, le=1)
    max_estimated_turnover_ratio: float = Field(default=0.75, gt=0, le=2)
    use_limit_price_guard: bool = True
    use_one_price_board_guard: bool = True
    enable_agent_overlay: bool = True
    agent_max_candidates: int = Field(default=8, ge=2, le=20)
    agent_model: Optional[str] = None
    market_whitelist: List[str] = Field(default_factory=list)
    industry_whitelist: List[str] = Field(default_factory=list)
    industry_blacklist: List[str] = Field(default_factory=list)
    symbol_whitelist: List[str] = Field(default_factory=list)
    parameters: Dict[str, float] = Field(default_factory=dict)
    enable_regime_risk_control: bool = Field(
        default=True,
        description="Phase 0: 允许 risk engine 根据 agent 输出的 regime/cash_bias 动态收缩敞口。",
    )
    enable_agent_consistency_check: bool = Field(
        default=True,
        description="Phase 0: 对 trader LLM 输出做 holding/dossier/intent 三方对齐校准。",
    )
    enable_event_sentiment_scoring: bool = Field(
        default=True,
        description="Phase 0: 启用事件文本级情感/重要性启发式打分，替换默认的 neutral=0.5。",
    )
    enable_relative_time_framing: bool = Field(
        default=True,
        description="Phase 0: 向 LLM 输入相对时间标签（T/T-1/T-5/T-20）避免预训练泄漏。",
    )
    anonymize_symbols: bool = Field(
        default=False,
        description="Phase 0: 在 LLM 上下文中把股票代码替换为 A01/A02…，用于盲测/查验泄漏。",
    )
    enable_bear_advocate: bool = Field(
        default=False,
        description="Phase 1: 运行 Bear-Advocate 子 agent，为每个机会生成 invalidation/bear evidence。",
    )
    enable_holding_guard: bool = Field(
        default=True,
        description="Phase 1: 非调仓日启用轻量持仓 invalidation 监控，必要时强制退出。",
    )
    holding_guard_drawdown_threshold: float = Field(
        default=0.08,
        ge=0.01,
        le=0.5,
        description="Phase 1: 持仓监控从 decision 日收盘起的最大浮亏触发阈值。",
    )
    holding_guard_break_lookback: int = Field(
        default=20,
        ge=5,
        le=120,
        description="Phase 1: 持仓监控的趋势参考窗口天数。",
    )
    enable_reflection: bool = Field(
        default=True,
        description="Phase 1: 回测尾部运行 Post-hoc Reflection，将经验沉淀到 agent_beliefs。",
    )
    enable_belief_injection: bool = Field(
        default=True,
        description="Phase 1: 在每次调仓时向 LLM 注入历史 belief 摘要。",
    )
    max_injected_beliefs: int = Field(
        default=6,
        ge=0,
        le=30,
        description="Phase 1: 每次最多注入的 belief 数。",
    )
    enable_self_consistency: bool = Field(
        default=False,
        description="Phase 1: 在调仓日对 trader LLM 做多次采样，按投票/中位数聚合。",
    )
    self_consistency_samples: int = Field(
        default=1,
        ge=1,
        le=7,
        description="Phase 1: self-consistency 采样数。",
    )
    self_consistency_temperature: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Phase 1: self-consistency 的温度。",
    )
    llm_seed: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "传给 LLM 的固定随机种子（DeepSeek 等支持 seed 参数）。"
            "配合 temperature 极低时，同一 config 多次回测可复现同一条轨迹，用于方法稳定性验证；"
            "留空则不固定，适合做 stability sweep。"
        ),
    )
    reset_agent_memory: bool = Field(
        default=False,
        description=(
            "回测开始前清空该市场的 agent_beliefs / agent_episodes。"
            "用于可复现性实验：消除跨回测 memory 累积导致的轨迹漂移。"
            "日常训练场景请保持关闭，让 agent 能跨回测学习。"
        ),
    )


class MetricSnapshot(BaseModel):
    total_return: float
    annual_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    benchmark_return: float
    excess_return: float
    trade_count: int


class EquityPoint(BaseModel):
    trade_date: date
    equity: float
    benchmark_equity: float
    drawdown: float


class TradeRecord(BaseModel):
    trade_date: date
    symbol: str
    side: str
    quantity: int
    price: float
    notional: float
    commission: float
    stamp_duty: float


class PositionSnapshot(BaseModel):
    trade_date: date
    symbol: str
    name: str = ""
    industry: str = ""
    quantity: int
    market_value: float
    weight: float


class YearlyReturn(BaseModel):
    year: int
    return_rate: float
    benchmark_return: float
    excess_return: float


class MonthlyReturn(BaseModel):
    month: str
    return_rate: float


class DrawdownWindow(BaseModel):
    start_date: date
    trough_date: date
    end_date: Optional[date]
    drawdown: float


class RiskReport(BaseModel):
    avg_position_count: float
    peak_position_weight: float
    turnover_ratio: float
    liquidity_filtered_signals: int
    listing_filtered_signals: int
    limit_blocked_buys: int
    limit_blocked_sells: int
    one_price_blocked_buys: int
    one_price_blocked_sells: int
    weight_capped_orders: int
    drawdown_windows: List[DrawdownWindow]


class RobustnessReport(BaseModel):
    in_sample_return: float
    out_of_sample_return: float
    full_period_benchmark_return: float
    positive_months: int
    negative_months: int
    yearly_returns: List[YearlyReturn]
    monthly_returns: List[MonthlyReturn]


class IndustryExposure(BaseModel):
    industry: str
    weight: float


class MarketContextSnapshot(BaseModel):
    trade_date: date
    benchmark_20d_return: float
    benchmark_60d_return: float
    universe_breadth: float
    average_turnover: float
    median_pb: float
    median_pe_ttm: float
    median_total_mv: float
    macro_regime: str = ""
    rates_regime: str = ""
    curve_regime: str = ""
    vol_regime: str = ""
    fed_funds: float | None = None
    ust10y: float | None = None
    ust2y: float | None = None
    vix: float | None = None
    yield_curve_10y2y: float | None = None
    financial_stress: float | None = None
    macro_news_summary: str = ""
    macro_news_polarity: str = ""
    macro_news_importance: str = ""
    macro_news_event_type: str = ""


class RiskOverlayRecord(BaseModel):
    trade_date: date
    selected_symbols: List[str]
    requested_weights: Dict[str, float] = Field(default_factory=dict)
    adjusted_weights: Dict[str, float]
    gross_exposure: float
    estimated_turnover_ratio: float
    removed_symbols: List[str]
    capped_symbols: List[str]
    industry_exposures: List[IndustryExposure]
    redistributed_weight: float = 0.0
    notes: List[str]


class RebalanceExecutionRecord(BaseModel):
    decision_date: date
    execution_date: date
    pre_trade_weights: Dict[str, float]
    intended_target_weights: Dict[str, float]
    feasible_target_weights: Dict[str, float]
    eligible_target_weights: Dict[str, float]
    executed_target_weights: Dict[str, float]
    blocked_symbols: List[str] = Field(default_factory=list)
    ineligible_symbols: List[str] = Field(default_factory=list)
    ineligible_reasons: Dict[str, str] = Field(default_factory=dict)
    candidate_ineligible_reasons: Dict[str, str] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)


class EventTag(BaseModel):
    symbol: str
    trade_date: date
    category: str
    label: str
    sentiment: str
    score: float


class OverlayBenchmarkComparison(BaseModel):
    baseline_metrics: MetricSnapshot
    total_return_delta: float
    annual_return_delta: float
    max_drawdown_delta: float
    sharpe_ratio_delta: float
    excess_return_delta: float
    trade_count_delta: int
    summary: str


class AgentInsight(BaseModel):
    headline: str
    summary: str
    strengths: List[str]
    risks: List[str]
    next_steps: List[str]
    confidence: float


class DeepResearchInsightMeta(BaseModel):
    """前端随 grounding 一并传入的实验元信息，便于 LLM 叙述对齐上下文。"""

    experiment_id: Optional[str] = None
    strategy_id: str = ""
    dataset_id: str = ""
    experiment_name: Optional[str] = None


class DeepResearchInsightRequest(BaseModel):
    """可选「LLM 深度解读」：由前端传入当前回测结果的原始结构化子集。"""

    metrics: MetricSnapshot
    risk_report: RiskReport
    robustness_report: RobustnessReport
    meta: Optional[DeepResearchInsightMeta] = None
    latest_positions: List[PositionSnapshot] = Field(default_factory=list)
    rule_based_insight: Optional[AgentInsight] = None
    overlay_benchmark: Optional[OverlayBenchmarkComparison] = None
    agent_model: Optional[str] = None


class DeepResearchInsightResponse(BaseModel):
    insight: AgentInsight
    disclaimer_zh: str = "生成内容，请核对原始数据。"


class CandidateSignal(BaseModel):
    symbol: str
    name: str
    industry: str
    market: str
    latest_close: float
    latest_turnover: float
    total_score: float
    factor_scores: Dict[str, float]
    baseline_rank: int = 0
    baseline_score_percentile: float = 0.0
    recent_event_count: int = 0
    recent_event_types: List[str] = Field(default_factory=list)
    event_tags: List[str] = Field(default_factory=list)


class ResearchCard(BaseModel):
    symbol: str
    direction: str
    action: str = "reject"
    stance: str = "monitor"
    score: float
    confidence: float
    horizon: str
    summary: str
    thesis: str
    key_drivers: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)
    invalidation: str = ""
    lead_event_type: str = ""
    lead_event_title: str = ""
    supporting_events: List[str] = Field(default_factory=list)
    memory_cases: List[str] = Field(default_factory=list)
    entry_reason_type: str = ""
    reason_code: str = ""
    risk_bucket: str = ""
    exit_trigger: str = ""
    thesis_decay_date: str = ""


class HoldingReview(BaseModel):
    symbol: str
    action: str
    thesis_status: str
    confidence: float
    summary: str
    thesis: str
    risks: List[str] = Field(default_factory=list)
    invalidation: str = ""
    horizon_days: int = 0
    target_weight: float | None = None
    priority: int = 0


class OpportunityDossier(BaseModel):
    symbol: str
    action: str
    confidence: float
    summary: str
    thesis: str
    edge_source: str = ""
    catalyst: str = ""
    risk_bucket: str = ""
    style_fit: str = ""
    why_now: str = ""
    why_not_cash: str = ""
    risks: List[str] = Field(default_factory=list)
    invalidation: str = ""
    horizon_days: int = 0
    target_weight: float | None = None


class TradeIntent(BaseModel):
    symbol: str
    action: str
    target_weight: float
    confidence: float
    thesis: str
    invalidation: str = ""
    horizon_days: int = 0
    rationale: str = ""
    priority: int = 0


class TraderMemorySnapshot(BaseModel):
    focus_symbols: List[str] = Field(default_factory=list)
    open_theses: Dict[str, str] = Field(default_factory=dict)
    lessons: List[str] = Field(default_factory=list)
    caution_flags: List[str] = Field(default_factory=list)


class BearCaseRecord(BaseModel):
    symbol: str
    bear_probability: float
    thesis_flaws: List[str] = Field(default_factory=list)
    invalidation_evidence: List[str] = Field(default_factory=list)
    downside_risks: List[str] = Field(default_factory=list)
    summary: str = ""


class MultiAgentBottomView(BaseModel):
    """Bottom Agent 呈现给前端/分析的结构化视图。"""

    agent_id: str
    agent_label: str
    persona_summary: str = ""
    regime_label: str = ""
    cash_bias: float = 0.0
    confidence: float = 0.0
    market_view: str = ""
    summary: str = ""
    virtual_total_return: float = 0.0
    virtual_return_7d: float = 0.0
    virtual_return_30d: float = 0.0
    virtual_sharpe_7d: float = 0.0
    virtual_max_drawdown: float = 0.0
    virtual_alpha_total: float = 0.0
    virtual_alpha_7d: float = 0.0
    virtual_alpha_30d: float = 0.0
    in_market_ratio: float = 0.0
    regime_accuracy: float = 0.0
    position_count: int = 0
    influence_weight: float = 0.0
    used_fallback: bool = False
    stance_distribution: Dict[str, int] = Field(default_factory=dict)
    top_picks: List[Dict[str, Any]] = Field(default_factory=list)


class TopTraceView(BaseModel):
    """Top Agent Plan-and-Execute 留痕，供前端/分析使用。"""

    phase: str = "replan"                  # "replan" | "execute"
    strategic_plan_id: str = ""
    strategic_issued_on: Optional[date] = None
    strategic_days_remaining: int = 0
    replan_trigger: str = ""               # cold_start|expired|invalidation|majority_flip|new_opportunity|none
    key_reasoning: str = ""


class MultiAgentTrace(BaseModel):
    """多智能体决策的完整留痕：Top Agent 的推理 + 三位 Bottom 的信号快照。"""

    credibility_ranking: List[str] = Field(default_factory=list)
    consensus_symbols: List[str] = Field(default_factory=list)
    divergence_symbols: List[str] = Field(default_factory=list)
    key_reasoning: str = ""
    bottom_signals: List[MultiAgentBottomView] = Field(default_factory=list)
    top_trace: Optional[TopTraceView] = None   # P&E 阶段留痕


class ReflectionBelief(BaseModel):
    belief_id: str
    market_id: MarketId = MarketId.US_STOCK
    scope: str = "general"
    regime: Optional[str] = None
    industry: Optional[str] = None
    pattern: str = ""
    lesson: str
    support_count: int = 1
    avg_return: float = 0.0
    win_rate: float = 0.0
    created_at: Optional[datetime] = None
    last_seen_at: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentDecisionRecord(BaseModel):
    rebalance_date: date
    candidate_signals: List[CandidateSignal]
    selected_symbols: List[str]
    target_weights: Dict[str, float]
    actionable_symbols: List[str] = Field(default_factory=list)
    rejected_symbols: List[str]
    summary: str
    confidence: float
    used_fallback: bool
    market_view: str = ""
    regime_label: str = ""
    portfolio_cash_weight: float = 0.0
    cash_bias: float = 0.0
    holding_horizon_days: int = 0
    replacement_order: List[str] = Field(default_factory=list)
    exit_order: List[str] = Field(default_factory=list)
    holding_reviews: List[HoldingReview] = Field(default_factory=list)
    opportunity_dossiers: List[OpportunityDossier] = Field(default_factory=list)
    trade_intents: List[TradeIntent] = Field(default_factory=list)
    trader_memory: TraderMemorySnapshot = Field(default_factory=TraderMemorySnapshot)
    research_cards: List[ResearchCard] = Field(default_factory=list)
    constructor_notes: List[str] = Field(default_factory=list)
    target_weight_source: str = "llm"
    single_name_state: str = ""
    single_name_transition: str = ""
    edge_gap: float | None = None
    single_name_memory: Dict[str, Any] = Field(default_factory=dict)
    bear_cases: List[BearCaseRecord] = Field(default_factory=list)
    belief_snapshots: List[str] = Field(default_factory=list)
    consistency_adjustments: List[str] = Field(default_factory=list)
    sampling_votes: Dict[str, int] = Field(default_factory=dict)
    fallback_reason: Optional[str] = None
    multi_agent_trace: Optional[MultiAgentTrace] = None


class BacktestResponse(BaseModel):
    experiment_id: str
    request: BacktestRequest
    metrics: MetricSnapshot
    risk_report: RiskReport
    robustness_report: RobustnessReport
    agent_insight: AgentInsight
    agent_decisions: List[AgentDecisionRecord]
    market_contexts: List[MarketContextSnapshot]
    risk_overlays: List[RiskOverlayRecord]
    rebalance_executions: List[RebalanceExecutionRecord] = Field(default_factory=list)
    event_tags: List[EventTag]
    overlay_benchmark: Optional[OverlayBenchmarkComparison] = None
    equity_curve: List[EquityPoint]
    trades: List[TradeRecord]
    latest_positions: List[PositionSnapshot]
    reflection_beliefs: List[ReflectionBelief] = Field(default_factory=list)
    notes: List[str]


class ExperimentSummary(BaseModel):
    experiment_id: str
    market_id: MarketId = MarketId.A_SHARE
    name: Optional[str]
    dataset_id: str
    strategy_id: StrategyId
    created_at: datetime
    total_return: float
    annual_return: float
    max_drawdown: float
    sharpe_ratio: float


class ExperimentDetail(BaseModel):
    summary: ExperimentSummary
    result: BacktestResponse


class ExperimentCompareRequest(BaseModel):
    experiment_ids: List[str] = Field(min_length=2, max_length=5)


class ExperimentCompareResponse(BaseModel):
    experiments: List[ExperimentDetail]
    agent_insight: AgentInsight
