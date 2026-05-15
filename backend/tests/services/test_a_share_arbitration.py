from datetime import date

from app.services.agent.a_share_arbitration import apply_a_share_top_constraints
from app.services.agent.contracts import (
    BottomAgentSignal,
    DailyObservation,
    DualThesis,
    HoldingObservation,
    MarketTrajectory,
    MomentumFeatures,
    OpportunityObservation,
    PlanDecision,
    PortfolioSnapshotV2,
    ThesisBranch,
    VirtualPortfolioSnapshot,
)


def test_defensive_allocator_blocks_single_trend_and_uses_quality_anchor():
    trade_date = date(2025, 4, 14)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="defensive",
        market_trajectory=MarketTrajectory(),
        portfolio=PortfolioSnapshotV2(
            cash=800000,
            cash_weight=0.8,
            gross_exposure=0.2,
            position_count=1,
        ),
        holdings=[
            HoldingObservation(
                symbol="HOLD.SH",
                industry="utility",
                weight=0.2,
                days_held=5,
                unrealized_return=0.01,
                drawdown_from_peak=-0.01,
                close_vs_ma20=0.0,
                close_vs_ma50=0.0,
                trend_tag="flat",
                momentum=MomentumFeatures(),
                recent_event_score=0.0,
                recent_event_sentiment="neutral",
            )
        ],
        opportunities=[
            _opportunity("TREND.SH", baseline_rank=10, baseline_score_percentile=0.4),
            _opportunity("QUAL.SH", baseline_rank=1, baseline_score_percentile=0.9),
        ],
    )
    top_plan = PlanDecision(
        trade_date=trade_date,
        regime_label="defensive",
        cash_bias=0.4,
        confidence=0.7,
        per_symbol=[
            _dual("TREND.SH", "open", 0.25),
            _dual("HOLD.SH", "hold", 0.2),
        ],
    )
    bottom_signals = [
        _signal(
            "trend",
            [_dual("TREND.SH", "open", 0.2), _dual("QUAL.SH", "watch", 0.0)],
            trade_date,
        ),
        _signal(
            "quality",
            [
                _dual("QUAL.SH", "open", 0.2),
                _dual("TREND.SH", "pass", 0.0, confidence=0.75, rationale="quality_state=mixed"),
            ],
            trade_date,
        ),
        _signal("rebound", [_dual("HOLD.SH", "hold", 0.2)], trade_date),
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 2,
            "max_position_weight": 0.3,
            "max_gross_exposure": 0.8,
            "recent_exit_bars": {},
        },
    )

    decisions = {dual.symbol: dual for dual in adjusted.per_symbol}
    assert decisions["TREND.SH"].final_stance == "pass"
    assert decisions["TREND.SH"].target_weight == 0
    assert decisions["QUAL.SH"].final_stance == "open"
    assert decisions["QUAL.SH"].target_weight > 0
    assert decisions["HOLD.SH"].final_stance in {"hold", "add", "reduce"}
    assert decisions["HOLD.SH"].target_weight > 0


def test_market_stress_caps_gross_exposure_before_symbol_allocation():
    trade_date = date(2025, 4, 14)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="defensive",
        market_trajectory=MarketTrajectory(
            benchmark_5d=-0.05,
            benchmark_20d=-0.08,
            benchmark_volatility_20d=0.04,
            breadth=0.2,
        ),
        portfolio=PortfolioSnapshotV2(
            cash=1000000,
            cash_weight=1.0,
            gross_exposure=0.0,
            position_count=0,
        ),
        opportunities=[
            _opportunity("QUAL1.SH", baseline_rank=1, baseline_score_percentile=0.95),
            _opportunity("QUAL2.SH", baseline_rank=2, baseline_score_percentile=0.90),
            _opportunity("QUAL3.SH", baseline_rank=3, baseline_score_percentile=0.85),
        ],
    )
    top_plan = PlanDecision(
        trade_date=trade_date,
        regime_label="defensive",
        cash_bias=0.0,
        confidence=0.8,
        per_symbol=[
            _dual("QUAL1.SH", "open", 0.3, confidence=0.85),
            _dual("QUAL2.SH", "open", 0.3, confidence=0.82),
            _dual("QUAL3.SH", "open", 0.3, confidence=0.80),
        ],
    )
    bottom_signals = [
        _signal(
            "quality",
            [
                _dual("QUAL1.SH", "open", 0.2, confidence=0.85),
                _dual("QUAL2.SH", "open", 0.2, confidence=0.82),
                _dual("QUAL3.SH", "open", 0.2, confidence=0.80),
            ],
            trade_date,
        ),
        _signal("rebound", [_dual("QUAL1.SH", "open", 0.2, confidence=0.75)], trade_date),
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 3,
            "max_position_weight": 0.3,
            "max_gross_exposure": 0.95,
            "recent_exit_bars": {},
        },
    )

    gross = sum(dual.target_weight for dual in adjusted.per_symbol if dual.target_weight > 0)
    assert gross < 0.75
    assert adjusted.cash_bias > 0.25


def test_baseline_core_survives_weak_bottom_indifference():
    trade_date = date(2025, 5, 12)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="selective",
        market_trajectory=MarketTrajectory(),
        portfolio=PortfolioSnapshotV2(cash=1000000, cash_weight=1.0, gross_exposure=0.0, position_count=0),
        opportunities=[
            _opportunity("BASE1.SH", baseline_rank=1, baseline_score_percentile=0.95),
            _opportunity("BASE2.SH", baseline_rank=2, baseline_score_percentile=0.90),
            _opportunity("BASE3.SH", baseline_rank=3, baseline_score_percentile=0.85),
        ],
    )
    top_plan = PlanDecision(trade_date=trade_date, regime_label="selective", confidence=0.6, per_symbol=[])
    bottom_signals = [
        _signal("trend", [_dual("BASE1.SH", "watch", 0.0, confidence=0.45)], trade_date),
        _signal("quality", [_dual("BASE2.SH", "pass", 0.0, confidence=0.50)], trade_date),
        _signal("catalyst", [_dual("BASE3.SH", "watch", 0.0, confidence=0.40)], trade_date),
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 3,
            "max_position_weight": 0.35,
            "max_gross_exposure": 0.95,
            "recent_exit_bars": {},
        },
    )

    weights = {dual.symbol: dual.target_weight for dual in adjusted.per_symbol}
    assert weights["BASE1.SH"] > 0
    assert weights["BASE2.SH"] > 0
    assert weights["BASE3.SH"] > 0


def test_quality_risk_veto_removes_baseline_component():
    trade_date = date(2025, 5, 12)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="selective",
        market_trajectory=MarketTrajectory(),
        portfolio=PortfolioSnapshotV2(cash=1000000, cash_weight=1.0, gross_exposure=0.0, position_count=0),
        opportunities=[
            _opportunity("RISK.SH", baseline_rank=1, baseline_score_percentile=0.95),
            _opportunity("BASE2.SH", baseline_rank=2, baseline_score_percentile=0.90),
            _opportunity("BASE3.SH", baseline_rank=3, baseline_score_percentile=0.85),
        ],
    )
    top_plan = PlanDecision(trade_date=trade_date, regime_label="selective", confidence=0.6, per_symbol=[])
    bottom_signals = [
        _signal(
            "quality",
            [_dual("RISK.SH", "pass", 0.0, confidence=0.82, rationale="quality_state=fragile_quality")],
            trade_date,
        ),
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 2,
            "max_position_weight": 0.4,
            "max_gross_exposure": 0.95,
            "recent_exit_bars": {},
        },
    )

    weights = {dual.symbol: dual.target_weight for dual in adjusted.per_symbol}
    assert weights.get("RISK.SH", 0.0) == 0.0
    assert weights["BASE2.SH"] > 0
    assert weights["BASE3.SH"] > 0


def test_baseline_core_fills_from_executable_backup_ranks_after_veto():
    trade_date = date(2025, 5, 12)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="selective",
        market_trajectory=MarketTrajectory(),
        portfolio=PortfolioSnapshotV2(cash=1000000, cash_weight=1.0, gross_exposure=0.0, position_count=0),
        opportunities=[
            _opportunity("RISK.SH", baseline_rank=1, baseline_score_percentile=1.0),
            _opportunity("BACKUP9.SH", baseline_rank=9, baseline_score_percentile=0.65),
            _opportunity("BACKUP10.SH", baseline_rank=10, baseline_score_percentile=0.60),
        ],
    )
    top_plan = PlanDecision(trade_date=trade_date, regime_label="selective", confidence=0.6, per_symbol=[])
    bottom_signals = [
        _signal(
            "quality",
            [_dual("RISK.SH", "pass", 0.0, confidence=0.9, rationale="quality_state=fragile_quality")],
            trade_date,
        )
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 2,
            "max_position_weight": 0.4,
            "max_gross_exposure": 0.95,
            "recent_exit_bars": {},
        },
    )

    weights = {dual.symbol: dual.target_weight for dual in adjusted.per_symbol}
    assert weights.get("RISK.SH", 0.0) == 0.0
    assert weights["BACKUP9.SH"] > 0
    assert weights["BACKUP10.SH"] > 0


def test_price_only_satellite_cannot_replace_baseline_core():
    trade_date = date(2025, 5, 12)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="selective",
        market_trajectory=MarketTrajectory(),
        portfolio=PortfolioSnapshotV2(cash=1000000, cash_weight=1.0, gross_exposure=0.0, position_count=0),
        opportunities=[
            _opportunity("BASE1.SH", baseline_rank=1, baseline_score_percentile=0.95),
            _opportunity("BASE2.SH", baseline_rank=2, baseline_score_percentile=0.90),
            _opportunity("PRICE.SH", baseline_rank=8, baseline_score_percentile=0.20),
        ],
    )
    top_plan = PlanDecision(
        trade_date=trade_date,
        regime_label="selective",
        confidence=0.7,
        per_symbol=[_dual("PRICE.SH", "open", 0.3, confidence=0.8)],
    )
    bottom_signals = [
        _signal("trend", [_dual("PRICE.SH", "open", 0.2, confidence=0.85)], trade_date),
        _signal("rebound", [_dual("PRICE.SH", "open", 0.2, confidence=0.82)], trade_date),
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 2,
            "max_position_weight": 0.4,
            "max_gross_exposure": 0.95,
            "recent_exit_bars": {},
        },
    )

    weights = {dual.symbol: dual.target_weight for dual in adjusted.per_symbol}
    assert weights["BASE1.SH"] > 0
    assert weights["BASE2.SH"] > 0
    assert weights.get("PRICE.SH", 0.0) == 0.0


def test_multimodal_satellite_still_cannot_displace_full_baseline_core():
    trade_date = date(2025, 5, 12)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="selective",
        market_trajectory=MarketTrajectory(),
        portfolio=PortfolioSnapshotV2(cash=1000000, cash_weight=1.0, gross_exposure=0.0, position_count=0),
        opportunities=[
            _opportunity("BASE1.SH", baseline_rank=1, baseline_score_percentile=0.95),
            _opportunity("BASE2.SH", baseline_rank=2, baseline_score_percentile=0.90),
            _opportunity("SAT.SH", baseline_rank=9, baseline_score_percentile=0.30),
        ],
    )
    top_plan = PlanDecision(
        trade_date=trade_date,
        regime_label="selective",
        confidence=0.7,
        per_symbol=[_dual("SAT.SH", "open", 0.3, confidence=0.9)],
    )
    bottom_signals = [
        _signal("quality", [_dual("SAT.SH", "open", 0.2, confidence=0.9)], trade_date),
        _signal("catalyst", [_dual("SAT.SH", "open", 0.2, confidence=0.9)], trade_date),
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 2,
            "max_position_weight": 0.4,
            "max_gross_exposure": 0.95,
            "recent_exit_bars": {},
        },
    )

    weights = {dual.symbol: dual.target_weight for dual in adjusted.per_symbol}
    assert weights["BASE1.SH"] > 0
    assert weights["BASE2.SH"] > 0
    assert weights.get("SAT.SH", 0.0) == 0.0


def test_multimodal_satellite_can_use_open_slot_without_replacing_core():
    trade_date = date(2025, 5, 12)
    observation = DailyObservation(
        trade_date=trade_date,
        regime_hint="selective",
        market_trajectory=MarketTrajectory(),
        portfolio=PortfolioSnapshotV2(cash=1000000, cash_weight=1.0, gross_exposure=0.0, position_count=0),
        opportunities=[
            _opportunity("BASE1.SH", baseline_rank=1, baseline_score_percentile=0.95),
            _opportunity("SAT.SH", baseline_rank=0, baseline_score_percentile=0.0),
        ],
    )
    top_plan = PlanDecision(
        trade_date=trade_date,
        regime_label="selective",
        confidence=0.7,
        per_symbol=[_dual("SAT.SH", "open", 0.3, confidence=0.9)],
    )
    bottom_signals = [
        _signal("quality", [_dual("SAT.SH", "open", 0.2, confidence=0.9)], trade_date),
        _signal("catalyst", [_dual("SAT.SH", "open", 0.2, confidence=0.9)], trade_date),
    ]

    adjusted = apply_a_share_top_constraints(
        plan=top_plan,
        observation=observation,
        bottom_signals=bottom_signals,
        policy={
            "max_positions": 2,
            "max_position_weight": 0.4,
            "max_gross_exposure": 0.95,
            "recent_exit_bars": {},
        },
    )

    weights = {dual.symbol: dual.target_weight for dual in adjusted.per_symbol}
    assert weights["BASE1.SH"] > 0
    assert 0 < weights["SAT.SH"] <= 0.16


def _dual(symbol: str, stance: str, weight: float, confidence: float = 0.7, rationale: str = "") -> DualThesis:
    return DualThesis(
        symbol=symbol,
        bull=ThesisBranch(stance="bull", confidence=confidence, key_evidence=["support"]),
        bear=ThesisBranch(stance="bear", confidence=1 - confidence, key_evidence=[]),
        final_stance=stance,
        final_confidence=confidence,
        target_weight=weight,
        horizon_days=10 if weight else 0,
        rationale=rationale,
    )


def _signal(agent_id: str, duals: list[DualThesis], trade_date: date) -> BottomAgentSignal:
    return BottomAgentSignal(
        agent_id=agent_id,
        agent_label=agent_id,
        persona_summary="",
        regime_label="defensive",
        cash_bias=0.3,
        confidence=0.7,
        per_symbol=duals,
        virtual=VirtualPortfolioSnapshot(
            updated_at=trade_date,
            in_market_ratio=1,
            position_count=1,
        ),
    )


def _opportunity(symbol: str, *, baseline_rank: int, baseline_score_percentile: float) -> OpportunityObservation:
    return OpportunityObservation(
        symbol=symbol,
        industry="utility",
        rank_score=0.8,
        baseline_rank=baseline_rank,
        baseline_score_percentile=baseline_score_percentile,
        close_vs_ma20=0.0,
        close_vs_ma50=0.0,
        trend_tag="flat",
        momentum=MomentumFeatures(),
        leadership_state="normal",
        quality_state="high_quality",
        valuation_state="supported",
        event_readiness="thin_catalyst",
        crowding_risk="normal",
        recent_event_score=0.0,
        lead_event_type="",
    )
