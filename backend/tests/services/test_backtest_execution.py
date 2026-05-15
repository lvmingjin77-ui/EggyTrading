from datetime import date
from types import SimpleNamespace

from app.schemas import BacktestRequest, CandidateSignal, DailyBar, InstrumentRecord, MarketId, StrategyId
from app.services.backtest_service import Position
from app.services.backtest_service import BacktestService


def test_ineligible_target_weight_stays_cash_instead_of_reallocated():
    service = object.__new__(BacktestService)

    normalized = service._normalize_target_weights(
        eligible_targets=["CORE.SH", "SMALL.SH"],
        target_weights={
            "CORE.SH": 0.2239,
            "INELIGIBLE_A.SH": 0.1866,
            "INELIGIBLE_B.SH": 0.1866,
            "SMALL.SH": 0.0237,
        },
    )

    assert normalized == {
        "CORE.SH": 0.2239,
        "SMALL.SH": 0.0237,
    }


def test_no_equal_weight_fallback_when_all_positive_targets_are_ineligible():
    service = object.__new__(BacktestService)

    normalized = service._normalize_target_weights(
        eligible_targets=["OLD_HOLDING.SH"],
        target_weights={
            "NEW_A.SH": 0.25,
            "NEW_B.SH": 0.25,
        },
    )

    assert normalized == {}


def test_a_share_agent_candidates_are_filtered_by_execution_liquidity():
    service = object.__new__(BacktestService)
    request = BacktestRequest(
        market_id=MarketId.A_SHARE,
        strategy_id=StrategyId.MULTI_FACTOR,
        min_turnover=50_000_000,
    )
    trade_date = date(2025, 5, 15)
    bundle = _bundle(trade_date)
    history = {
        "LOW.SH": [_bar("LOW.SH", trade_date, turnover=30_000_000)],
        "OK.SH": [_bar("OK.SH", trade_date, turnover=90_000_000)],
        "NEXT.SH": [_bar("NEXT.SH", trade_date, turnover=80_000_000)],
    }
    candidates = [
        _candidate("LOW.SH", rank=1),
        _candidate("OK.SH", rank=2),
        _candidate("NEXT.SH", rank=3),
    ]

    filtered, reasons = service._filter_entry_eligible_candidates(
        request=request,
        bundle=bundle,
        history=history,
        symbol_prefix_lengths={symbol: 1 for symbol in history},
        candidate_signals=candidates,
        positions={symbol: Position() for symbol in history},
        decision_index=0,
        execution_index=0,
        blocked_symbols={},
    )

    assert [item.symbol for item in filtered] == ["OK.SH", "NEXT.SH"]
    assert [item.baseline_rank for item in filtered] == [1, 2]
    assert reasons == {"LOW.SH": "liquidity"}


def test_existing_holding_can_remain_candidate_below_entry_liquidity_floor():
    service = object.__new__(BacktestService)
    request = BacktestRequest(
        market_id=MarketId.A_SHARE,
        strategy_id=StrategyId.MULTI_FACTOR,
        min_turnover=50_000_000,
    )
    trade_date = date(2025, 5, 15)
    bundle = _bundle(trade_date)
    history = {"HELD.SH": [_bar("HELD.SH", trade_date, turnover=30_000_000)]}

    filtered, reasons = service._filter_entry_eligible_candidates(
        request=request,
        bundle=bundle,
        history=history,
        symbol_prefix_lengths={"HELD.SH": 1},
        candidate_signals=[_candidate("HELD.SH", rank=1)],
        positions={"HELD.SH": Position(quantity=1000, sellable_quantity=1000, average_cost=10)},
        decision_index=0,
        execution_index=0,
        blocked_symbols={},
    )

    assert [item.symbol for item in filtered] == ["HELD.SH"]
    assert reasons == {}


def _bundle(trade_date: date) -> SimpleNamespace:
    return SimpleNamespace(
        trade_dates=[trade_date],
        instruments={
            symbol: InstrumentRecord(
                symbol=symbol,
                name=symbol,
                industry="test",
                listed_date=date(2020, 1, 1),
                market="主板",
            )
            for symbol in ["LOW.SH", "OK.SH", "NEXT.SH", "HELD.SH"]
        },
    )


def _bar(symbol: str, trade_date: date, *, turnover: float) -> DailyBar:
    return DailyBar(
        trade_date=trade_date,
        symbol=symbol,
        open=10,
        high=10.2,
        low=9.8,
        close=10,
        volume=1_000_000,
        turnover=turnover,
    )


def _candidate(symbol: str, *, rank: int) -> CandidateSignal:
    return CandidateSignal(
        symbol=symbol,
        name=symbol,
        industry="test",
        market="主板",
        latest_close=10,
        latest_turnover=100_000_000,
        total_score=1.0 / rank,
        factor_scores={"score": 1.0 / rank},
        baseline_rank=rank,
        baseline_score_percentile=max(0.0, 1.0 - rank * 0.01),
    )
