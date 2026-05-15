"""VirtualPortfolio：为每个 Bottom Agent 维护一份"影子组合"。

每天按 bottom agent 自己的 PlanDecision.per_symbol.target_weight 虚拟换手，
用真实 price history 滚动 equity。同时记录**相对基准的 alpha**——这是 Top Agent
判断 bottom 谁可信的关键指标：

  - 绝对收益只会奖励"最少动"的 agent（牛市空仓派=亏损最少）；
  - alpha = strategy_return - benchmark_return：空仓吃不到涨 → alpha 为负，
    做空下跌资产或做多上涨资产 → alpha 为正。这样"不下注/只会多头"都会被正确检验。

只依赖 DailyBar / PlanDecision。零交易成本（Bottom 追求 signal 纯度，摩擦由
Top Agent 的真实仓位承担）。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from statistics import mean, pstdev
from typing import Deque, Dict, List, Mapping, Optional

from ...schemas import DailyBar
from .contracts import PlanDecision, VirtualPortfolioSnapshot


@dataclass
class _RegimeCall:
    trade_date: date
    regime_label: str
    benchmark_close: float


@dataclass
class VirtualPortfolio:
    agent_id: str
    cash_weight: float = 1.0
    weights: Dict[str, float] = field(default_factory=dict)
    last_update: Optional[date] = None
    last_index: Optional[int] = None
    equity: float = 1.0
    benchmark_equity: float = 1.0
    daily_returns: Deque[float] = field(default_factory=lambda: deque(maxlen=60))
    daily_alphas: Deque[float] = field(default_factory=lambda: deque(maxlen=60))
    in_market_flags: Deque[int] = field(default_factory=lambda: deque(maxlen=30))
    peak_equity: float = 1.0
    max_drawdown: float = 0.0
    regime_calls: Deque[_RegimeCall] = field(default_factory=lambda: deque(maxlen=20))
    regime_accuracy: float = 0.5
    position_count: int = 0

    # ------------------------------------------------------------------
    def mark_to_market(
        self,
        *,
        trade_date: date,
        price_history: Mapping[str, List[DailyBar]],
        current_index: int,
        benchmark_history: Optional[List[DailyBar]] = None,
        benchmark_daily_return: float = 0.0,
    ) -> None:
        """把当前持仓从上次更新日逐日滚到今天，同步记录 alpha。"""
        if self.last_update is None or self.last_index is None:
            self.last_update = trade_date
            self.last_index = current_index
            return
        if current_index <= self.last_index:
            self.last_update = trade_date
            self.last_index = current_index
            return

        for index in range(self.last_index + 1, current_index + 1):
            portfolio_return = 0.0
            for symbol, weight in self.weights.items():
                bars = price_history.get(symbol)
                if bars:
                    portfolio_return += weight * _daily_return(bars, index)
            benchmark_return = (
                _daily_return(benchmark_history, index)
                if benchmark_history is not None
                else (benchmark_daily_return if index == current_index else 0.0)
            )
            self.equity *= (1.0 + portfolio_return)
            self.benchmark_equity *= (1.0 + benchmark_return)
            self.daily_returns.append(portfolio_return)
            self.daily_alphas.append(portfolio_return - benchmark_return)
            self.in_market_flags.append(1 if self.weights else 0)

            if self.equity > self.peak_equity:
                self.peak_equity = self.equity
            if self.peak_equity > 0:
                drawdown = (self.peak_equity - self.equity) / self.peak_equity
                if drawdown > self.max_drawdown:
                    self.max_drawdown = drawdown
        self.last_update = trade_date
        self.last_index = current_index

    # ------------------------------------------------------------------
    def apply_plan(
        self,
        *,
        plan: PlanDecision,
        benchmark_close: float,
    ) -> None:
        new_weights: Dict[str, float] = {}
        for dual in plan.per_symbol:
            if dual.final_stance in {"exit", "watch", "pass", "cover"}:
                continue
            if dual.target_weight == 0:
                continue
            new_weights[dual.symbol] = round(dual.target_weight, 4)
        gross = sum(abs(weight) for weight in new_weights.values())
        if gross > 1.0:
            new_weights = {k: round(v / gross, 4) for k, v in new_weights.items()}
            gross = sum(abs(weight) for weight in new_weights.values())
        self.weights = new_weights
        self.cash_weight = max(0.0, 1.0 - gross)
        self.position_count = len(new_weights)
        self.regime_calls.append(
            _RegimeCall(
                trade_date=plan.trade_date,
                regime_label=plan.regime_label,
                benchmark_close=benchmark_close,
            )
        )

    # ------------------------------------------------------------------
    def update_regime_accuracy(self, *, benchmark_close: float) -> None:
        """基于历史 regime_call + 今日基准收盘回溯命中率。"""
        if not self.regime_calls:
            return
        hits = 0
        total = 0
        for call in list(self.regime_calls)[:-3] if len(self.regime_calls) > 3 else []:
            if call.benchmark_close <= 0:
                continue
            move = (benchmark_close - call.benchmark_close) / call.benchmark_close
            total += 1
            if call.regime_label == "risk_on" and move >= 0.01:
                hits += 1
            elif call.regime_label == "defensive" and move <= -0.01:
                hits += 1
            elif call.regime_label == "selective" and -0.01 < move < 0.02:
                hits += 1
        if total > 0:
            self.regime_accuracy = round(hits / total, 3)

    # ------------------------------------------------------------------
    def snapshot(self) -> VirtualPortfolioSnapshot:
        returns = list(self.daily_returns)
        alphas = list(self.daily_alphas)
        in_market_ratio = (
            round(sum(self.in_market_flags) / len(self.in_market_flags), 3)
            if self.in_market_flags else 0.0
        )
        return VirtualPortfolioSnapshot(
            equity=round(self.equity, 4),
            total_return=round(self.equity - 1.0, 4),
            return_7d=round(_window_return(returns, 7), 4),
            return_30d=round(_window_return(returns, 30), 4),
            sharpe_7d=round(_sharpe(returns[-7:]), 3) if len(returns) >= 3 else 0.0,
            max_drawdown=round(self.max_drawdown, 4),
            alpha_total=round(self.equity - self.benchmark_equity, 4),
            alpha_7d=round(_window_sum(alphas, 7), 4),
            alpha_30d=round(_window_sum(alphas, 30), 4),
            in_market_ratio=in_market_ratio,
            regime_accuracy=self.regime_accuracy,
            position_count=self.position_count,
            updated_at=self.last_update,
        )


# ======================================================================
def _daily_return(history: Optional[List[DailyBar]], index: int) -> float:
    if history is None or index <= 0 or index >= len(history):
        return 0.0
    prev_close = history[index - 1].close
    curr_close = history[index].close
    if prev_close <= 0 or curr_close <= 0:
        return 0.0
    return curr_close / prev_close - 1


def _window_return(returns: List[float], window: int) -> float:
    if not returns:
        return 0.0
    window_returns = returns[-window:]
    product = 1.0
    for r in window_returns:
        product *= (1.0 + r)
    return product - 1.0


def _window_sum(values: List[float], window: int) -> float:
    if not values:
        return 0.0
    return sum(values[-window:])


def _sharpe(returns: List[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mu = mean(returns)
    sigma = pstdev(returns)
    if sigma <= 1e-6:
        return 0.0
    return mu / sigma * math.sqrt(252)
