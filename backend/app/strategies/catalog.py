from __future__ import annotations

from typing import List

from ..schemas import StrategyDefinition, StrategyId


def strategy_definitions() -> List[StrategyDefinition]:
    return [
        StrategyDefinition(
            strategy_id=StrategyId.BUY_AND_HOLD,
            name="买入并持有",
            description="从首个可交易日开始，持有样本池中首只满足条件的股票，作为最基础的对照策略。",
            parameter_schema={},
        ),
        StrategyDefinition(
            strategy_id=StrategyId.DUAL_MA,
            name="双均线",
            description="当 short MA 持续高于 long MA 时买入，按强度排序后等权持有靠前标的。",
            parameter_schema={
                "short_window": {"type": "integer", "default": 10, "min": 3, "max": 30},
                "long_window": {"type": "integer", "default": 30, "min": 10, "max": 90},
            },
        ),
        StrategyDefinition(
            strategy_id=StrategyId.RELATIVE_MOMENTUM,
            name="相对动量",
            description="每次调仓时选取最近一段时间表现最强的股票，并按等权方式持有。",
            parameter_schema={
                "lookback": {"type": "integer", "default": 20, "min": 5, "max": 60},
            },
        ),
        StrategyDefinition(
            strategy_id=StrategyId.TREND_LEADER,
            name="趋势强度",
            description="结合 lookback 动量和均线开口强度，优先持有趋势更明确的股票。",
            parameter_schema={
                "lookback": {"type": "integer", "default": 30, "min": 10, "max": 90},
                "short_window": {"type": "integer", "default": 8, "min": 3, "max": 20},
                "long_window": {"type": "integer", "default": 25, "min": 10, "max": 80},
            },
        ),
        StrategyDefinition(
            strategy_id=StrategyId.MULTI_FACTOR,
            name="多因子排序",
            description="在股票池内综合动量、趋势、低波、成交额、估值、规模、质量、成长和现金流，对候选股票进行加权排序。",
            parameter_schema={
                "lookback": {"type": "integer", "default": 20, "min": 10, "max": 90},
                "short_window": {"type": "integer", "default": 10, "min": 3, "max": 30},
                "long_window": {"type": "integer", "default": 30, "min": 10, "max": 90},
                "vol_lookback": {"type": "integer", "default": 20, "min": 10, "max": 60},
                "momentum_weight": {"type": "float", "default": 0.35, "min": 0, "max": 1},
                "trend_weight": {"type": "float", "default": 0.3, "min": 0, "max": 1},
                "low_vol_weight": {"type": "float", "default": 0.2, "min": 0, "max": 1},
                "turnover_weight": {"type": "float", "default": 0.15, "min": 0, "max": 1},
                "value_weight": {"type": "float", "default": 0.1, "min": 0, "max": 1},
                "size_weight": {"type": "float", "default": 0.05, "min": 0, "max": 1},
                "quality_weight": {"type": "float", "default": 0.15, "min": 0, "max": 1},
                "growth_weight": {"type": "float", "default": 0.1, "min": 0, "max": 1},
                "cashflow_weight": {"type": "float", "default": 0.05, "min": 0, "max": 1},
            },
        ),
        StrategyDefinition(
            strategy_id=StrategyId.US_SINGLE_AGENT_V2,
            name="美股单Agent·V2（Observe/Retrieve/Plan/Act/Reflect）",
            description=(
                "重构版单 agent：每日结构化观察+三层记忆检索驱动规划，对称生成 bull/bear 论据后输出"
                " DualThesis；交易意图与持仓守护完全受规划中的 invalidation 约束，回测结束后按 thesis 做事后反思。"
            ),
            parameter_schema={
                "lookback": {"type": "integer", "default": 20, "min": 10, "max": 90},
                "leadership_weight": {"type": "float", "default": 0.24, "min": 0, "max": 1},
                "quality_weight": {"type": "float", "default": 0.22, "min": 0, "max": 1},
                "growth_weight": {"type": "float", "default": 0.18, "min": 0, "max": 1},
                "cashflow_weight": {"type": "float", "default": 0.12, "min": 0, "max": 1},
                "stability_weight": {"type": "float", "default": 0.12, "min": 0, "max": 1},
                "liquidity_weight": {"type": "float", "default": 0.08, "min": 0, "max": 1},
                "valuation_weight": {"type": "float", "default": 0.04, "min": 0, "max": 1},
            },
        ),
        StrategyDefinition(
            strategy_id=StrategyId.US_MULTI_AGENT,
            name="美股多Agent·Meta-Arbitrage（Momentum/Catalyst/Regime + Top）",
            description=(
                "三位异质 bottom agent（动量 / 事件 / 宏观）独立给出 DualThesis 与虚拟组合业绩，"
                "Top Agent 以 Meta-Arbitrage CoT 在可信度评估→共识分析→头寸定量三步中选择相信谁、下多重，"
                "隐性竞争机制（track record 动态路由）自然地把资金分给最近行情里做得对的 agent。"
            ),
            parameter_schema={
                "lookback": {"type": "integer", "default": 20, "min": 10, "max": 90},
                "leadership_weight": {"type": "float", "default": 0.24, "min": 0, "max": 1},
                "quality_weight": {"type": "float", "default": 0.22, "min": 0, "max": 1},
                "growth_weight": {"type": "float", "default": 0.18, "min": 0, "max": 1},
                "cashflow_weight": {"type": "float", "default": 0.12, "min": 0, "max": 1},
                "stability_weight": {"type": "float", "default": 0.12, "min": 0, "max": 1},
                "liquidity_weight": {"type": "float", "default": 0.08, "min": 0, "max": 1},
                "valuation_weight": {"type": "float", "default": 0.04, "min": 0, "max": 1},
            },
        ),
        StrategyDefinition(
            strategy_id=StrategyId.US_SINGLE_AGENT,
            name="美股单Agent裁决",
            description=(
                "面向日频美股回测的单Agent策略：先在高流动性候选池内筛出质量、成长、领导力和催化准备度较强的标的，"
                "再由单Agent完成两阶段 underwriting 与组合裁决。"
            ),
            parameter_schema={
                "lookback": {"type": "integer", "default": 20, "min": 10, "max": 90},
                "leadership_weight": {"type": "float", "default": 0.24, "min": 0, "max": 1},
                "quality_weight": {"type": "float", "default": 0.22, "min": 0, "max": 1},
                "growth_weight": {"type": "float", "default": 0.18, "min": 0, "max": 1},
                "cashflow_weight": {"type": "float", "default": 0.12, "min": 0, "max": 1},
                "stability_weight": {"type": "float", "default": 0.12, "min": 0, "max": 1},
                "liquidity_weight": {"type": "float", "default": 0.08, "min": 0, "max": 1},
                "valuation_weight": {"type": "float", "default": 0.04, "min": 0, "max": 1},
            },
        ),
    ]
