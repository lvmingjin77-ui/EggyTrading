"""美股量化 Agent 模块。

支持两种架构，由 USBacktestServiceV2 通过 brain 注入切换：
- 单 agent（`AgentBrainV2`）：Observe / Retrieve / Plan / Act / Reflect 五步
- 多 agent（`MultiAgentBrain`）：3 Bottom（Momentum / Catalyst / Regime）+ 1 Top（Meta-Arbitrage CoT）
"""

from .brain import AgentBrainV2
from .contracts import (
    BottomAgentSignal,
    CompressedMarketContext,
    DailyObservation,
    DualThesis,
    EpisodeMemory,
    GuardTrigger,
    HoldingObservation,
    OpportunityObservation,
    PlanDecision,
    RetrievedMemory,
    ThesisBranch,
    TopAgentDecisionTrace,
    VirtualPortfolioSnapshot,
)
from .multi_brain import MultiAgentBrain
from .persona import (
    CATALYST_PERSONA,
    DEFAULT_PERSONAS,
    MOMENTUM_PERSONA,
    REGIME_PERSONA,
    AgentPersona,
)
from .virtual_portfolio import VirtualPortfolio

__all__ = [
    "AgentBrainV2",
    "AgentPersona",
    "BottomAgentSignal",
    "CATALYST_PERSONA",
    "CompressedMarketContext",
    "DailyObservation",
    "DEFAULT_PERSONAS",
    "DualThesis",
    "EpisodeMemory",
    "GuardTrigger",
    "HoldingObservation",
    "MOMENTUM_PERSONA",
    "MultiAgentBrain",
    "OpportunityObservation",
    "PlanDecision",
    "REGIME_PERSONA",
    "RetrievedMemory",
    "ThesisBranch",
    "TopAgentDecisionTrace",
    "VirtualPortfolio",
    "VirtualPortfolioSnapshot",
]
