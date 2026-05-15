from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from ..database import Database
from ..providers.alpaca_provider import AlpacaProvider
from ..providers.eodhd_provider import EodhdProvider
from ..providers.finnhub_provider import FinnhubProvider
from ..providers.fmp_provider import FmpProvider
from ..providers.fred_provider import FredProvider
from ..providers.local_research_cache_provider import LocalResearchCacheProvider
from ..providers.sec_api_provider import SecApiProvider
from ..providers.tushare_provider import TushareProvider
from ..providers.yfinance_provider import YFinanceProvider
from ..repositories.beliefs import BeliefRepository
from ..repositories.experiments import ExperimentRepository
from ..repositories.market_data import MarketDataRepository
from .a_share_multi_agent_backtest_service import (
    AShareMultiAgentBacktestService,
    AShareMultiAgentDecisionService,
)
from .backtest_service import BacktestService
from .bootstrap import BootstrapService
from .decision_agent import DecisionAgentService
from .event_engine import EventEngine
from .import_service import ImportService
from .llm_client import LlmClient
from .market_context import MarketContextService
from .risk_engine import PortfolioRiskEngine
from .research_agent import ResearchAgentService
from .agent.a_share_persona import DEFAULT_A_SHARE_PERSONAS
from .agent.a_share_arbitration import apply_a_share_top_constraints
from .agent.a_share_prompts import build_a_share_system_prompt, build_a_share_user_prompt
from .agent.a_share_top_prompts import build_a_share_top_system_prompt, build_a_share_top_user_prompt
from .agent.brain import AgentBrainV2
from .agent.act import ActService
from .agent.memory import EpisodeRepository
from .agent.multi_brain import MultiAgentBrain
from .agent.plan import PlanService
from .sentiment_scorer import SentimentScorer
from .us_backtest_service import USBacktestService
from .us_backtest_service_v2 import USBacktestServiceV2
from .us_bear_advocate import USBearAdvocateService
from .us_decision_agent import USDecisionAgentService
from .us_portfolio_constructor import USDeterministicPortfolioConstructor
from .us_reflection_agent import USReflectionAgent
from .us_research_context import USResearchContextBuilder


@dataclass
class ServiceContainer:
    settings: Settings
    database: Database
    market_data_repository: MarketDataRepository
    experiment_repository: ExperimentRepository
    belief_repository: BeliefRepository
    bootstrap_service: BootstrapService
    import_service: ImportService
    backtest_service: BacktestService
    us_backtest_service: USBacktestService
    us_backtest_service_v2: USBacktestServiceV2
    us_multi_agent_backtest_service: USBacktestServiceV2
    agent_brain_v2: AgentBrainV2
    multi_agent_brain: MultiAgentBrain
    episode_repository: EpisodeRepository
    research_agent_service: ResearchAgentService
    decision_agent_service: DecisionAgentService
    us_decision_agent_service: USDecisionAgentService
    us_bear_advocate_service: USBearAdvocateService
    us_reflection_agent: USReflectionAgent
    market_context_service: MarketContextService
    portfolio_risk_engine: PortfolioRiskEngine
    event_engine: EventEngine
    sentiment_scorer: SentimentScorer
    finnhub_provider: FinnhubProvider
    eodhd_provider: EodhdProvider
    sec_api_provider: SecApiProvider
    fred_provider: FredProvider
    yfinance_provider: YFinanceProvider
    local_research_cache_provider: LocalResearchCacheProvider


def build_services(settings: Settings) -> ServiceContainer:
    database = Database(settings.database_path)
    market_data_repository = MarketDataRepository(database)
    experiment_repository = ExperimentRepository(database)
    belief_repository = BeliefRepository(database)
    bootstrap_service = BootstrapService(market_data_repository)
    yfinance_provider = YFinanceProvider()
    finnhub_provider = FinnhubProvider(settings)
    eodhd_provider = EodhdProvider(settings)
    sec_api_provider = SecApiProvider(settings)
    fred_provider = FredProvider(settings)
    local_research_cache_provider = LocalResearchCacheProvider(settings)
    import_service = ImportService(
        market_data_repository,
        TushareProvider(settings),
        FmpProvider(settings),
        AlpacaProvider(settings),
        yfinance_provider,
        local_research_cache_provider,
    )
    llm_client = LlmClient(settings)
    episode_repository = EpisodeRepository(database)

    # A 股：默认使用多 Bottom + 1 Top 的多智能体决策链路
    a_share_plan_service = PlanService(
        llm_client,
        system_prompt_builder=build_a_share_system_prompt,
        user_prompt_builder=build_a_share_user_prompt,
        allow_short=False,
    )
    multi_agent_brain = MultiAgentBrain(
        llm_client=llm_client,
        belief_repository=belief_repository,
        episode_repository=episode_repository,
        personas=list(DEFAULT_A_SHARE_PERSONAS),
        plan_service=a_share_plan_service,
        act_service=ActService(allow_short=False, rebalance_threshold=0.02),
        top_system_prompt_builder=build_a_share_top_system_prompt,
        top_user_prompt_builder=build_a_share_top_user_prompt,
        top_plan_adjuster=apply_a_share_top_constraints,
        strict_llm_outputs=True,
    )
    decision_agent_service = AShareMultiAgentDecisionService(
        llm_client=llm_client,
        brain=multi_agent_brain,
    )
    us_portfolio_constructor = USDeterministicPortfolioConstructor()
    us_decision_agent_service = USDecisionAgentService(llm_client, portfolio_constructor=us_portfolio_constructor)
    us_bear_advocate_service = USBearAdvocateService(llm_client)
    us_reflection_agent = USReflectionAgent()
    market_context_service = MarketContextService(local_research_cache_provider)
    portfolio_risk_engine = PortfolioRiskEngine()
    sentiment_scorer = SentimentScorer()
    event_engine = EventEngine(sentiment_scorer=sentiment_scorer)
    research_agent_service = ResearchAgentService()
    us_research_context_builder = USResearchContextBuilder()
    backtest_service = AShareMultiAgentBacktestService(
        market_data_repository,
        experiment_repository,
        research_agent_service,
        decision_agent_service,
        market_context_service,
        portfolio_risk_engine,
        event_engine,
        local_research_cache_provider,
        agent_brain=multi_agent_brain,
    )
    us_backtest_service = USBacktestService(
        market_data_repository,
        experiment_repository,
        research_agent_service,
        us_decision_agent_service,
        market_context_service,
        portfolio_risk_engine,
        event_engine,
        local_research_cache_provider,
        research_context_builder=us_research_context_builder,
        bear_advocate_service=us_bear_advocate_service,
        reflection_agent=us_reflection_agent,
        belief_repository=belief_repository,
    )
    agent_brain_v2 = AgentBrainV2(
        llm_client=llm_client,
        belief_repository=belief_repository,
        episode_repository=episode_repository,
    )
    us_backtest_service_v2 = USBacktestServiceV2(
        market_data_repository,
        experiment_repository,
        research_agent_service,
        market_context_service=market_context_service,
        portfolio_risk_engine=portfolio_risk_engine,
        event_engine=event_engine,
        local_research_cache_provider=local_research_cache_provider,
        research_context_builder=us_research_context_builder,
        bear_advocate_service=None,
        reflection_agent=None,
        belief_repository=belief_repository,
        agent_brain=agent_brain_v2,
    )
    us_multi_agent_brain = MultiAgentBrain(
        llm_client=llm_client,
        belief_repository=belief_repository,
        episode_repository=episode_repository,
    )
    us_multi_agent_backtest_service = USBacktestServiceV2(
        market_data_repository,
        experiment_repository,
        research_agent_service,
        market_context_service=market_context_service,
        portfolio_risk_engine=portfolio_risk_engine,
        event_engine=event_engine,
        local_research_cache_provider=local_research_cache_provider,
        research_context_builder=us_research_context_builder,
        bear_advocate_service=None,
        reflection_agent=None,
        belief_repository=belief_repository,
        agent_brain=us_multi_agent_brain,
    )
    return ServiceContainer(
        settings=settings,
        database=database,
        market_data_repository=market_data_repository,
        experiment_repository=experiment_repository,
        belief_repository=belief_repository,
        bootstrap_service=bootstrap_service,
        import_service=import_service,
        backtest_service=backtest_service,
        us_backtest_service=us_backtest_service,
        us_backtest_service_v2=us_backtest_service_v2,
        us_multi_agent_backtest_service=us_multi_agent_backtest_service,
        agent_brain_v2=agent_brain_v2,
        multi_agent_brain=multi_agent_brain,
        episode_repository=episode_repository,
        research_agent_service=research_agent_service,
        decision_agent_service=decision_agent_service,
        us_decision_agent_service=us_decision_agent_service,
        us_bear_advocate_service=us_bear_advocate_service,
        us_reflection_agent=us_reflection_agent,
        market_context_service=market_context_service,
        portfolio_risk_engine=portfolio_risk_engine,
        event_engine=event_engine,
        sentiment_scorer=sentiment_scorer,
        finnhub_provider=finnhub_provider,
        eodhd_provider=eodhd_provider,
        sec_api_provider=sec_api_provider,
        fred_provider=fred_provider,
        yfinance_provider=yfinance_provider,
        local_research_cache_provider=local_research_cache_provider,
    )
