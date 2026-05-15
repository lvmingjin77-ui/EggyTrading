from __future__ import annotations

from datetime import date

from fastapi import APIRouter, HTTPException

from ..schemas import (
    BacktestRequest,
    DataImportRequest,
    DeepResearchInsightRequest,
    DeepResearchInsightResponse,
    ExperimentCompareRequest,
    ExperimentCompareResponse,
    MarketId,
    StrategyId,
)
from ..services.factory import ServiceContainer
from ..strategies.catalog import strategy_definitions


US_STRATEGY_IDS = {
    StrategyId.US_SINGLE_AGENT,
    StrategyId.US_SINGLE_AGENT_V2,
    StrategyId.US_MULTI_AGENT,
}


def _us_strategy_definitions():
    return [item for item in strategy_definitions() if item.strategy_id in US_STRATEGY_IDS]


def build_router(container: ServiceContainer) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @router.get("/llm/health")
    def llm_health():
        return container.decision_agent_service.llm_client.connectivity_check()

    @router.get("/strategies")
    def strategies():
        return strategy_definitions()

    @router.get("/datasets")
    def datasets():
        return container.market_data_repository.list_datasets(MarketId.A_SHARE.value)

    @router.get("/datasets/{dataset_id}")
    def dataset_detail(dataset_id: str):
        detail = container.market_data_repository.get_dataset_detail(dataset_id)
        if detail is None or detail.summary.market_id != MarketId.A_SHARE:
            raise HTTPException(status_code=404, detail=f"未找到数据集：{dataset_id}")
        return detail

    def _import_a_share_dataset(request: DataImportRequest):
        try:
            return container.import_service.import_from_tushare(
                request.model_copy(update={"market_id": MarketId.A_SHARE})
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"A股数据导入失败：{str(exc)}") from exc

    @router.post("/data/import")
    def import_a_share_dataset(request: DataImportRequest):
        return _import_a_share_dataset(request)

    @router.post("/data/import/tushare")
    def import_tushare(request: DataImportRequest):
        return _import_a_share_dataset(request)

    @router.post("/backtests/run")
    def run_backtest(request: BacktestRequest):
        try:
            return container.backtest_service.run(request.model_copy(update={"market_id": MarketId.A_SHARE}))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/experiments")
    def experiments(limit: int = 20):
        return container.experiment_repository.list_experiments(limit=limit, market_id=MarketId.A_SHARE.value)

    @router.get("/experiments/{experiment_id}")
    def experiment_detail(experiment_id: str):
        detail = container.experiment_repository.get_experiment(experiment_id)
        if detail is None or detail.summary.market_id != MarketId.A_SHARE:
            raise HTTPException(status_code=404, detail=f"未找到实验：{experiment_id}")
        return detail

    @router.post("/experiments/compare")
    def compare_experiments(request: ExperimentCompareRequest):
        details = container.experiment_repository.get_experiments(request.experiment_ids)
        details = [item for item in details if item.summary.market_id == MarketId.A_SHARE]
        if len(details) < 2:
            raise HTTPException(status_code=400, detail="至少需要两个有效实验才能对比。")
        agent_insight = container.research_agent_service.compare_experiments(details)
        return ExperimentCompareResponse(experiments=details, agent_insight=agent_insight)

    @router.post("/research/deep-insight", response_model=DeepResearchInsightResponse)
    def deep_research_insight(body: DeepResearchInsightRequest):
        if not container.decision_agent_service.llm_client.enabled:
            raise HTTPException(status_code=503, detail="未配置 LLM 凭据，无法生成深度解读。")
        try:
            return container.research_agent_service.deep_insight_with_llm(
                llm_client=container.decision_agent_service.llm_client,
                payload=body,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/us/strategies")
    def us_strategies():
        return _us_strategy_definitions()

    @router.get("/us/llm/health")
    def us_llm_health():
        return container.us_decision_agent_service.llm_client.connectivity_check()

    @router.get("/us/workbench/bootstrap")
    def us_workbench_bootstrap(limit: int = 20):
        return {
            "datasets": container.market_data_repository.list_datasets(MarketId.US_STOCK.value),
            "strategies": _us_strategy_definitions(),
            "experiments": container.experiment_repository.list_experiments(
                limit=limit,
                market_id=MarketId.US_STOCK.value,
            ),
            "llm_health": container.us_decision_agent_service.llm_client.connectivity_check(),
        }

    @router.get("/us/data-sources/health")
    def us_data_sources_health():
        return {
            "finnhub": container.finnhub_provider.connectivity_check(),
            "eodhd": container.eodhd_provider.connectivity_check(),
            "sec_api_io": container.sec_api_provider.connectivity_check(),
            "fred": container.fred_provider.connectivity_check(),
            "sector_etf": container.yfinance_provider.connectivity_check(),
        }

    @router.get("/us/data-sources/earnings-calendar")
    def us_earnings_calendar(symbol: str, date_from: date, date_to: date):
        try:
            return container.finnhub_provider.fetch_earnings_calendar(
                symbol=symbol,
                date_from=date_from,
                date_to=date_to,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/us/data-sources/analyst-revisions")
    def us_analyst_revisions(symbol: str):
        try:
            return container.eodhd_provider.fetch_analyst_revisions(symbol)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/us/data-sources/shares-float")
    def us_shares_float(symbol: str):
        try:
            return container.sec_api_provider.fetch_historical_shares_float(symbol)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/us/data-sources/macro-regime")
    def us_macro_regime(
        date_from: date,
        date_to: date,
        series: str = "VIXCLS,DGS2,DGS10,T10Y2Y,FEDFUNDS",
    ):
        try:
            return container.fred_provider.fetch_macro_regime(
                series_ids=series.split(","),
                date_from=date_from,
                date_to=date_to,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/us/data-sources/sector-strength")
    def us_sector_strength(
        date_from: date,
        date_to: date,
        benchmark: str = "SPY",
        symbols: str = "XLK,XLF,XLE,XLV,XLY,XLP,XLI,XLB,XLU,XLRE,XLC",
    ):
        try:
            return container.yfinance_provider.fetch_sector_relative_strength(
                benchmark_symbol=benchmark,
                sector_symbols=symbols.split(","),
                start_date=date_from,
                end_date=date_to,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/us/datasets")
    def us_datasets():
        return container.market_data_repository.list_datasets(MarketId.US_STOCK.value)

    @router.get("/us/datasets/{dataset_id}")
    def us_dataset_detail(dataset_id: str):
        detail = container.market_data_repository.get_dataset_detail(dataset_id)
        if detail is None or detail.summary.market_id != MarketId.US_STOCK:
            raise HTTPException(status_code=404, detail=f"未找到美股数据集：{dataset_id}")
        return detail

    @router.post("/us/data/import/yfinance")
    def import_yfinance(request: DataImportRequest):
        try:
            return container.import_service.import_from_yfinance(
                request.model_copy(update={"market_id": MarketId.US_STOCK})
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"yfinance 数据导入失败：{str(exc)}") from exc

    @router.post("/us/data/import/fmp")
    def import_fmp(request: DataImportRequest):
        try:
            return container.import_service.import_from_fmp(
                request.model_copy(update={"market_id": MarketId.US_STOCK})
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"FMP 数据导入失败：{str(exc)}") from exc

    @router.post("/us/data/import/alpaca")
    def import_alpaca(request: DataImportRequest):
        try:
            return container.import_service.import_from_alpaca(
                request.model_copy(update={"market_id": MarketId.US_STOCK})
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Alpaca 数据导入失败：{str(exc)}") from exc

    @router.post("/us/data/import/local-cache")
    def import_local_research_cache(request: DataImportRequest):
        try:
            return container.import_service.import_from_local_research_cache(
                request.model_copy(
                    update={
                        "market_id": MarketId.US_STOCK,
                        "benchmark_symbol": request.benchmark_symbol if request.benchmark_symbol != "000300.SH" else "SPY",
                    }
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"本地研究缓存导入失败：{str(exc)}") from exc

    @router.post("/us/backtests/run")
    def run_us_backtest(request: BacktestRequest):
        try:
            normalized = request.model_copy(update={"market_id": MarketId.US_STOCK})
            if normalized.strategy_id == StrategyId.US_MULTI_AGENT:
                return container.us_multi_agent_backtest_service.run(normalized)
            if normalized.strategy_id == StrategyId.US_SINGLE_AGENT_V2:
                return container.us_backtest_service_v2.run(normalized)
            return container.us_backtest_service.run(normalized)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/us/experiments")
    def us_experiments(limit: int = 20):
        return container.experiment_repository.list_experiments(limit=limit, market_id=MarketId.US_STOCK.value)

    @router.get("/us/experiments/{experiment_id}")
    def us_experiment_detail(experiment_id: str):
        detail = container.experiment_repository.get_experiment(experiment_id)
        if detail is None or detail.summary.market_id != MarketId.US_STOCK:
            raise HTTPException(status_code=404, detail=f"未找到美股实验：{experiment_id}")
        return detail

    @router.post("/us/experiments/compare")
    def compare_us_experiments(request: ExperimentCompareRequest):
        details = container.experiment_repository.get_experiments(request.experiment_ids)
        details = [item for item in details if item.summary.market_id == MarketId.US_STOCK]
        if len(details) < 2:
            raise HTTPException(status_code=400, detail="至少需要两个有效美股实验才能对比。")
        agent_insight = container.research_agent_service.compare_experiments(details)
        return ExperimentCompareResponse(experiments=details, agent_insight=agent_insight)

    return router
