from __future__ import annotations

from ..providers.alpaca_provider import AlpacaProvider
from ..providers.base import ImportedDataset
from ..providers.fmp_provider import FmpProvider
from ..providers.local_research_cache_provider import LocalResearchCacheProvider
from ..providers.tushare_provider import TushareProvider
from ..providers.yfinance_provider import YFinanceProvider
from ..repositories.market_data import MarketDataRepository
from ..schemas import DataImportProfile, DataImportRequest, DataImportResponse


class ImportService:
    def __init__(
        self,
        market_data_repository: MarketDataRepository,
        tushare_provider: TushareProvider,
        fmp_provider: FmpProvider,
        alpaca_provider: AlpacaProvider,
        yfinance_provider: YFinanceProvider,
        local_research_cache_provider: LocalResearchCacheProvider,
    ) -> None:
        self.market_data_repository = market_data_repository
        self.tushare_provider = tushare_provider
        self.fmp_provider = fmp_provider
        self.alpaca_provider = alpaca_provider
        self.yfinance_provider = yfinance_provider
        self.local_research_cache_provider = local_research_cache_provider

    def import_from_tushare(self, request: DataImportRequest) -> DataImportResponse:
        return self._persist_import(self.tushare_provider.fetch_dataset(request))

    def import_from_yfinance(self, request: DataImportRequest) -> DataImportResponse:
        return self._persist_import(self.yfinance_provider.fetch_dataset(request))

    def import_from_fmp(self, request: DataImportRequest) -> DataImportResponse:
        return self._persist_import(self.fmp_provider.fetch_dataset(request))

    def import_from_alpaca(self, request: DataImportRequest) -> DataImportResponse:
        return self._persist_import(self.alpaca_provider.fetch_dataset(request))

    def import_from_local_research_cache(self, request: DataImportRequest) -> DataImportResponse:
        return self._persist_import(self.local_research_cache_provider.fetch_dataset(request))

    def _persist_import(self, dataset: ImportedDataset) -> DataImportResponse:
        self.market_data_repository.save_imported_dataset(dataset)
        summary = self.market_data_repository.get_dataset_summary(dataset.dataset_id)
        detail = self.market_data_repository.get_dataset_detail(dataset.dataset_id)
        assert summary is not None
        assert detail is not None
        return DataImportResponse(
            dataset_id=summary.dataset_id,
            market_id=summary.market_id,
            name=summary.name,
            source_type=summary.source_type,
            benchmark_symbol=summary.benchmark_symbol,
            imported_symbols=summary.symbol_count,
            start_date=summary.start_date,
            end_date=summary.end_date,
            notes=summary.notes,
            profile=DataImportProfile(
                symbol_count=summary.symbol_count,
                bar_count=detail.coverage.bar_count,
                daily_basic_count=detail.coverage.daily_basic_count,
                financial_count=detail.coverage.financial_count,
                event_count=detail.coverage.event_count,
                benchmark_bar_count=len(dataset.index_bars),
                st_bar_count=detail.coverage.st_bar_count,
                limit_bar_count=detail.coverage.limit_price_bar_count,
                delisted_symbol_count=detail.coverage.delisted_symbol_count,
            ),
        )
