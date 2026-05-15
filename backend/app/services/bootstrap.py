from __future__ import annotations

from ..providers.sample_provider import SampleProvider
from ..providers.us_sample_provider import USSampleProvider
from ..repositories.market_data import MarketDataRepository


class BootstrapService:
    def __init__(self, market_data_repository: MarketDataRepository) -> None:
        self.market_data_repository = market_data_repository
        self.sample_provider = SampleProvider()
        self.us_sample_provider = USSampleProvider()

    def ensure_sample_dataset(self) -> None:
        self.market_data_repository.save_imported_dataset(self.sample_provider.build_dataset())
        self.market_data_repository.save_imported_dataset(self.us_sample_provider.build_dataset())
