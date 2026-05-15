from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..schemas import DailyBar, InstrumentRecord


@dataclass
class PoolFilterStats:
    symbol_filtered: int = 0
    market_filtered: int = 0
    industry_whitelist_filtered: int = 0
    industry_blacklist_filtered: int = 0
    invalid_bar_filtered: int = 0


def filter_stock_pool(
    symbols: List[str],
    history: Dict[str, List[DailyBar]],
    instruments: Dict[str, InstrumentRecord],
    current_index: int,
    symbol_whitelist: List[str],
    market_whitelist: List[str],
    industry_whitelist: List[str],
    industry_blacklist: List[str],
) -> Tuple[List[str], PoolFilterStats]:
    stats = PoolFilterStats()
    results: List[str] = []
    normalized_symbols = {item.strip() for item in symbol_whitelist if item.strip()}
    normalized_markets = {item.strip() for item in market_whitelist if item.strip()}
    normalized_whitelist = {item.strip() for item in industry_whitelist if item.strip()}
    normalized_blacklist = {item.strip() for item in industry_blacklist if item.strip()}

    for symbol in symbols:
        instrument = instruments[symbol]
        bar = history[symbol][current_index]
        if bar.is_suspended or bar.is_st or bar.close <= 0:
            stats.invalid_bar_filtered += 1
            continue
        if normalized_symbols and symbol not in normalized_symbols:
            stats.symbol_filtered += 1
            continue
        if normalized_markets and instrument.market not in normalized_markets:
            stats.market_filtered += 1
            continue
        if normalized_whitelist and instrument.industry not in normalized_whitelist:
            stats.industry_whitelist_filtered += 1
            continue
        if normalized_blacklist and instrument.industry in normalized_blacklist:
            stats.industry_blacklist_filtered += 1
            continue
        results.append(symbol)
    return results, stats
