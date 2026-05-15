from __future__ import annotations

import sys
import types
from dataclasses import replace

import pandas as pd

from app.providers.tushare_provider import TushareProvider


class FakeProClient:
    def __init__(self, *, optional_fail: bool = False):
        self._DataApi__token = None
        self._DataApi__http_url = None
        self.optional_fail = optional_fail

    def stock_basic(self, **kwargs):
        return pd.DataFrame(
            [
                {
                    "ts_code": "000001.SZ",
                    "name": "平安银行",
                    "industry": "银行",
                    "list_date": "19910403",
                    "delist_date": None,
                    "market": "主板",
                    "list_status": "L",
                }
            ]
        )

    def daily(self, **kwargs):
        return pd.DataFrame(
            [
                {"trade_date": "20240103", "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "vol": 12.0, "amount": 1.2},
                {"trade_date": "20240102", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "vol": 10.0, "amount": 1.01},
            ]
        )

    def daily_basic(self, **kwargs):
        return pd.DataFrame(
            [{"trade_date": "20240102", "turnover_rate": 1.2, "pe_ttm": 8.1, "pb": 0.9, "total_mv": 100000.0, "circ_mv": 80000.0}]
        )

    def adj_factor(self, **kwargs):
        return pd.DataFrame([{"trade_date": "20240102", "adj_factor": 1.01}])

    def stk_limit(self, **kwargs):
        return pd.DataFrame(
            [
                {"trade_date": "20240103", "up_limit": 11.2, "down_limit": 9.2},
                {"trade_date": "20240102", "up_limit": 11.1, "down_limit": 9.1},
            ]
        )

    def namechange(self, **kwargs):
        return pd.DataFrame(
            [
                {"name": "*ST平安银", "start_date": "20240103", "end_date": "20240110", "ann_date": "20240103", "change_reason": "风险警示"}
            ]
        )

    def fina_indicator(self, **kwargs):
        if self.optional_fail:
            raise RuntimeError("optional failure")
        return pd.DataFrame(
            [{"ann_date": "20240102", "end_date": "20231231", "roe": 11.2, "roa": 0.9, "grossprofit_margin": 31.0, "netprofit_yoy": 5.5, "or_yoy": 6.5, "ocf_to_or": 12.0}]
        )

    def suspend_d(self, **kwargs):
        if self.optional_fail:
            raise RuntimeError("optional failure")
        return pd.DataFrame([{"suspend_date": "20240102", "resume_date": "20240103", "suspend_type": "临时停牌"}])

    def dividend(self, **kwargs):
        if self.optional_fail:
            raise RuntimeError("optional failure")
        return pd.DataFrame([{"ann_date": "20240102", "cash_div_tax": 1.0, "stk_div": 0.0}])

    def disclosure_date(self, **kwargs):
        if self.optional_fail:
            raise RuntimeError("optional failure")
        return pd.DataFrame([{"ann_date": "20240102", "end_date": "20231231", "pre_date": "20240315", "actual_date": "20240318"}])

    def forecast(self, **kwargs):
        if self.optional_fail:
            raise RuntimeError("optional failure")
        return pd.DataFrame([{"ann_date": "20240102", "end_date": "20231231", "type": "预增", "p_change_min": 10.0, "p_change_max": 20.0, "summary": "业绩预增"}])

    def express(self, **kwargs):
        if self.optional_fail:
            raise RuntimeError("optional failure")
        return pd.DataFrame([{"ann_date": "20240102", "end_date": "20231231", "revenue": 100.0, "n_income": 20.0, "diluted_eps": 1.2, "bps": 5.6, "perf_summary": "业绩快报"}])

    def trade_cal(self, **kwargs):
        return pd.DataFrame(
            [
                {"cal_date": "20240103", "is_open": "1", "pretrade_date": "20240102"},
                {"cal_date": "20240102", "is_open": "1", "pretrade_date": None},
            ]
        )

    def index_daily(self, **kwargs):
        return pd.DataFrame(
            [
                {"trade_date": "20240103", "open": 3405.0, "high": 3420.0, "low": 3400.0, "close": 3418.0, "vol": 11000.0, "amount": 3759.8},
                {"trade_date": "20240102", "open": 3400.0, "high": 3410.0, "low": 3390.0, "close": 3405.0, "vol": 10000.0, "amount": 3405.0},
            ]
        )


def install_fake_tushare(monkeypatch, pro_client):
    fake_module = types.SimpleNamespace(pro_api=lambda token: pro_client)
    monkeypatch.setitem(sys.modules, "tushare", fake_module)


def test_fetch_dataset_normalizes_single_symbol_frames(test_settings, import_request, monkeypatch):
    install_fake_tushare(monkeypatch, FakeProClient())
    provider = TushareProvider(test_settings)

    dataset = provider.fetch_dataset(import_request)

    assert dataset.market_id.value == "a_share"
    assert dataset.source_type == "tushare"
    assert dataset.instruments[0].symbol == "000001.SZ"
    assert [bar.trade_date.isoformat() for bar in dataset.daily_bars] == ["2024-01-02", "2024-01-03"]
    assert dataset.daily_bars[0].volume == 1000
    assert dataset.daily_bars[0].turnover == 1010.0
    assert dataset.daily_bars[0].adj_factor == 1.01
    assert dataset.daily_bars[1].adj_factor == 1.0
    assert dataset.daily_bars[0].is_suspended is True
    assert dataset.daily_bars[0].is_st is False
    assert dataset.daily_bars[1].is_st is True
    assert dataset.daily_bars[0].up_limit == 11.1
    assert dataset.daily_bars[0].down_limit == 9.1
    assert len(dataset.daily_basics) == 2
    assert dataset.daily_basics[1].pe_ttm == 0.0
    assert len(dataset.financial_indicators) == 1
    assert len(dataset.events) >= 4
    assert [bar.trade_date.isoformat() for bar in dataset.index_bars] == ["2024-01-02", "2024-01-03"]
    assert any("候选股票" in note for note in dataset.notes)


def test_fetch_dataset_keeps_price_import_when_optional_calls_fail(test_settings, import_request, monkeypatch):
    install_fake_tushare(monkeypatch, FakeProClient(optional_fail=True))
    provider = TushareProvider(test_settings)

    dataset = provider.fetch_dataset(import_request)

    assert len(dataset.daily_bars) == 2
    assert len(dataset.daily_basics) == 2
    assert dataset.daily_bars[0].up_limit == 11.1
    assert dataset.financial_indicators == []
    assert dataset.events == []
    assert any("未返回财务指标" in note for note in dataset.notes)
    assert any("未获得结构化事件" in note for note in dataset.notes)
