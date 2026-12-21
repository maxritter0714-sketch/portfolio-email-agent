import pytest

import market
import metrics


@pytest.fixture(autouse=True)
def empty_price_caches():
    """Every test starts without prices cached by an earlier test."""
    market.clear_price_caches()


@pytest.fixture(autouse=True)
def no_ecb_requests(monkeypatch):
    """Tests never reach the ECB: the risk-free rate falls back unless a test supplies one."""
    monkeypatch.delenv("RISK_FREE_RATE", raising=False)
    monkeypatch.setattr(metrics, "fetch_ecb_deposit_rates", lambda start: None)
