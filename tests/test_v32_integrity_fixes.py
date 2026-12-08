import asyncio
import time

from backend.binance_client import BinanceFuturesClient
from backend.online_learner import OnlineTradingModelLearner
from backend.signal_predictor import MarketSignalPredictor


class _DummyRadar:
    market_state = {}


def test_v32_circuit_breaker_and_spot_1000_prefix():
    client = BinanceFuturesClient()
    client._rate_limit_until = time.time() + 120.0
    assert client.is_weight_high() is True

    # _resolve_spot_symbol maps 1000PEPEUSDT -> PEPEUSDT when PEPEUSDT is in Spot exchangeInfo
    client._spot_symbols = {"BTCUSDT", "PEPEUSDT", "SHIBUSDT", "1000SATSUSDT"}
    client._spot_symbols_ts = time.time()
    assert asyncio.run(client._resolve_spot_symbol("1000PEPEUSDT")) == "PEPEUSDT"
    assert asyncio.run(client._resolve_spot_symbol("1000SATSUSDT")) == "1000SATSUSDT"
    assert asyncio.run(client._resolve_spot_symbol("NOTONSPOTUSDT")) is None


def test_v32_honest_e1_partial_fill_mark_sl_and_restart_hygiene():
    client = BinanceFuturesClient()
    pred = MarketSignalPredictor(client, _DummyRadar(), persist=False)
    now_ms = int(time.time() * 1000)

    sig = {
        "id": "BTCUSDT_15m_LONG_1",
        "symbol": "BTCUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 100.0,
        "entry_ladder": {"e1_price": 100.4, "e2_price": 100.0},
        "stop_loss": 98.0,
        "active_stop_loss": 98.0,
        "tp1": 103.0,
        "tp2": 105.0,
        "lifecycle": "ARMED",
        "price_precision": 2,
        "expires_ms": now_ms + 3_600_000,
    }

    # 1) Touching E1 (100.4) immediately enters IN_TRADE with 0.40 weight
    pred._step_single_signal(sig, live_px=100.4, now_ms=now_ms, mark_px=100.4)
    assert sig["lifecycle"] == "IN_TRADE"
    assert sig["filled_weight"] == 0.40
    assert sig["tranche_mode"] == "E1_40PCT"

    # 2) Restart persistence hygiene must NOT drop valid E1 fill
    assert pred._is_adverse_chased_fill(sig) is False

    # 3) Last-price wick below SL (97.5) while mark_px stays safe (98.5) upgrades E2 (1.0 weight) but does NOT stop out!
    pred._step_single_signal(sig, live_px=97.5, now_ms=now_ms + 5_000, mark_px=98.5)
    assert sig["lifecycle"] == "IN_TRADE"
    assert sig["filled_weight"] == 1.0

    # 4) Mark price crossing SL stops out honestly at -1.0R
    pred._step_single_signal(sig, live_px=97.8, now_ms=now_ms + 10_000, mark_px=97.9)
    assert sig["lifecycle"] == "STOPPED"
    assert sig["realized_r"] == -1.0

    # 5) E1-only (40%) run straight to TP2 without touching E2 books 0.40x weighted R (not 100% inflated!)
    sig2 = {**sig, "id": "BTCUSDT_15m_LONG_2", "lifecycle": "ARMED", "fill_price": None, "filled_ms": None, "resolved_ms": None, "realized_r": None}
    sig2.pop("filled_weight", None)
    pred._step_single_signal(sig2, live_px=100.4, now_ms=now_ms, mark_px=100.4)
    assert sig2["lifecycle"] == "IN_TRADE" and sig2["filled_weight"] == 0.40
    pred._step_single_signal(sig2, live_px=105.5, now_ms=now_ms + 5_000, mark_px=105.5)
    assert sig2["lifecycle"] == "TP2_WON"
    assert 0.50 <= sig2["realized_r"] <= 0.85


def test_v32_fee_and_e1_aware_ticket_sizing():
    client = BinanceFuturesClient()
    client.symbols_meta["ETHUSDT"] = {"stepSize": 0.001, "quantityPrecision": 3}
    pred = MarketSignalPredictor(client, _DummyRadar(), persist=False)
    pred.manual_state["equity_usd"] = 1000.0
    pred.manual_state["risk_pct"] = 1.0  # $10 risk budget

    sig = {
        "symbol": "ETHUSDT",
        "grade": "A",
        "win_prob_pct": 67.5,
        "entry_price": 100.0,
        "entry_ladder": {"e1_price": 100.5, "e2_price": 100.0},
        "stop_loss": 99.0,
        "max_leverage": 5,
    }
    sz = pred._compute_ticket_sizing(sig)
    # Weighted stop = 0.4*1.5 + 0.6*1.0 = 1.20 + 0.075 fee = 1.275 -> qty <= 10 / 1.275 = 7.843
    assert sz["total_qty"] <= 7.843
    assert sz["total_qty"] > 7.5


def test_v32_live_quarantine_wall_clock_expiry(tmp_path):
    learner = OnlineTradingModelLearner(
        model_path=tmp_path / "ml_state.json",
        ledger_path=tmp_path / "ml_ledger.jsonl",
    )
    learner.quarantined_symbols = {"FOOUSDT": "0W-4L (-4.00R)"}
    # Set expiry 10 seconds in the past
    learner._sym_quarantine_until_ms = {"FOOUSDT": int(time.time() * 1000) - 10_000}

    res = learner.score_setup(
        symbol="FOOUSDT",
        side="LONG",
        timeframe="15m",
        heuristic_prob=0.68,
        heuristic_expected_r=0.80,
    )
    assert res["quarantined"] is False
