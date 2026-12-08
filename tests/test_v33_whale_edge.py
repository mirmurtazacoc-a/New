import math
import time

from backend.binance_client import BinanceFuturesClient, compute_trapped_oi_and_washout
from backend.market_radar import MarketRadar
from backend.signal_predictor import MarketSignalPredictor


def test_v33_trapped_oi_and_washout_detector():
    # Surge of OI at $100.0 (1000 -> 1050 coins = +5% OI), then price drops to $98.8 (trapped longs underwater!)
    hist_longs_trapped = [
        {"sumOpenInterest": "1000", "sumOpenInterestValue": "100000"},
        {"sumOpenInterest": "1050", "sumOpenInterestValue": "105000"},  # +5% OI @ $100.0
        {"sumOpenInterest": "1045", "sumOpenInterestValue": "103246"},  # implied px = $98.80 (-1.2% underwater)
    ]
    res1 = compute_trapped_oi_and_washout(hist_longs_trapped, oi_delta_15m_pct=-1.4, oi_delta_1h_pct=-2.5)
    assert res1["trapped_oi_regime"] == "TRAPPED_LONGS_UNDERWATER"
    assert math.isclose(res1["trapped_oi_price"], 100.0, rel_tol=1e-3)
    assert res1["oi_washout_regime"] == "OI_FLUSH_WASHOUT"

    # Surge of OI at $50.0, then price rips to $51.0 (trapped shorts underwater!)
    hist_shorts_trapped = [
        {"sumOpenInterest": "2000", "sumOpenInterestValue": "100000"},
        {"sumOpenInterest": "2080", "sumOpenInterestValue": "104000"},  # +4% OI @ $50.0
        {"sumOpenInterest": "2090", "sumOpenInterestValue": "106590"},  # implied px = $51.0 (+2.0% above)
    ]
    res2 = compute_trapped_oi_and_washout(hist_shorts_trapped, oi_delta_15m_pct=0.6, oi_delta_1h_pct=2.4)
    assert res2["trapped_oi_regime"] == "TRAPPED_SHORTS_UNDERWATER"
    assert math.isclose(res2["trapped_oi_price"], 50.0, rel_tol=1e-3)
    assert res2["oi_washout_regime"] == "OI_STILL_INFLATING"


def test_v33_alt_cluster_15m_throttle():
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)
    now_ms = int(time.time() * 1000)

    # 2 altcoins already filled on 5m SHORT within last 5 minutes
    for i, sym in enumerate(("INJUSDT", "AAVEUSDT")):
        pred.signals[f"{sym}_5m_SHORT"] = {
            "id": f"{sym}_5m_SHORT",
            "symbol": sym,
            "timeframe": "5m",
            "side": "SHORT",
            "lifecycle": "IN_TRADE",
            "created_ms": now_ms - 180_000,
            "filled_ms": now_ms - 120_000,
        }

    # 3rd correlated Grade A altcoin short in the same 15m burst is throttled!
    assert pred._is_cluster_or_chop_throttled(
        "DOTUSDT", "5m", "SHORT", "A", 65.0, "4H/1D ZONE LIQ SWEEP", "NONE", now_ms
    ) is True

    # Elite Grade A+ setup is still permitted through the throttle
    assert pred._is_cluster_or_chop_throttled(
        "DOTUSDT", "5m", "SHORT", "A+", 73.0, "🩸 LONG FLUSH SQUEEZE", "TRAPPED_LONGS_UNDERWATER", now_ms
    ) is False


def test_v33_conviction_sizing_liq_guard_and_tp3_squeeze_runner():
    client = BinanceFuturesClient()
    client.symbols_meta["SOLUSDT"] = {"stepSize": 0.01, "quantityPrecision": 2, "pricePrecision": 2}
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.update_manual_settings({"equity_usd": 1000.0, "risk_pct": 1.0})
    now_ms = int(time.time() * 1000)

    # 1) Marginal Grade A (63.5% WP, no whale alignment) -> 0.65x Defensive risk ($6.50)
    sig_def = {
        "id": "SOL_DEF",
        "symbol": "SOLUSDT",
        "side": "LONG",
        "grade": "A",
        "win_prob_pct": 63.5,
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "max_leverage": 4,
        "price_precision": 2,
        "capital_context": {},
    }
    sz_def = pred._compute_ticket_sizing(sig_def)
    assert sz_def["conviction_tier"] == "DEFENSIVE_A"
    assert math.isclose(sz_def["risk_usd"], 6.50)
    assert sz_def["liq_safe"] is True

    # 2) Apex Whale Grade A+ (74% WP + Trapped Shorts) -> 1.25x risk ($12.50) + TP2_RUNNER -> TP3!
    sig_apex = {
        "id": "SOL_APEX",
        "symbol": "SOLUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "grade": "A+",
        "win_prob_pct": 74.0,
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "active_stop_loss": 98.0,
        "tp1": 103.0,   # +1.5R
        "tp2": 105.0,   # +2.5R
        "tp3": 107.0,   # +3.5R
        "runner_enabled": True,
        "max_leverage": 4,
        "price_precision": 2,
        "lifecycle": "ARMED",
        "expires_ms": now_ms + 3_600_000,
        "capital_context": {"trapped_oi_regime": "TRAPPED_SHORTS_UNDERWATER"},
    }
    sz_apex = pred._compute_ticket_sizing(sig_apex)
    assert sz_apex["conviction_tier"] == "APEX_WHALE"
    assert math.isclose(sz_apex["risk_usd"], 12.50)

    # Fill @ 100.0 -> IN_TRADE
    pred._step_single_signal(sig_apex, live_px=100.0, now_ms=now_ms, mark_px=100.0)
    assert sig_apex["lifecycle"] == "IN_TRADE"

    # Surge to TP2 (105.2) -> enters TP2_RUNNER (banks 75%, locks runner SL above TP1!)
    pred._step_single_signal(sig_apex, live_px=105.2, now_ms=now_ms + 5_000, mark_px=105.2)
    assert sig_apex["lifecycle"] == "TP2_RUNNER"
    assert sig_apex["active_stop_loss"] > 103.0

    # Extend into TP3 (107.2) -> resolves TP2_WON with runner_hit_tp3=True and +2.25R (vs +2.00R flat)!
    pred._step_single_signal(sig_apex, live_px=107.2, now_ms=now_ms + 10_000, mark_px=107.2)
    assert sig_apex["lifecycle"] == "TP2_WON"
    assert sig_apex.get("runner_hit_tp3") is True
    assert math.isclose(sig_apex["realized_r"], 2.25)
