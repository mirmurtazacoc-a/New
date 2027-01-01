"""
Regression Tests for v6.5:
  1. Exchange-vs-PC Clock-Skew Kline Causality Immunity (`parse_ws_kline`, `get_price_envelope_since`,
     `step_and_register_mover_outcomes`, `_get_causal_signal_envelope`)
  2. Universal Same-Direction Mover Post-Win Re-Entry Cooldowns (`_is_mover_on_loss_cooldown`)
  3. Predicted Setups Same-Direction Post-Resolution Cooldown (`_is_on_recent_resolution_cooldown`)
  4. Automatic Startup Scrubbing of `<15s` Clock-Skew Phantoms & Rapid Duplicate Re-Entries
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path

from backend.binance_client import BinanceFuturesClient, parse_ws_kline
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine
from backend.online_learner import OnlineTradingModelLearner
from backend.signal_predictor import MarketSignalPredictor


def test_v65_clock_skew_kline_causality_blocks_pre_entry_wick_fills():
    """
    Simulate a Windows PC clock lagging 3 minutes (-180,000 ms) behind Binance UTC after sleep/wake:
      - Local signal creation time `phase_ms` = 1_800_000_000_000
      - Local current tracker check `now_ms`  = 1_800_000_004_000 (+4s later)
      - Binance current 5m/15m kline `open_ms` = 1_800_000_150_000 (appears +150s in the future vs local PC clock!)
        with Binance `event_ms` = 1_800_000_184_000 and huge pre-entry wicks `[94.0, 112.0]`.
    Verify:
      1. `parse_ws_kline(..., event_ms=..., recv_ms=...)` maps `local_open_ms` back to `<= phase_ms`.
      2. Even an unadjusted raw REST kline with `open_ms > now_ms` is strictly excluded by `until_ms=now_ms`
         and `phase_ms < bo <= ts_ms`, preventing instant 4-second fake fills and fake TP2 wins.
    """
    phase_ms = 1_800_000_000_000
    now_ms = phase_ms + 4_000
    binance_open_ms = phase_ms + 150_000
    binance_event_ms = now_ms + 180_000  # PC lags 180s behind Binance server

    ws_k = {
        "t": binance_open_ms,
        "T": binance_open_ms + 299_999,
        "o": "100.0",
        "h": "112.0",
        "l": "94.0",
        "c": "100.1",
        "v": "5000",
        "q": "500000",
        "n": 420,
        "V": "2600",
        "Q": "260000",
        "x": False,
    }
    parsed = parse_ws_kline(ws_k, event_ms=binance_event_ms, recv_ms=now_ms)
    # 150s apparent future open minus 180s clock lag = opened 30s BEFORE signal creation (`phase_ms - 30_000`)!
    assert parsed["local_open_ms"] == phase_ms - 30_000
    assert parsed["local_open_ms"] < phase_ms

    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    sym = "FOGOUSDT"
    radar._ensure_state(sym)["last_price"] = 100.1
    radar._ensure_state(sym)["mark_price"] = 100.1

    # Inject BOTH the skew-compensated WS kline AND an unadjusted raw future-skewed kline into 15m/5m buffers
    unadjusted_future_bar = {
        "time": binance_open_ms // 1000,
        "open_ms": binance_open_ms,
        "close_ms": binance_open_ms + 899_999,
        "open": 100.0,
        "high": 112.0,
        "low": 94.0,
        "close": 100.1,
        "is_closed": False,
    }
    radar.kline_15m_buffers[sym] = [unadjusted_future_bar]

    r_env = radar.get_price_envelope_since(sym, phase_ms, 100.1, fallback_mark=100.1, exclusive=True, until_ms=now_ms)
    assert r_env["high"] == 100.1
    assert r_env["low"] == 100.1

    # Mover tracker must NOT fill or hit TP2 from the skewed 5m bar's [94.0, 112.0] pre-entry wicks
    mover = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    mover.kline_5m_buffers[sym] = deque([parsed, unadjusted_future_bar], maxlen=192)
    oid = f"MOV_{sym}_LONG_{phase_ms}"
    mover.tracked_outcomes[oid] = {
        "id": oid,
        "engine_version": "6.5",
        "order_kind": "LIMIT",
        "symbol": sym,
        "direction": "LONG",
        "setup_type": "WAVE1_BASE_BREAKOUT_LONG",
        "score": 88,
        "entry_price": 99.2,
        "stop_loss": 97.5,
        "tp1": 101.8,
        "tp2": 104.5,
        "status": "ARMED",
        "realized_r": None,
        "created_ms": phase_ms,
        "filled_ms": None,
        "resolved_ms": None,
    }
    mover.step_and_register_mover_outcomes([], now_ms=now_ms)
    assert mover.tracked_outcomes[oid]["status"] == "ARMED"
    assert mover.tracked_outcomes[oid]["filled_ms"] is None

    # SignalPredictor causal envelope must ALSO exclude the skewed 5m & 15m pre-entry wicks
    predictor = MarketSignalPredictor(client, radar, persist=False)
    predictor.mover_engine = mover
    sig = {
        "id": f"{sym}_15m_LONG_{phase_ms // 1000}",
        "symbol": sym,
        "side": "LONG",
        "timeframe": "15m",
        "lifecycle": "ARMED",
        "created_ms": phase_ms,
        "entry_price": 99.2,
        "stop_loss": 97.5,
        "tp1": 101.8,
        "tp2": 104.5,
    }
    s_env = predictor._get_causal_signal_envelope(sig, live_px=100.1, sl_px_chk=100.1, now_ms=now_ms)
    assert s_env["high"] == 100.1
    assert s_env["low"] == 100.1


def test_v65_universal_mover_post_win_cooldown_blocks_instant_duplicate_reentries():
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    mover = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    base_ms = 1_800_000_000_000

    # Non-trend/non-coil WAVE1_BASE_BREAKOUT_LONG resolved TP2_WON -> must block LONG for 30m, but allow SHORT
    mover.tracked_outcomes["MOV_FOGO_1"] = {
        "id": "MOV_FOGO_1",
        "engine_version": "6.5",
        "symbol": "FOGOUSDT",
        "direction": "LONG",
        "setup_type": "WAVE1_BASE_BREAKOUT_LONG",
        "status": "TP2_WON",
        "realized_r": 2.05,
        "created_ms": base_ms - 600_000,
        "resolved_ms": base_ms,
    }
    assert mover._is_mover_on_loss_cooldown("FOGOUSDT", base_ms + 5_000, direction="LONG", setup_type="WAVE1_BASE_BREAKOUT_LONG") is True
    assert mover._is_mover_on_loss_cooldown("FOGOUSDT", base_ms + 29 * 60_000, direction="LONG", setup_type="BREAKOUT_IGNITION_LONG") is True
    assert mover._is_mover_on_loss_cooldown("FOGOUSDT", base_ms + 5_000, direction="SHORT", setup_type="PUMP_REJECTION_SHORT") is False
    assert mover._is_mover_on_loss_cooldown("FOGOUSDT", base_ms + 31 * 60_000, direction="LONG", setup_type="WAVE1_BASE_BREAKOUT_LONG") is False

    # Non-trend SWEEP_RECLAIM_LONG resolved TP1_BE_WIN -> must block LONG for 20m
    mover.tracked_outcomes["MOV_SEI_1"] = {
        "id": "MOV_SEI_1",
        "engine_version": "6.5",
        "symbol": "SEIUSDT",
        "direction": "LONG",
        "setup_type": "SWEEP_RECLAIM_LONG",
        "status": "TP1_BE_WIN",
        "realized_r": 0.68,
        "created_ms": base_ms - 500_000,
        "resolved_ms": base_ms,
    }
    assert mover._is_mover_on_loss_cooldown("SEIUSDT", base_ms + 10_000, direction="LONG", setup_type="SWEEP_RECLAIM_LONG") is True
    assert mover._is_mover_on_loss_cooldown("SEIUSDT", base_ms + 21 * 60_000, direction="LONG", setup_type="SWEEP_RECLAIM_LONG") is False


def test_v65_predicted_setups_resolution_cooldown_and_startup_phantom_scrub(tmp_path: Path):
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    predictor = MarketSignalPredictor(client, radar, persist=False)
    base_ms = 1_800_000_000_000

    predictor.signals["PENGU_15m_1"] = {
        "id": "PENGU_15m_1",
        "symbol": "PENGUUSDT",
        "side": "LONG",
        "timeframe": "15m",
        "lifecycle": "TP1_BE_WIN",
        "realized_r": 1.44,
        "created_ms": base_ms - 900_000,
        "resolved_ms": base_ms,
    }
    # 15m same-side blocked for 30m; opposite side and 5m timeframe unaffected
    assert predictor._is_on_recent_resolution_cooldown("PENGUUSDT", "LONG", "15m", base_ms + 15_000) is True
    assert predictor._is_on_recent_resolution_cooldown("PENGUUSDT", "SHORT", "15m", base_ms + 15_000) is False
    assert predictor._is_on_recent_resolution_cooldown("PENGUUSDT", "LONG", "5m", base_ms + 15_000) is False
    assert predictor._is_on_recent_resolution_cooldown("PENGUUSDT", "LONG", "15m", base_ms + 31 * 60_000) is False

    # Online learner hygiene guard rejects <15s clock-skew phantom fills
    learner = OnlineTradingModelLearner(
        ledger_path=tmp_path / "ledger.jsonl",
        model_path=tmp_path / "model.json",
        auto_bootstrap=False,
    )
    skew_phantom = {
        "id": "PENGUUSDT_15m_LONG_1800000000",
        "engine_version": "6.4",
        "symbol": "PENGUUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 1.0,
        "fill_price": 1.0,
        "realized_r": 1.44,
        "rr_ratio": 2.3,
        "confluence_score": 78,
        "created_ms": base_ms,
        "resolved_ms": base_ms + 7_000,
    }
    assert learner._build_sample_from_predicted_signal(skew_phantom) is None

    real_trade = dict(skew_phantom, id="PENGUUSDT_15m_LONG_1800001000", resolved_ms=base_ms + 420_000)
    built = learner._build_sample_from_predicted_signal(real_trade)
    assert built is not None
    assert built["win"] == 1

    # Mover startup loader purges <15s clock-skew phantoms & <20m duplicate re-entry clones automatically
    mov_file = tmp_path / "mover_outcomes.json"
    mov_file.write_text(
        json.dumps(
            {
                "outcomes": [
                    {
                        "id": "MOV_REAL_1",
                        "engine_version": "6.4",
                        "symbol": "SUSDT",
                        "direction": "LONG",
                        "status": "TP2_WON",
                        "realized_r": 2.1,
                        "created_ms": base_ms,
                        "resolved_ms": base_ms + 300_000,
                    },
                    {
                        "id": "MOV_DUP_2",
                        "engine_version": "6.4",
                        "symbol": "SUSDT",
                        "direction": "LONG",
                        "status": "TP2_WON",
                        "realized_r": 2.1,
                        "created_ms": base_ms + 360_000,  # Only 1m after MOV_REAL_1 resolved (<20m)
                        "resolved_ms": base_ms + 600_000,
                    },
                    {
                        "id": "MOV_SKEW_3",
                        "engine_version": "6.4",
                        "symbol": "FOGOUSDT",
                        "direction": "LONG",
                        "status": "TP2_WON",
                        "realized_r": 2.2,
                        "created_ms": base_ms + 700_000,
                        "resolved_ms": base_ms + 704_000,  # 4s phantom fill
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    mover_disk = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    mover_disk.outcomes_file = mov_file
    mover_disk._load_persisted_outcomes()
    assert list(mover_disk.tracked_outcomes.keys()) == ["MOV_REAL_1"]
