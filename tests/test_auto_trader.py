"""Verification suite for Multi-Slot ($10/trade) RTX 4060 GPU Auto-Scalp Bot."""
from __future__ import annotations

import pytest

from backend.auto_trader import MicroAutoScalpBot, size_micro_account_trade
from backend.binance_client import BinanceFuturesClient
from backend.gpu_accelerator import RTX4060TensorScanner
from backend.market_radar import MarketRadar
from backend.signal_predictor import MarketSignalPredictor


def test_micro_account_blocks_100_dollar_btc_and_sizes_5_dollar_pairs() -> None:
    btc_meta = {
        "symbol": "BTCUSDT",
        "pricePrecision": 1,
        "tickSize": 0.1,
        "quantityPrecision": 3,
        "stepSize": 0.001,
        "minQty": 0.001,
        "minNotional": 100.0,
    }
    res_btc = size_micro_account_trade(
        equity_usdt=10.0,
        entry_price=60000.0,
        stop_loss=59500.0,
        take_profit=61200.0,
        meta=btc_meta,
        risk_pct=2.0,
        max_leverage=3,
    )
    assert res_btc["eligible"] is False
    assert "MIN_NOTIONAL" in res_btc["reason"]

    sol_meta = {
        "symbol": "SOLUSDT",
        "pricePrecision": 2,
        "tickSize": 0.01,
        "quantityPrecision": 2,
        "stepSize": 0.01,
        "minQty": 0.01,
        "minNotional": 5.0,
    }
    res_sol = size_micro_account_trade(
        equity_usdt=10.0,
        entry_price=70.00,
        stop_loss=69.30,
        take_profit=71.60,
        meta=sol_meta,
        risk_pct=2.0,
        max_leverage=3,
    )
    assert res_sol["eligible"] is True
    assert 5.5 <= res_sol["notional_usd"] <= 26.5
    assert res_sol["risk_usd"] <= 0.25


def test_rtx_gpu_batched_tensor_scanner() -> None:
    scanner = RTX4060TensorScanner()
    telem = scanner.get_telemetry()
    assert "device_name" in telem

    # Build 12 synthetic coin kline histories (90 bars each) with strong upward velocity on COIN0USDT
    batch = {}
    mkt = {}
    for s_idx in range(12):
        sym = f"COIN{s_idx}USDT"
        klines = []
        px = 10.0
        for t in range(90):
            drift = 0.06 if s_idx == 0 else (0.01 if t % 2 == 0 else -0.01)
            px = max(1.0, px + drift)
            qv = 250_000.0 if (s_idx == 0 and t >= 85) else 80_000.0
            tbq = qv * (0.72 if s_idx == 0 else 0.50)
            klines.append(
                {
                    "time": 1_760_000_000 + t * 180,
                    "open": px - 0.03,
                    "high": px + 0.05,
                    "low": px - 0.04,
                    "close": px,
                    "quote_volume": qv,
                    "taker_buy_quote": tbq,
                }
            )
        batch[sym] = klines
        mkt[sym] = {"last_price": px, "funding_rate_pct": -0.06 if s_idx == 0 else 0.01}

    sigs = scanner.score_kline_batch(batch, mkt, seq_len=84)
    assert scanner.last_coins_scanned == 12
    assert scanner.last_batch_ms >= 0.0
    assert any(s["symbol"] == "COIN0USDT" and s["side"] == "LONG" for s in sigs)


@pytest.mark.asyncio
async def test_multi_slot_concurrent_10_dollar_trades_trailing_and_kill_switch() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"SOLUSDT", "XRPUSDT", "DOGEUSDT"})
    predictor = MarketSignalPredictor(client, radar, persist=False)
    bot = MicroAutoScalpBot(client, radar, predictor, persist=False)
    bot.update_settings({"max_concurrent_slots": 3, "slot_size_usd": 10.0})
    bot.reset_paper_wallet()
    assert bot.paper_equity == 30.0  # 3 slots x $10 each

    sol_meta = {"symbol": "SOLUSDT", "pricePrecision": 2, "tickSize": 0.01, "quantityPrecision": 2, "stepSize": 0.01, "minQty": 0.01, "minNotional": 5.0}
    xrp_meta = {"symbol": "XRPUSDT", "pricePrecision": 4, "tickSize": 0.0001, "quantityPrecision": 1, "stepSize": 0.1, "minQty": 0.1, "minNotional": 5.0}

    s_sol = size_micro_account_trade(10.0, 70.00, 69.30, 71.50, sol_meta, risk_pct=2.0, max_leverage=3)
    s_xrp = size_micro_account_trade(10.0, 1.5000, 1.4850, 1.5300, xrp_meta, risk_pct=2.0, max_leverage=3)

    # Open TWO concurrent $10 trades simultaneously!
    await bot._open_position_order({"grade": "A+"}, s_sol, 70.00, 70.00, slot_usd=10.0)
    await bot._open_position_order({"grade": "A"}, s_xrp, 1.5000, 1.5000, slot_usd=10.0)
    assert len(bot.open_trades) == 2

    # Rally SOL to +1.4R (70.98) => v5.2 locks BE+Fees defensively at +0.85R (trailing arms at +1.40R+ single-target)
    radar.ingest_ticker_array(
        [
            {"s": "SOLUSDT", "c": "70.98", "P": "3.2", "q": "120000000"},
            {"s": "XRPUSDT", "c": "1.5020", "P": "1.1", "q": "150000000"},
        ]
    )
    await bot._manage_all_open_trades()
    assert bot.open_trades["SOLUSDT"]["be_locked"] is True
    assert bot.open_trades["SOLUSDT"]["stop_loss"] >= 70.07

    # Rally SOL to +1.45R (71.02) => activates Dynamic Trailing Profit Lock!
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "71.02", "P": "3.4", "q": "122000000"}])
    await bot._manage_all_open_trades()
    assert bot.open_trades["SOLUSDT"]["trailing_active"] is True
    assert bot.open_trades["SOLUSDT"]["stop_loss"] >= 70.30

    # SOL hits Take-Profit (71.55) => SOL slot banks profit while XRP $10 slot stays open!
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "71.55", "P": "4.2", "q": "125000000"}])
    await bot._manage_all_open_trades()
    assert "SOLUSDT" not in bot.open_trades
    assert "XRPUSDT" in bot.open_trades
    assert bot.paper_equity > 30.25

    # Emergency Kill Switch flattens remaining slots immediately
    await bot.panic_flatten()
    assert len(bot.open_trades) == 0
    assert bot.is_running is False
