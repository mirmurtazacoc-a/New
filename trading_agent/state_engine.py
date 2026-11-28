"""Strict-causal numeric State Engine (<400 tokens) with staleness, NaN, and clock-skew guards."""
from __future__ import annotations

import math
from typing import Any, Sequence

from trading_agent.schemas import DirectionType, FinalistSetupSchema, MarketStateSnapshot, PolicyConfig


class StateEngineError(RuntimeError):
    """Base error blocking REFLEX/order evaluation on unsafe market data."""


class CausalLeakageError(StateEngineError):
    """Raised if any input timestamp or candle close lies strictly in the future (> decision_ts_ms)."""


class StaleFeedError(StateEngineError):
    """Raised if candle or orderbook feed exceeds max_feed_staleness_ms."""


class ClockSkewError(StateEngineError):
    """Raised if exchange server time vs local clock skew exceeds max_clock_skew_ms."""


class FeedIntegrityError(StateEngineError):
    """Raised on missing data, empty/crossed order book, missing timestamp, or NaN/Inf values."""


def _ema_last(values: Sequence[float], period: int) -> float:
    if not values:
        return 0.0
    alpha = 2.0 / (period + 1.0)
    val = float(values[0])
    for x in values[1:]:
        val = float(x) * alpha + val * (1.0 - alpha)
    return val


def _rsi_14(closes: Sequence[float]) -> float:
    if len(closes) < 15:
        return 50.0
    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, len(closes)):
        d = float(closes[i]) - float(closes[i - 1])
        gains.append(max(0.0, d))
        losses.append(max(0.0, -d))
    avg_g = _ema_last(gains, 27)
    avg_l = _ema_last(losses, 27)
    if avg_l <= 1e-12:
        return 100.0 if avg_g > 0 else 50.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def _atr_14(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float]) -> float:
    n = len(closes)
    if n < 2:
        return abs(float(highs[0]) - float(lows[0])) if n == 1 else 0.0
    trs: list[float] = []
    for i in range(1, n):
        h = float(highs[i])
        l = float(lows[i])
        pc = float(closes[i - 1])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return _ema_last(trs, 27)


def build_market_state_snapshot(
    *,
    symbol: str,
    decision_ts_ms: int,
    local_clock_ts_ms: int,
    exchange_server_ts_ms: int,
    ohlcv_closed: Sequence[Sequence[float]],
    orderbook: dict[str, Any],
    funding_rate: float,
    oi_change_pct: float,
    btc_regime_ret_24h_pct: float,
    account_equity_usd: float,
    peak_equity_usd: float,
    daily_pnl_usd: float,
    open_positions: dict[str, dict[str, Any]],
    setup: FinalistSetupSchema,
    policy: PolicyConfig,
    candle_interval_ms: int = 3_600_000,
    day_start_equity_usd: float = 0.0,
) -> MarketStateSnapshot:
    """
    Validate causal timestamps, clock skew, staleness, and numerical integrity in pure code,
    producing the <400-token numeric MarketStateSnapshot consumed by REFLEX.
    """
    # 1. Clock skew & scalar finiteness checks
    skew_ms = abs(int(local_clock_ts_ms) - int(exchange_server_ts_ms))
    if skew_ms > policy.max_clock_skew_ms:
        raise ClockSkewError(f"Clock skew {skew_ms}ms exceeds limit {policy.max_clock_skew_ms}ms")

    for name, scalar in (
        ("funding_rate", funding_rate),
        ("oi_change_pct", oi_change_pct),
        ("btc_regime_ret_24h_pct", btc_regime_ret_24h_pct),
        ("account_equity_usd", account_equity_usd),
        ("peak_equity_usd", peak_equity_usd),
        ("daily_pnl_usd", daily_pnl_usd),
    ):
        if not math.isfinite(float(scalar)):
            raise FeedIntegrityError(f"Non-finite scalar input {name}={scalar} for {symbol}")

    # 2. OHLCV integrity & strict closed-candle causality check (no unclosed bar fallback!)
    if not ohlcv_closed or len(ohlcv_closed) < 25:
        raise FeedIntegrityError(f"Insufficient closed candles for {symbol}: got {len(ohlcv_closed or [])}, need >=25")

    prev_ts = -1
    for row in ohlcv_closed:
        if len(row) < 6:
            raise FeedIntegrityError(f"Malformed OHLCV row for {symbol}")
        ts = int(row[0])
        if ts <= prev_ts:
            raise FeedIntegrityError(f"Non-monotonic OHLCV timestamps for {symbol} at {ts}")
        if (ts + candle_interval_ms) > decision_ts_ms:
            raise CausalLeakageError(
                f"Unclosed or future candle for {symbol}: close_ts={ts + candle_interval_ms} > decision_ts={decision_ts_ms}"
            )
        o_v, h_v, l_v, c_v, vol_v = float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
        if not (math.isfinite(o_v) and math.isfinite(h_v) and math.isfinite(l_v) and math.isfinite(c_v) and math.isfinite(vol_v)):
            raise FeedIntegrityError(f"Non-finite OHLCV values for {symbol} at {ts}")
        if o_v <= 0 or h_v <= 0 or l_v <= 0 or c_v <= 0 or vol_v < 0 or h_v < l_v:
            raise FeedIntegrityError(f"Invalid OHLCV values for {symbol} at {ts}")
        prev_ts = ts

    last_open_ts = int(ohlcv_closed[-1][0])
    candle_close_ts_ms = last_open_ts + candle_interval_ms

    # Candle freshness check
    if (decision_ts_ms - candle_close_ts_ms) > (candle_interval_ms + policy.max_feed_staleness_ms):
        raise StaleFeedError(f"Stale OHLCV for {symbol}: close_age={decision_ts_ms - candle_close_ts_ms}ms")

    # 3. Orderbook integrity, mandatory timestamp, causality & staleness
    bids = orderbook.get("bids") or []
    asks = orderbook.get("asks") or []
    if not bids or not asks:
        raise FeedIntegrityError(f"Empty order book for {symbol}")

    book_ts_raw = orderbook.get("timestamp")
    if book_ts_raw is None:
        raise FeedIntegrityError(f"Missing orderbook timestamp for {symbol}")
    book_ts_ms = int(book_ts_raw)
    if book_ts_ms > decision_ts_ms:
        raise CausalLeakageError(f"Future orderbook timestamp for {symbol}: {book_ts_ms} > {decision_ts_ms}")
    if (decision_ts_ms - book_ts_ms) > policy.max_feed_staleness_ms:
        raise StaleFeedError(
            f"Stale orderbook for {symbol}: age={decision_ts_ms - book_ts_ms}ms > {policy.max_feed_staleness_ms}ms"
        )

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    if not (math.isfinite(best_bid) and math.isfinite(best_ask)) or best_bid <= 0 or best_ask <= 0:
        raise FeedIntegrityError(f"Invalid top-of-book prices for {symbol}: bid={best_bid}, ask={best_ask}")
    if best_ask < best_bid:
        raise FeedIntegrityError(f"Crossed order book for {symbol}: bid={best_bid} > ask={best_ask}")

    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / mid) * 10_000.0

    top10_bid_usd = 0.0
    for p, q in bids[:10]:
        fp, fq = float(p), float(q)
        if not (math.isfinite(fp) and math.isfinite(fq)) or fp <= 0 or fq < 0:
            raise FeedIntegrityError(f"Invalid bid level in {symbol}")
        top10_bid_usd += fp * fq

    top10_ask_usd = 0.0
    for p, q in asks[:10]:
        fp, fq = float(p), float(q)
        if not (math.isfinite(fp) and math.isfinite(fq)) or fp <= 0 or fq < 0:
            raise FeedIntegrityError(f"Invalid ask level in {symbol}")
        top10_ask_usd += fp * fq

    tot_depth = top10_bid_usd + top10_ask_usd
    obi_top10 = ((top10_bid_usd - top10_ask_usd) / tot_depth) if tot_depth > 0 else 0.0

    # 4. Technical & volatility features in pure code
    highs = [float(r[2]) for r in ohlcv_closed]
    lows = [float(r[3]) for r in ohlcv_closed]
    closes = [float(r[4]) for r in ohlcv_closed]
    vols = [float(r[5]) for r in ohlcv_closed]

    atr = _atr_14(highs, lows, closes)
    atr_pct = (atr / mid) * 100.0

    log_rets = [math.log(closes[i] / closes[i - 1]) for i in range(max(1, len(closes) - 24), len(closes))]
    mean_lr = sum(log_rets) / max(len(log_rets), 1)
    var_lr = sum((r - mean_lr) ** 2 for r in log_rets) / max(len(log_rets) - 1, 1)
    realized_vol_pct = math.sqrt(max(0.0, var_lr)) * 100.0

    ret_1_bar_pct = ((mid / closes[-2]) - 1.0) * 100.0 if len(closes) >= 2 else 0.0
    ret_6_bar_pct = ((mid / closes[-7]) - 1.0) * 100.0 if len(closes) >= 7 else 0.0

    ema12 = _ema_last(closes[-40:], 12)
    ema26 = _ema_last(closes[-60:], 26)
    ema_fast_vs_slow_pct = ((ema12 - ema26) / max(ema26, 1e-12)) * 100.0
    rsi14 = _rsi_14(closes[-45:])

    vol_hist = vols[-21:-1] if len(vols) >= 21 else vols[:-1]
    avg_vol = sum(vol_hist) / max(len(vol_hist), 1)
    rvol_20 = (vols[-1] / avg_vol) if avg_vol > 0 else 1.0

    # 5. Portfolio, exposure, daily loss (vs day_start_equity_usd), and drawdown in pure code
    if account_equity_usd <= 0:
        raise FeedIntegrityError(f"Invalid account equity: {account_equity_usd}")

    eff_peak = max(float(peak_equity_usd), float(account_equity_usd))
    drawdown_pct = max(0.0, ((eff_peak - account_equity_usd) / eff_peak) * 100.0)

    denom_day = float(day_start_equity_usd) if day_start_equity_usd > 0 else float(account_equity_usd - daily_pnl_usd)
    denom_day = max(denom_day, 1e-6)
    daily_pnl_pct = (float(daily_pnl_usd) / denom_day) * 100.0

    pos = open_positions.get(symbol)
    inv_side = 0
    inv_notional = 0.0
    if pos and abs(float(pos.get("qty", 0.0))) > 0:
        q = float(pos["qty"])
        inv_side = 1 if pos.get("side") == "long" or q > 0 else -1
        inv_notional = abs(q) * mid

    gross_exposure_usd = sum(abs(float(p.get("notional_usd", 0.0))) for p in open_positions.values())
    gross_leverage_x = gross_exposure_usd / account_equity_usd

    if setup.bias == "long":
        inv_dist_pct = ((mid - setup.invalidation_price) / mid) * 100.0
    elif setup.bias == "short":
        inv_dist_pct = ((setup.invalidation_price - mid) / mid) * 100.0
    else:
        inv_dist_pct = abs(mid - setup.invalidation_price) / mid * 100.0

    bias_val: DirectionType = setup.bias

    snap = MarketStateSnapshot(
        symbol=symbol,
        decision_ts_ms=decision_ts_ms,
        candle_close_ts_ms=candle_close_ts_ms,
        book_ts_ms=book_ts_ms,
        mid=mid,
        spread_bps=spread_bps,
        obi_top10=max(-1.0, min(1.0, obi_top10)),
        top10_bid_usd=top10_bid_usd,
        top10_ask_usd=top10_ask_usd,
        atr_pct=atr_pct,
        realized_vol_pct=realized_vol_pct,
        ret_1_bar_pct=ret_1_bar_pct,
        ret_6_bar_pct=ret_6_bar_pct,
        ema_fast_vs_slow_pct=ema_fast_vs_slow_pct,
        rsi_14=max(0.0, min(100.0, rsi14)),
        rvol_20=max(0.0, rvol_20),
        funding_bps=float(funding_rate) * 10_000.0,
        oi_change_pct=float(oi_change_pct),
        btc_regime_ret_24h_pct=float(btc_regime_ret_24h_pct),
        inv_side=inv_side,
        inv_notional_usd=inv_notional,
        gross_exposure_usd=gross_exposure_usd,
        gross_leverage_x=gross_leverage_x,
        open_positions_count=len(open_positions),
        daily_pnl_pct=daily_pnl_pct,
        drawdown_pct=drawdown_pct,
        thesis_bias=bias_val,
        invalidation_dist_pct=inv_dist_pct,
    )
    _ = snap.to_compact_prompt_json()
    return snap
