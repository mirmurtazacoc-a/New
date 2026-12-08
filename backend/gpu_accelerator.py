"""
RTX 4060 CUDA Tensor Market Scanner & Batched Ridge Alpha Forecaster (backend/gpu_accelerator.py)

Packs live Binance Futures klines across 40-60+ liquid $5-min-notional pairs into a contiguous
3D FP32 GPU Tensor (B, T, 6) on CUDA (CuPy on NVIDIA RTX 4060, with seamless NumPy fallback).
Computes batched EMA(5/9/21), Wilder ATR(14), Wilder RSI(14), Order-Flow Delta Z-Score, RVOL,
and a leak-free Batched L2-Regularized Ridge Regression Next-3-Bar ATR Return Forecaster
in ~1-3 milliseconds per full-market pass.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import site
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("perppulse.gpu")


def _register_windows_nvidia_dlls() -> None:
    """Register pip-installed nvidia/*/bin DLL paths on Windows so CuPy finds CUDA 12 DLLs."""
    if sys.platform != "win32":
        return
    candidates: List[Path] = []
    # Check active virtualenv site-packages first
    venv_sp = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if venv_sp.exists():
        candidates.append(venv_sp)
    for sp in site.getsitepackages():
        nv = Path(sp) / "nvidia"
        if nv.exists():
            candidates.append(nv)

    project_root = Path(__file__).resolve().parent.parent
    cupy_cache = project_root / "data" / "cupy_cache"
    try:
        cupy_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("CUPY_CACHE_DIR", str(cupy_cache))
    except Exception:
        pass

    added_paths: List[str] = []
    for nv_root in candidates:
        rt_dir = nv_root / "cuda_runtime"
        if rt_dir.is_dir():
            os.environ.setdefault("CUDA_PATH", str(rt_dir.resolve()))
        for bin_dir in nv_root.glob("*/bin"):
            if bin_dir.is_dir():
                p_str = str(bin_dir.resolve())
                if p_str not in added_paths:
                    added_paths.append(p_str)
                    try:
                        os.add_dll_directory(p_str)
                    except Exception:
                        pass
    if added_paths:
        os.environ["PATH"] = os.pathsep.join(added_paths) + os.pathsep + os.environ.get("PATH", "")


_register_windows_nvidia_dlls()

try:
    import cupy as cp  # type: ignore

    _DEV_COUNT = cp.cuda.runtime.getDeviceCount()
    if _DEV_COUNT > 0:
        _PROPS = cp.cuda.runtime.getDeviceProperties(0)
        _GPU_NAME = _PROPS["name"].decode("utf-8", errors="ignore") if isinstance(_PROPS["name"], bytes) else str(_PROPS["name"])
        # Warm-up tiny kernel + cublas GEMM to compile/cache on startup (cusolver-free)
        _w = cp.eye(4, dtype=cp.float32)
        _ = cp.matmul(_w, cp.ones((4, 1), dtype=cp.float32))
        cp.cuda.Stream.null.synchronize()
        GPU_AVAILABLE = True
    else:
        cp = None  # type: ignore
        _GPU_NAME = "CPU Vectorized (No CUDA Device)"
        GPU_AVAILABLE = False
except Exception as _gpu_exc:
    cp = None  # type: ignore
    _GPU_NAME = f"CPU NumPy Fallback ({type(_gpu_exc).__name__})"
    GPU_AVAILABLE = False
    logger.info("CUDA CuPy unavailable, falling back to vectorized NumPy: %s", _gpu_exc)


class RTX4060TensorScanner:
    """High-throughput GPU batched feature & Ridge alpha engine across Binance USDT perps."""

    def __init__(self) -> None:
        self.gpu_available: bool = GPU_AVAILABLE
        self.device_name: str = _GPU_NAME
        self.last_batch_ms: float = 0.0
        self.last_coins_scanned: int = 0
        self.total_batches_run: int = 0
        if self.gpu_available:
            try:
                dummy = [
                    {"open": 10.0, "high": 10.1, "low": 9.9, "close": 10.02, "quote_volume": 1000.0, "taker_buy_quote": 520.0}
                    for _ in range(84)
                ]
                self.score_kline_batch({"_WARM1": dummy, "_WARM2": dummy}, {}, seq_len=84)
                self.last_batch_ms = 0.0
                self.last_coins_scanned = 0
                self.total_batches_run = 0
            except Exception:
                pass

    @staticmethod
    def _batched_spd_solve(A: Any, rhs: Any, xp_mod: Any) -> Any:
        """Solve strictly SPD system A @ W = rhs for A:(B,K,K), rhs:(B,K,1) on CUDA without cusolver."""
        _, K, _ = A.shape
        L = xp_mod.zeros_like(A)
        for j in range(K):
            dot_jj = xp_mod.sum(L[:, j, :j] * L[:, j, :j], axis=1) if j > 0 else xp_mod.float32(0.0)
            L[:, j, j] = xp_mod.sqrt(xp_mod.maximum(A[:, j, j] - dot_jj, xp_mod.float32(1e-6)))
            for i in range(j + 1, K):
                dot_ij = xp_mod.sum(L[:, i, :j] * L[:, j, :j], axis=1) if j > 0 else xp_mod.float32(0.0)
                L[:, i, j] = (A[:, i, j] - dot_ij) / L[:, j, j]

        y = xp_mod.zeros_like(rhs[:, :, 0])
        b_vec = rhs[:, :, 0]
        for i in range(K):
            s = xp_mod.sum(L[:, i, :i] * y[:, :i], axis=1) if i > 0 else xp_mod.float32(0.0)
            y[:, i] = (b_vec[:, i] - s) / L[:, i, i]

        w = xp_mod.zeros_like(y)
        for i in range(K - 1, -1, -1):
            s = xp_mod.sum(L[:, i + 1 :, i] * w[:, i + 1 :], axis=1) if i < K - 1 else xp_mod.float32(0.0)
            w[:, i] = (y[:, i] - s) / L[:, i, i]
        return w[:, :, None]

    def get_telemetry(self) -> Dict[str, Any]:
        vram_free_mb = 0
        vram_total_mb = 0
        if self.gpu_available and cp is not None:
            try:
                free_b, total_b = cp.cuda.runtime.memGetInfo()
                vram_free_mb = int(free_b // (1024 * 1024))
                vram_total_mb = int(total_b // (1024 * 1024))
            except Exception:
                pass
        return {
            "gpu_enabled": self.gpu_available,
            "backend": "CUDA CuPy FP32" if self.gpu_available else "NumPy Vectorized",
            "device_name": self.device_name,
            "last_batch_ms": round(self.last_batch_ms, 2),
            "last_coins_scanned": self.last_coins_scanned,
            "total_batches_run": self.total_batches_run,
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
        }

    def rank_whole_market_candidates(
        self,
        market_state: Dict[str, Dict[str, Any]],
        symbols_meta: Dict[str, Dict[str, Any]],
        max_min_notional: float = 6.0,
        min_quote_vol_24h: float = 2_000_000.0,
        top_k: int = 52,
    ) -> List[str]:
        """
        Stage 1 (Zero REST Weight): Score all 500+ symbols on GPU/vectorized arrays
        filtering strictly for <= $6 MIN_NOTIONAL ($10-safe) & active liquidity/momentum (catches $2M+ ignitions like TAGUSDT).
        """
        syms: List[str] = []
        rows: List[List[float]] = []

        for sym, st in market_state.items():
            meta = symbols_meta.get(sym)
            if not meta:
                continue
            if float(meta.get("minNotional", 5.0) or 5.0) > max_min_notional:
                continue
            qvol = float(st.get("quote_volume_24h", 0.0) or 0.0)
            px = float(st.get("last_price", 0.0) or 0.0)
            if qvol < min_quote_vol_24h or px <= 0:
                continue
            chg24 = abs(float(st.get("change_24h_pct", 0.0) or 0.0))
            chg5 = abs(float(st.get("change_5m_pct", 0.0) or 0.0))
            chg15 = abs(float(st.get("change_15m_pct", 0.0) or 0.0))
            vpace = float(st.get("vol_pace_5m_mult", 1.0) or 1.0)
            fund = abs(float(st.get("funding_rate_pct", 0.0) or 0.0))
            liq = float(st.get("short_liq_5m_usd", 0.0) or 0.0) + float(st.get("long_liq_5m_usd", 0.0) or 0.0)
            syms.append(sym)
            rows.append([math.log10(max(qvol, 1.0)), chg24, (chg5 * 3.0 + chg15 * 2.2) + max(0.0, vpace - 1.0) * 3.0, fund * 25.0, math.log1p(liq)])

        if not syms:
            return []

        xp = cp if (self.gpu_available and cp is not None) else np
        mat = xp.asarray(rows, dtype=xp.float32)
        weights = xp.asarray([1.4, 0.45, 1.8, 1.2, 0.9], dtype=xp.float32)
        scores = mat @ weights
        order = xp.argsort(-scores)
        top_idx = order[:top_k].tolist() if hasattr(order, "tolist") else list(order[:top_k])
        return [syms[int(i)] for i in top_idx]

    def score_kline_batch(
        self,
        symbol_klines: Dict[str, List[Dict[str, Any]]],
        market_state: Dict[str, Dict[str, Any]],
        seq_len: int = 84,
    ) -> List[Dict[str, Any]]:
        """
        Stage 2: Pack [B, T, 6] klines onto RTX 4060 CUDA tensor, compute batched indicators
        + batched Ridge Regression 3-bar ATR return predictions across all B coins simultaneously.
        """
        t_start = time.perf_counter()
        valid_syms: List[str] = []
        batch_list: List[np.ndarray] = []

        for sym, klines in symbol_klines.items():
            if len(klines) < seq_len:
                continue
            tail = klines[-seq_len:]
            arr = np.empty((seq_len, 6), dtype=np.float32)
            for idx, c in enumerate(tail):
                arr[idx, 0] = float(c["open"])
                arr[idx, 1] = float(c["high"])
                arr[idx, 2] = float(c["low"])
                arr[idx, 3] = float(c["close"])
                arr[idx, 4] = float(c.get("quote_volume", 0.0) or 0.0)
                arr[idx, 5] = float(c.get("taker_buy_quote", 0.0) or 0.0)

            # Inject real-time sub-second price into latest bar close/high/low
            st = market_state.get(sym)
            if st:
                live_px = float(st.get("last_price") or st.get("mark_price") or 0.0)
                if live_px > 0:
                    arr[-1, 3] = live_px
                    if live_px > arr[-1, 1]:
                        arr[-1, 1] = live_px
                    if live_px < arr[-1, 2]:
                        arr[-1, 2] = live_px

            valid_syms.append(sym)
            batch_list.append(arr)

        if not valid_syms:
            return []

        xp = cp if (self.gpu_available and cp is not None) else np
        # Shape: (B, T, 6) on RTX 4060 VRAM
        X = xp.asarray(np.stack(batch_list, axis=0), dtype=xp.float32)
        B, T, _ = X.shape

        opens = X[:, :, 0]
        highs = X[:, :, 1]
        lows = X[:, :, 2]
        closes = X[:, :, 3]
        qvols = X[:, :, 4]
        tb_qvols = X[:, :, 5]

        eps = xp.float32(1e-9)

        # 1. Batched EMA(5), EMA(9), EMA(21) across all B coins simultaneously
        def _batched_ema(series: Any, period: int) -> Any:
            out = xp.empty_like(series)
            out[:, 0] = series[:, 0]
            alpha = xp.float32(2.0 / (period + 1.0))
            one_m = xp.float32(1.0 - alpha)
            for t in range(1, T):
                out[:, t] = series[:, t] * alpha + out[:, t - 1] * one_m
            return out

        ema5 = _batched_ema(closes, 5)
        ema9 = _batched_ema(closes, 9)
        ema21 = _batched_ema(closes, 21)

        # 2. Batched Wilder ATR(14) & RSI(14)
        prev_c = xp.concatenate([closes[:, :1], closes[:, :-1]], axis=1)
        tr = xp.maximum(highs - lows, xp.maximum(xp.abs(highs - prev_c), xp.abs(lows - prev_c)))
        atr14 = _batched_ema(tr, 27)  # Wilder alpha=1/14 matches EMA period 27

        diff = closes[:, 1:] - closes[:, :-1]
        gains = xp.concatenate([xp.zeros((B, 1), dtype=xp.float32), xp.maximum(diff, 0.0)], axis=1)
        losses = xp.concatenate([xp.zeros((B, 1), dtype=xp.float32), xp.maximum(-diff, 0.0)], axis=1)
        avg_g = _batched_ema(gains, 27)
        avg_l = _batched_ema(losses, 27)
        rs = avg_g / xp.maximum(avg_l, eps)
        rsi14 = 100.0 - (100.0 / (1.0 + rs))

        # 3. Batched Taker Order-Flow Delta Z-Score & RVOL
        bar_delta = 2.0 * tb_qvols - qvols
        # Rolling 20-bar stats using windows
        delta_mean = xp.mean(bar_delta[:, -25:-1], axis=1, keepdims=True)
        delta_std = xp.maximum(xp.std(bar_delta[:, -25:-1], axis=1, keepdims=True), xp.float32(1.0))
        delta_z = (bar_delta - delta_mean) / delta_std

        vol_base = xp.maximum(xp.mean(qvols[:, -22:-2], axis=1), xp.float32(1.0))
        rvol_curr = qvols[:, -1] / vol_base
        rvol_prev = qvols[:, -2] / vol_base
        eff_rvol = xp.maximum(rvol_curr, rvol_prev)

        # 4. Leak-Free Batched GPU Ridge Regression Forecaster:
        # Train on t = 22 .. T-5 to predict 3-bar forward ATR-normalized move Y = (close[t+3] - close[t]) / atr[t]
        t0, t1 = 22, T - 4
        safe_atr = xp.maximum(atr14, closes * xp.float32(0.0015))

        f1 = (closes[:, 1:] - closes[:, :-1]) / safe_atr[:, 1:]
        f1 = xp.concatenate([xp.zeros((B, 1), dtype=xp.float32), f1], axis=1)
        f3 = (closes[:, 3:] - closes[:, :-3]) / safe_atr[:, 3:]
        f3 = xp.concatenate([xp.zeros((B, 3), dtype=xp.float32), f3], axis=1)
        f_ema = (ema9 - ema21) / safe_atr
        f_rsi = (rsi14 - 50.0) / 25.0
        f_oflow = xp.clip(delta_z, -3.5, 3.5)
        f_bias = xp.ones((B, T), dtype=xp.float32)

        # Stack features -> (B, T, 6)
        feats = xp.stack([f1, f3, f_ema, f_rsi, f_oflow, f_bias], axis=-1)
        Phi_train = feats[:, t0:t1, :]  # (B, N, 6)
        Y_train = ((closes[:, t0 + 3 : t1 + 3] - closes[:, t0:t1]) / safe_atr[:, t0:t1])[..., None]  # (B, N, 1)

        # Batched normal equations: (Phi^T Phi + lambda I) W = Phi^T Y  across all B coins on RTX 4060!
        PhiT = xp.swapaxes(Phi_train, 1, 2)  # (B, 6, N)
        reg = xp.eye(6, dtype=xp.float32)[None, :, :] * xp.float32(8.0)
        A = xp.matmul(PhiT, Phi_train) + reg  # (B, 6, 6) strictly SPD
        rhs = xp.matmul(PhiT, Y_train)        # (B, 6, 1)
        W = self._batched_spd_solve(A, rhs, xp)  # (B, 6, 1) cusolver-free GPU Cholesky

        # Predict live next-3-bar ATR-normalized move from latest feature vector feats[:, -1:, :]
        pred_atr_move = xp.matmul(feats[:, -1:, :], W)[:, 0, 0]  # (B,)

        # Micro-structure breakouts & sweeps on latest bars
        hi_12 = xp.max(highs[:, -14:-2], axis=1)
        lo_12 = xp.min(lows[:, -14:-2], axis=1)
        last_c = closes[:, -1]
        last_o = opens[:, -1]
        last_atr = safe_atr[:, -1]
        last_rsi = rsi14[:, -1]
        last_e5 = ema5[:, -1]
        last_e9 = ema9[:, -1]
        last_e21 = ema21[:, -1]
        last_dz = delta_z[:, -1] + 0.5 * delta_z[:, -2]

        if self.gpu_available and cp is not None:
            cp.cuda.Stream.null.synchronize()
            to_np = cp.asnumpy
        else:
            to_np = np.asarray

        pred_np = to_np(pred_atr_move)
        c_np = to_np(last_c)
        o_np = to_np(last_o)
        atr_np = to_np(last_atr)
        rsi_np = to_np(last_rsi)
        e5_np = to_np(last_e5)
        e9_np = to_np(last_e9)
        e21_np = to_np(last_e21)
        dz_np = to_np(last_dz)
        rvol_np = to_np(eff_rvol)
        hi12_np = to_np(hi_12)
        lo12_np = to_np(lo_12)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.last_batch_ms = elapsed_ms
        self.last_coins_scanned = B
        self.total_batches_run += 1

        signals: List[Dict[str, Any]] = []
        for i, sym in enumerate(valid_syms):
            px = float(c_np[i])
            atr = float(atr_np[i])
            atr_pct = (atr / max(px, 1e-12)) * 100.0
            if atr_pct < 0.12 or atr_pct > 4.5:
                # Skip dead flat coins (<0.12% ATR where fees eat everything) and chaotic >4.5% blowoffs
                continue

            yhat = float(pred_np[i])
            dz = float(dz_np[i])
            rv = float(rvol_np[i])
            rsi = float(rsi_np[i])
            st = market_state.get(sym, {})
            fund_pct = float(st.get("funding_rate_pct", 0.0) or 0.0)

            # Score LONG vs SHORT conviction on [0..100]
            long_score = 42.0
            short_score = 42.0
            reasons_l: List[str] = []
            reasons_s: List[str] = []

            if e5_np[i] >= e9_np[i] >= e21_np[i] and px >= e9_np[i]:
                long_score += 15.0
                reasons_l.append("GPU EMA(5>9>21) velocity alignment")
            elif e5_np[i] <= e9_np[i] <= e21_np[i] and px <= e9_np[i]:
                short_score += 15.0
                reasons_s.append("GPU EMA(5<9<21) bearish cascade")

            if dz >= 0.65:
                long_score += min(14.0, dz * 5.5)
                reasons_l.append(f"Aggressive Taker Buy Flow (Z={dz:+.2f})")
            elif dz <= -0.65:
                short_score += min(14.0, abs(dz) * 5.5)
                reasons_s.append(f"Aggressive Taker Sell Flow (Z={dz:+.2f})")

            if yhat >= 0.12:
                long_score += min(16.0, yhat * 28.0)
                reasons_l.append(f"GPU Ridge Alpha +{yhat:.2f} ATR forecast")
            elif yhat <= -0.12:
                short_score += min(16.0, abs(yhat) * 28.0)
                reasons_s.append(f"GPU Ridge Alpha {yhat:.2f} ATR forecast")

            if px > hi12_np[i] and rv >= 1.3:
                long_score += 10.0
                reasons_l.append(f"12-bar Range Breakout ({rv:.1f}x Vol)")
            elif px < lo12_np[i] and rv >= 1.3:
                short_score += 10.0
                reasons_s.append(f"12-bar Breakdown ({rv:.1f}x Vol)")

            if fund_pct <= -0.04:
                long_score += 7.0
                reasons_l.append(f"Negative Funding Squeeze ({fund_pct:+.3f}%)")
            elif fund_pct >= 0.05:
                short_score += 7.0
                reasons_s.append(f"Crowded Long Funding ({fund_pct:+.3f}%)")

            # Avoid overbought/oversold exhaustion chases
            if rsi > 76:
                long_score -= 14.0
            elif rsi < 24:
                short_score -= 14.0

            if long_score >= short_score:
                side = "LONG"
                score = float(min(97.0, long_score))
                reasons = reasons_l or ["Bullish tensor momentum"]
            else:
                side = "SHORT"
                score = float(min(97.0, short_score))
                reasons = reasons_s or ["Bearish tensor momentum"]

            # Anti-Breakout-Fade Guard (TAGUSDT Fix): NEVER let historical Ridge mean-reversion fade an active breakout!
            chg5_st = float(st.get("change_5m_pct", 0.0) or 0.0)
            vwap24_st = float(st.get("vwap_24h", 0.0) or 0.0)
            if side == "SHORT" and (px > hi12_np[i] or (chg5_st >= 0.65 and e5_np[i] >= e9_np[i] and (vwap24_st <= 0 or px >= vwap24_st))):
                continue
            if side == "LONG" and (px < lo12_np[i] or (chg5_st <= -0.65 and e5_np[i] <= e9_np[i] and (vwap24_st <= 0 or px <= vwap24_st))):
                continue

            if score < 68.0:
                continue

            # v3.4: Minimum 0.62% stop floor prevents 3m noise + fee/tick tax from eating micro/mid slots
            stop_dist = max(1.15 * atr, px * 0.0062)
            tp_dist = stop_dist * 2.25
            if side == "LONG":
                sl = px - stop_dist
                tp = px + tp_dist
            else:
                sl = px + stop_dist
                tp = max(px * 0.1, px - tp_dist)

            # Calibrated GPU grade & win_prob so 3m tensor scans supplement rather than hijack 5m/15m Predicted Trades
            grade = "A+" if (score >= 86.0 and rv >= 2.2) else ("A" if score >= 72.0 else "B")
            cal_wp = round(min(71.5, 43.0 + score * 0.31), 1)
            est_er = round(max(0.32, (cal_wp / 100.0) * 1.65 - (1.0 - cal_wp / 100.0)), 2)
            signals.append(
                {
                    "symbol": sym,
                    "side": side,
                    "timeframe": "3m",
                    "grade": grade,
                    "score": round(score, 1),
                    "win_prob_pct": cal_wp,
                    "expected_r": est_er,
                    "pred_atr_move": round(yhat, 3),
                    "rvol": round(rv, 2),
                    "delta_z": round(dz, 2),
                    "atr_pct": round(atr_pct, 3),
                    "entry_price": px,
                    "stop_loss": sl,
                    "tp1": px + (0.56 * tp_dist if side == "LONG" else -0.56 * tp_dist),
                    "tp2": tp,
                    "rr_ratio": 2.25,
                    "archetype": "GPU TENSOR SCALP",
                    "rationale": reasons[:3],
                }
            )

        signals.sort(key=lambda s: s["score"], reverse=True)
        return signals
