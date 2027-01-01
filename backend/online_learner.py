"""
Continuous Leak-Free Online Self-Learning & Calibration Engine (backend/online_learner.py)

Implements rigorous ML best practices for online trading signal & bot calibration:
1. Permanent Deduplicated Ledger (`data/ml_training_ledger.jsonl`):
   - Preserves every resolved Predicted Trade (`TP2_WON`, `TP1_BE_WIN`, `STOPPED`) and full-lifecycle
     Auto-Bot trade (aggregating partial `TP1_50PCT_BANKED` legs with final runner exits by base trade ID
     to eliminate group leakage).
   - Excludes non-target unfilled signals (`MISSED_RUN`, `EXPIRED`, `INVALIDATED`) while tracking counts in
     schema diagnostics.
2. Strict Chronological Split & Leak-Free Featurization:
   - Splits resolved samples chronologically (oldest 80% Train / newest 20% Out-of-Sample Validation)
     BEFORE fitting feature standardization (`mean`, `std` fit strictly on Train).
   - Handles missing historical fields via neutral domain imputations + explicit missingness indicator
     features (`has_full_context`, `has_walk_forward`, `has_obi`).
3. Multi-Model Training, Regularization Tuning & Baseline Comparison:
   - Naive Majority/Prior Baseline & Heuristic Baseline vs:
     (a) L2-Regularized Logistic Classifier (Newton-IRLS, L2 grid tuned on chronological Val Brier Score)
     (b) L2-Regularized Ridge Regressor for Expected Realized R-Multiple
     (c) Recency-Weighted Hierarchical Empirical-Bayes Slice Posteriors (`symbol`, `archetype`, `tf_side`)
   - Reports Brier Score, Log-Loss, F1, Precision@Top, Expected-R MAE/RMSE, Confusion Matrix,
     Bootstrap 95% CIs, Feature Importances, and Slice Error/Quarantine Tables.
4. Safe Promotion Gate:
   - Blends learned predictions smoothly via sample-size shrinkage `n / (n + 25)` and gates linear weights
     on chronological validation Brier score vs baseline so small samples never overfit.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend import config

logger = logging.getLogger("perppulse.learner")

DEFAULT_LEDGER_FILE = config.DATA_DIR / "ml_training_ledger.jsonl"
DEFAULT_MODEL_FILE = config.DATA_DIR / "ml_model_state.json"

FEATURE_NAMES: List[str] = [
    "confluence_norm",      # (confluence_score - 60) / 15
    "edge_spread_norm",     # (confluence_score - counter_score) / 20
    "rr_clipped",           # clip(rr_ratio, 1.0, 4.0)
    "wf_posterior",         # walk_forward.posterior_win_prob (0.54 if missing)
    "wf_pf_clipped",        # clip(walk_forward.profit_factor, 0.3, 3.5)
    "liq_magnet_aligned",   # +1 aligned with Whale Liq Magnet, -1 opposing, 0 neutral
    "sl_protected",         # 1 if stop-loss sits behind sweep/liq pool, else 0
    "obi_aligned",          # directional Top-10 Order Book Imbalance [-1, +1]
    "squeeze_aligned",      # +1 aligned with active squeeze/reversal, -1 opposing, 0 neutral
    "funding_tailwind",     # directional funding squeeze tailwind [-1.5, +1.5]
    "entry_dist_atr",       # clip(entry_distance_atr, 0.0, 3.0)
    "is_15m_tf",            # 1 if 15m swing/intraday, 0 if 3m/5m scalp
    "is_long",              # 1 if LONG, 0 if SHORT
    "has_full_context",     # explicit missingness indicator: 1 if structural context present
    "has_walk_forward",     # explicit missingness indicator: 1 if walk-forward sample_trades > 0
    "has_obi",              # explicit missingness indicator: 1 if orderbook OBI present
    # v5.0 Institutional Alpha Predictors (6 orthogonal regime, whale & cross-venue features)
    "regime_trend_chop",    # ADX/CHOP Trending vs Choppy market alignment [-1, +1]
    "rs_vs_btc_aligned",    # Directional Relative Strength vs BTC [-1.5, +1.5]
    "trapped_oi_aligned",   # Trapped Underwater Shorts/Longs pain fuel [-1, +1]
    "spot_perp_aligned",    # Spot-led Whale Accumulation vs Perp FOMO Basis [-1, +1]
    "multi_ex_aligned",     # 4-Exchange Global OI & Hyperliquid/Bybit Whale Consensus [-1, +1]
    "candle_physics_5m",    # Live 5m Wyckoff Spring/UTAD & CVD Absorption [-1, +1]
]

FEATURE_LABELS: Dict[str, str] = {
    "confluence_norm": "SMC Confluence Score",
    "edge_spread_norm": "Long/Short Score Spread",
    "rr_clipped": "Planned Reward:Risk",
    "wf_posterior": "Coin Walk-Forward Win%",
    "wf_pf_clipped": "Coin Walk-Forward PF",
    "liq_magnet_aligned": "Whale Liquidity Magnet",
    "sl_protected": "Stop-Hunt Protected SL",
    "obi_aligned": "Order Book Imbalance",
    "squeeze_aligned": "Squeeze Phase Alignment",
    "funding_tailwind": "Funding Rate Tailwind",
    "entry_dist_atr": "Entry Distance (ATR)",
    "is_15m_tf": "15m Timeframe Regime",
    "is_long": "Long Direction Bias",
    "has_full_context": "Full Context Indicator",
    "has_walk_forward": "WF History Indicator",
    "has_obi": "Live OBI Indicator",
    "regime_trend_chop": "ADX/CHOP Regime Fit",
    "rs_vs_btc_aligned": "Rel Strength vs BTC",
    "trapped_oi_aligned": "Trapped Underwater OI",
    "spot_perp_aligned": "Spot-vs-Perp Basis Flow",
    "multi_ex_aligned": "4-Ex Whale Consensus",
    "candle_physics_5m": "5m Spring/CVD Physics",
}


def normalize_symbol(raw_sym: str) -> str:
    s = str(raw_sym or "").strip().upper()
    if "/USDT:USDT" in s:
        s = s.replace("/USDT:USDT", "USDT")
    s = s.replace("/", "").replace(":USDT", "")
    return s


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -24.0, 24.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def extract_causal_features(
    *,
    side: str,
    timeframe: str = "5m",
    confluence_score: Optional[float] = None,
    counter_score: Optional[float] = None,
    rr_ratio: Optional[float] = None,
    entry_distance_atr: Optional[float] = None,
    wf_stats: Optional[Dict[str, Any]] = None,
    liquidity_context: Optional[Dict[str, Any]] = None,
    funding_rate_pct: Optional[float] = None,
    obi: Optional[float] = None,
    squeeze_intel: Optional[Dict[str, Any]] = None,
    alpha_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Build strictly causal entry-time numerical feature dictionary with explicit missingness indicators.
    Never drops rows; imputes neutral domain priors when older historical records lack optional fields.
    """
    side_u = str(side or "LONG").upper()
    is_long = 1.0 if side_u == "LONG" else 0.0
    tf_str = str(timeframe or "5m").lower()
    is_15m = 1.0 if tf_str == "15m" else 0.0

    has_full = 1.0 if (confluence_score is not None and liquidity_context is not None) else 0.0
    conf = float(confluence_score) if confluence_score is not None else 64.0
    if counter_score is not None:
        spread = conf - float(counter_score)
    else:
        spread = max(6.0, (conf - 52.0) * 1.15)

    rr = float(rr_ratio) if (rr_ratio is not None and float(rr_ratio) > 0) else 2.0
    dist_atr = float(entry_distance_atr) if entry_distance_atr is not None else 0.30

    wf = wf_stats or {}
    wf_n = int(wf.get("sample_trades", 0) or 0)
    has_wf = 1.0 if wf_n > 0 else 0.0
    wf_prob = float(wf.get("posterior_win_prob", 0.54) or 0.54) if wf_n > 0 else 0.54
    wf_pf = float(wf.get("profit_factor", 1.25) or 1.25) if wf_n > 0 else 1.25

    lc = liquidity_context or {}
    liq_draw = str(lc.get("liquidity_draw", "BALANCED_LIQ_RANGE") or "BALANCED_LIQ_RANGE")
    if side_u == "LONG":
        liq_align = 1.0 if liq_draw == "SHORT_LIQ_MAGNET_UP" else (-1.0 if liq_draw == "LONG_LIQ_MAGNET_DOWN" else 0.0)
    else:
        liq_align = 1.0 if liq_draw == "LONG_LIQ_MAGNET_DOWN" else (-1.0 if liq_draw == "SHORT_LIQ_MAGNET_UP" else 0.0)

    sl_prot = 1.0 if bool(lc.get("sl_protected", False)) else 0.0

    raw_obi = obi if obi is not None else lc.get("obi")
    has_obi_flag = 1.0 if (raw_obi is not None and abs(float(raw_obi)) > 1e-6) else 0.0
    obi_val = float(raw_obi or 0.0)
    obi_aligned = float(np.clip(obi_val if side_u == "LONG" else -obi_val, -1.0, 1.0))

    sq = squeeze_intel or lc.get("squeeze_intel") or {}
    sq_act = str(sq.get("action_side", "WAIT") or "WAIT").upper()
    if sq_act in ("LONG", "SHORT"):
        sq_align = 1.0 if sq_act == side_u else -1.0
    else:
        sq_align = 0.0

    fund = float(funding_rate_pct if funding_rate_pct is not None else lc.get("funding_rate_pct", 0.0) or 0.0)
    fund_tw = float(np.clip((-fund * 12.0) if side_u == "LONG" else (fund * 12.0), -1.5, 1.5))

    # v5.0 Institutional Alpha Features (neutral 0.0 imputation when historical records predate v4.x/v5.0)
    ac = alpha_context or {}
    arch_u = str(ac.get("archetype", "") or "").upper()
    is_trend_arch = any(k in arch_u for k in ("BREAKOUT", "COIL", "SQUEEZE", "BOS", "FVG", "PULLBACK"))
    is_rev_arch = any(k in arch_u for k in ("SWEEP", "SPRING", "UTAD", "REVERSAL", "CAPITULATION", "EXHAUSTED"))

    adx_raw = ac.get("adx14")
    chop_raw = ac.get("chop14")
    mkt_reg = str(ac.get("market_regime", "") or "").upper()
    if adx_raw is not None or chop_raw is not None or mkt_reg:
        adx_v = float(adx_raw) if adx_raw is not None else (28.0 if "TREND" in mkt_reg else (15.0 if "CHOP" in mkt_reg else 21.0))
        chop_v = float(chop_raw) if chop_raw is not None else (42.0 if "TREND" in mkt_reg else (63.0 if "CHOP" in mkt_reg else 52.0))
        if adx_v >= 25.0 and chop_v <= 50.0:
            reg_fit = 0.85 if not is_rev_arch else 0.15
        elif chop_v >= 60.0 and adx_v < 19.0:
            reg_fit = -0.90 if is_trend_arch else (0.55 if is_rev_arch else -0.45)
        else:
            reg_fit = float(np.clip((adx_v - 20.0) / 18.0 - (chop_v - 52.0) / 28.0, -1.0, 1.0))
    else:
        reg_fit = 0.0

    rs_reg = str(ac.get("rs_regime", "IN_LINE") or "IN_LINE").upper()
    rs_pct = ac.get("rs_vs_btc_pct")
    rs_z = ac.get("rs_zscore")
    raw_rs = (
        float(rs_z) * 0.45
        if (rs_z is not None and abs(float(rs_z)) > 1e-6)
        else (float(rs_pct) / 2.2 if (rs_pct is not None and abs(float(rs_pct)) > 1e-6) else 0.0)
    )
    dir_rs = raw_rs if side_u == "LONG" else -raw_rs
    if rs_reg == "ALPHA_LEADER":
        dir_rs = max(dir_rs, 0.85) if side_u == "LONG" else min(dir_rs, -0.95)
    elif rs_reg == "WEAK_LAGGARD":
        dir_rs = min(dir_rs, -0.95) if side_u == "LONG" else max(dir_rs, 0.85)
    rs_aligned = float(np.clip(dir_rs, -1.5, 1.5))

    tr_reg = str(ac.get("trapped_oi_regime", "NONE") or "NONE").upper()
    if side_u == "LONG":
        trapped_align = 1.0 if tr_reg == "TRAPPED_SHORTS_UNDERWATER" else (-1.0 if tr_reg == "TRAPPED_LONGS_UNDERWATER" else 0.0)
    else:
        trapped_align = 1.0 if tr_reg == "TRAPPED_LONGS_UNDERWATER" else (-1.0 if tr_reg == "TRAPPED_SHORTS_UNDERWATER" else 0.0)

    sp_reg = str(ac.get("spot_perp_regime", "NEUTRAL") or "NEUTRAL").upper()
    basis_pct = float(ac.get("basis_pct", 0.0) or 0.0)
    sp_align = 0.0
    if side_u == "LONG":
        if sp_reg in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT"):
            sp_align = 1.0
        elif sp_reg in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP"):
            sp_align = -1.0
        elif basis_pct <= -0.05:
            sp_align = 0.65
        elif basis_pct >= 0.22:
            sp_align = -0.80
    else:
        if sp_reg in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP"):
            sp_align = 1.0
        elif sp_reg in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT"):
            sp_align = -1.0
        elif basis_pct >= 0.18:
            sp_align = 0.65
        elif basis_pct <= -0.22:
            sp_align = -0.75

    mex_reg = str(ac.get("cross_ex_regime", "NEUTRAL") or "NEUTRAL").upper()
    bull_mex = ("HL_WHALES_LONG_VS_BINANCE_SHORTS", "BYBIT_LEADING_LONG", "GLOBAL_4EX_OI_SURGE_BULL")
    bear_mex = ("HL_WHALES_SHORT_VS_BINANCE_LONGS", "BYBIT_LEADING_SHORT", "GLOBAL_4EX_OI_SURGE_BEAR")
    if side_u == "LONG":
        mex_align = 1.0 if mex_reg in bull_mex else (-1.0 if (mex_reg in bear_mex or mex_reg == "BINANCE_ISOLATED_FAKEOUT_LONG") else 0.0)
    else:
        mex_align = 1.0 if mex_reg in bear_mex else (-1.0 if (mex_reg in bull_mex or mex_reg == "BINANCE_ISOLATED_FAKEOUT_SHORT") else 0.0)

    mc5 = ac.get("micro_5m") if isinstance(ac.get("micro_5m"), dict) else ac
    phys_v = 0.0
    if side_u == "LONG":
        if mc5.get("spring_reclaim_long") or mc5.get("bull_cvd_absorption") or mc5.get("coil_pressing_high"):
            phys_v += 0.75
        if mc5.get("lower_wick_spring"):
            phys_v += 0.35
        if mc5.get("upthrust_trap_short") or mc5.get("bear_cvd_exhaustion") or mc5.get("upper_wick_rejection"):
            phys_v -= 0.90
    else:
        if mc5.get("upthrust_trap_short") or mc5.get("bear_cvd_exhaustion") or mc5.get("coil_pressing_low"):
            phys_v += 0.75
        if mc5.get("upper_wick_rejection"):
            phys_v += 0.35
        if mc5.get("spring_reclaim_long") or mc5.get("bull_cvd_absorption") or mc5.get("lower_wick_spring"):
            phys_v -= 0.90
    phys_aligned = float(np.clip(phys_v, -1.0, 1.0))

    return {
        "confluence_norm": round((conf - 60.0) / 15.0, 4),
        "edge_spread_norm": round(spread / 20.0, 4),
        "rr_clipped": round(float(np.clip(rr, 1.0, 4.0)), 4),
        "wf_posterior": round(float(np.clip(wf_prob, 0.20, 0.90)), 4),
        "wf_pf_clipped": round(float(np.clip(wf_pf, 0.30, 3.50)), 4),
        "liq_magnet_aligned": liq_align,
        "sl_protected": sl_prot,
        "obi_aligned": round(obi_aligned, 4),
        "squeeze_aligned": sq_align,
        "funding_tailwind": round(fund_tw, 4),
        "entry_dist_atr": round(float(np.clip(dist_atr, 0.0, 3.0)), 4),
        "is_15m_tf": is_15m,
        "is_long": is_long,
        "has_full_context": has_full,
        "has_walk_forward": has_wf,
        "has_obi": has_obi_flag,
        "regime_trend_chop": round(reg_fit, 4),
        "rs_vs_btc_aligned": round(rs_aligned, 4),
        "trapped_oi_aligned": trapped_align,
        "spot_perp_aligned": round(sp_align, 4),
        "multi_ex_aligned": mex_align,
        "candle_physics_5m": round(phys_aligned, 4),
    }


def features_dict_to_vector(feat_dict: Dict[str, Any]) -> np.ndarray:
    return np.array([float(feat_dict.get(k, 0.0) or 0.0) for k in FEATURE_NAMES], dtype=np.float64)


def fit_l2_logistic_irls(
    X_std: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1.0,
    sample_weights: Optional[np.ndarray] = None,
    max_iter: int = 35,
) -> Tuple[np.ndarray, float]:
    """
    Fit L2-regularized binary logistic regression via damped Newton-IRLS on standardized features.
    Intercept `b` is unpenalized; weights `w` have L2 penalty `l2_reg * ||w||^2`.
    """
    n, d = X_std.shape
    sw = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    sw = sw / max(np.mean(sw), 1e-9)

    pos_rate = float(np.clip(np.average(y, weights=sw), 0.08, 0.92))
    b = math.log(pos_rate / (1.0 - pos_rate))
    w = np.zeros(d, dtype=np.float64)

    # Augmented matrix [1, X_std]
    X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_std])
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[0] = b

    reg_diag = np.full(d + 1, float(max(l2_reg, 1e-4)), dtype=np.float64)
    reg_diag[0] = 1e-6  # Do not shrink intercept toward 0

    def _obj(th: np.ndarray) -> float:
        lg = X_aug @ th
        p_ = np.clip(_sigmoid(lg), 1e-7, 1.0 - 1e-7)
        nll = -float(np.sum(sw * (y * np.log(p_) + (1.0 - y) * np.log(1.0 - p_))))
        pen = 0.5 * float(np.sum(reg_diag[1:] * (th[1:] ** 2)))
        return nll + pen

    cur_loss = _obj(theta)
    for _ in range(max_iter):
        logits = X_aug @ theta
        probs = _sigmoid(logits)
        r = sw * np.maximum(probs * (1.0 - probs), 1e-5)
        grad = X_aug.T @ (sw * (probs - y)) + reg_diag * theta
        grad[0] = float(np.sum(sw * (probs - y)))
        H = (X_aug.T * r) @ X_aug + np.diag(reg_diag)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        # Backtracking line search to guarantee monotone descent on small datasets
        step_scale = 1.0
        theta_new = theta - step
        new_loss = _obj(theta_new)
        while new_loss > cur_loss + 1e-9 and step_scale > 0.05:
            step_scale *= 0.5
            theta_new = theta - step_scale * step
            new_loss = _obj(theta_new)
        if float(np.max(np.abs(step_scale * step))) < 1e-5:
            theta = theta_new
            break
        theta = theta_new
        cur_loss = new_loss

    return theta[1:], float(theta[0])


def fit_l2_ridge(
    X_std: np.ndarray,
    y_r: np.ndarray,
    l2_reg: float = 2.0,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Closed-form weighted L2 Ridge Regressor predicting realized R-multiple."""
    n, d = X_std.shape
    sw = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    sw = sw / max(np.mean(sw), 1e-9)

    X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_std])
    reg_diag = np.full(d + 1, float(max(l2_reg, 1e-3)), dtype=np.float64)
    reg_diag[0] = 1e-6

    XtWX = (X_aug.T * sw) @ X_aug + np.diag(reg_diag)
    XtWy = X_aug.T @ (sw * y_r)
    try:
        theta = np.linalg.solve(XtWX, XtWy)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(XtWX, XtWy, rcond=None)[0]
    return theta[1:], float(theta[0])


class OnlineTradingModelLearner:
    """
    Self-Training & Self-Calibrating ML Hub shared by `MarketSignalPredictor` and `MicroAutoScalpBot`.
    """

    def __init__(
        self,
        ledger_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
        auto_bootstrap: bool = True,
    ) -> None:
        self.ledger_path = Path(ledger_path) if ledger_path else DEFAULT_LEDGER_FILE
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_FILE
        self._lock = threading.RLock()

        self.samples_by_id: Dict[str, Dict[str, Any]] = {}
        self.schema_diagnostics: Dict[str, int] = {
            "dropped_unfilled_signals": 0,
            "aggregated_partial_tp1_legs": 0,
            "missing_full_context_imputed": 0,
            "missing_walk_forward_imputed": 0,
            "missing_obi_imputed": 0,
        }

        # Learned model parameters (initialized to safe neutral prior)
        self.model_version: int = 0
        self.last_trained_ms: int = 0
        self.promoted_linear: bool = False
        self.promoted_ridge: bool = False
        self.best_l2_logistic: float = 2.0
        self.best_l2_ridge: float = 4.0

        self.scaler_mean: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.scaler_std: np.ndarray = np.ones(len(FEATURE_NAMES), dtype=np.float64)
        self.log_weights: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.log_intercept: float = 0.0
        self.ridge_weights: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.ridge_intercept: float = 0.15

        # Empirical-Bayes shrunk slice tables
        self.symbol_posteriors: Dict[str, Dict[str, Any]] = {}
        self.archetype_posteriors: Dict[str, Dict[str, Any]] = {}
        self.tf_side_posteriors: Dict[str, Dict[str, Any]] = {}
        self.quarantined_symbols: Dict[str, str] = {}
        self.quarantined_archetypes: Dict[str, str] = {}

        # Validation & comparison telemetry
        self.metrics: Dict[str, Any] = {}

        self._load_ledger()
        self._load_model_state()
        if auto_bootstrap:
            self.bootstrap_from_disk_files()

    # ------------------------------------------------------------------
    # 1. Persistence & Historical Disk Bootstrapper (Zero Data Loss)
    # ------------------------------------------------------------------
    def _load_ledger(self) -> None:
        if not self.ledger_path.exists():
            return
        try:
            for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sid = str(row.get("sample_id", ""))
                if sid:
                    self.samples_by_id[sid] = row
        except Exception as exc:
            logger.warning("Could not load ML training ledger %s: %s", self.ledger_path, exc)

    def _append_ledger_rows(self, new_rows: List[Dict[str, Any]]) -> None:
        if not new_rows:
            return
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                for r in new_rows:
                    fh.write(json.dumps(r) + "\n")
        except Exception as exc:
            logger.warning("Could not append ML training ledger: %s", exc)

    def _rewrite_ledger(self) -> None:
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ordered = sorted(self.samples_by_id.values(), key=lambda r: int(r.get("resolved_ms", 0)))
            with self.ledger_path.open("w", encoding="utf-8") as fh:
                for r in ordered:
                    fh.write(json.dumps(r) + "\n")
        except Exception as exc:
            logger.warning("Could not rewrite ML training ledger: %s", exc)

    def _load_model_state(self) -> None:
        if not self.model_path.exists():
            return
        try:
            raw = json.loads(self.model_path.read_text(encoding="utf-8"))
            saved_names = raw.get("feature_names")
            if not isinstance(saved_names, list) or len(saved_names) < 12:
                return
            self.model_version = int(raw.get("model_version", 0))
            self.last_trained_ms = int(raw.get("last_trained_ms", 0))
            self.promoted_linear = bool(raw.get("promoted_linear", False))
            self.promoted_ridge = bool(raw.get("promoted_ridge", False))
            self.best_l2_logistic = float(raw.get("best_l2_logistic", 2.0))
            self.best_l2_ridge = float(raw.get("best_l2_ridge", 4.0))

            if saved_names == FEATURE_NAMES:
                self.scaler_mean = np.array(raw.get("scaler_mean", self.scaler_mean.tolist()), dtype=np.float64)
                self.scaler_std = np.array(raw.get("scaler_std", self.scaler_std.tolist()), dtype=np.float64)
                self.log_weights = np.array(raw.get("log_weights", self.log_weights.tolist()), dtype=np.float64)
                self.ridge_weights = np.array(raw.get("ridge_weights", self.ridge_weights.tolist()), dtype=np.float64)
            else:
                # Seamless zero-loss migration from 16-feature v3.1-v4.9 state -> 22-feature v5.0 state
                s_mean = raw.get("scaler_mean", [])
                s_std = raw.get("scaler_std", [])
                s_lw = raw.get("log_weights", [])
                s_rw = raw.get("ridge_weights", [])
                new_mean = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
                new_std = np.ones(len(FEATURE_NAMES), dtype=np.float64)
                new_lw = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
                new_rw = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
                for idx_old, fname in enumerate(saved_names):
                    if fname in FEATURE_NAMES:
                        idx_new = FEATURE_NAMES.index(fname)
                        if idx_old < len(s_mean):
                            new_mean[idx_new] = float(s_mean[idx_old])
                        if idx_old < len(s_std):
                            new_std[idx_new] = float(s_std[idx_old])
                        if idx_old < len(s_lw):
                            new_lw[idx_new] = float(s_lw[idx_old])
                        if idx_old < len(s_rw):
                            new_rw[idx_new] = float(s_rw[idx_old])
                self.scaler_mean = new_mean
                self.scaler_std = new_std
                self.log_weights = new_lw
                self.ridge_weights = new_rw

            self.log_intercept = float(raw.get("log_intercept", 0.0))
            self.ridge_intercept = float(raw.get("ridge_intercept", 0.15))
            self.symbol_posteriors = raw.get("symbol_posteriors", {})
            self.archetype_posteriors = raw.get("archetype_posteriors", {})
            self.tf_side_posteriors = raw.get("tf_side_posteriors", {})
            self.quarantined_symbols = raw.get("quarantined_symbols", {})
            self.quarantined_archetypes = raw.get("quarantined_archetypes", {})
            self.schema_diagnostics.update(raw.get("schema_diagnostics", {}))
            self.metrics = raw.get("metrics", {})
        except Exception as exc:
            logger.debug("Could not load ML model state: %s", exc)

    def _save_model_state(self) -> None:
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "model_version": self.model_version,
                "last_trained_ms": self.last_trained_ms,
                "feature_names": FEATURE_NAMES,
                "promoted_linear": self.promoted_linear,
                "promoted_ridge": self.promoted_ridge,
                "best_l2_logistic": self.best_l2_logistic,
                "best_l2_ridge": self.best_l2_ridge,
                "scaler_mean": [round(float(x), 6) for x in self.scaler_mean],
                "scaler_std": [round(float(x), 6) for x in self.scaler_std],
                "log_weights": [round(float(x), 6) for x in self.log_weights],
                "log_intercept": round(float(self.log_intercept), 6),
                "ridge_weights": [round(float(x), 6) for x in self.ridge_weights],
                "ridge_intercept": round(float(self.ridge_intercept), 6),
                "symbol_posteriors": self.symbol_posteriors,
                "archetype_posteriors": self.archetype_posteriors,
                "tf_side_posteriors": self.tf_side_posteriors,
                "quarantined_symbols": self.quarantined_symbols,
                "quarantined_archetypes": self.quarantined_archetypes,
                "schema_diagnostics": self.schema_diagnostics,
                "metrics": self.metrics,
            }
            self.model_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not save ML model state: %s", exc)

    def bootstrap_from_disk_files(
        self,
        predictions_file: Optional[Path] = None,
        autobot_file: Optional[Path] = None,
        agent_portfolio_file: Optional[Path] = None,
        include_legacy_agent: bool = False,
        include_autobot: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Ingest historical resolved outcomes from `predicted_trades.json` (and optionally
        `auto_bot_state.json` / `paper_portfolio.json` when explicitly requested), deduplicating
        cleanly, purging pre-fix adverse-slippage/cross-engine rows on default live startup, and retraining.
        """
        is_default_live = predictions_file is None and autobot_file is None and agent_portfolio_file is None
        use_autobot = bool(autobot_file is not None) if include_autobot is None else bool(include_autobot)
        p_file = predictions_file if predictions_file is not None else (config.DATA_DIR / "predicted_trades.json")
        b_file = autobot_file if autobot_file is not None else (config.DATA_DIR / "auto_bot_state.json")
        a_file = agent_portfolio_file if agent_portfolio_file is not None else (config.DATA_DIR / "agent" / "paper_portfolio.json")

        added: List[Dict[str, Any]] = []
        purged = False
        with self._lock:
            # On default live server startup, purge cross-engine AUTO_BOT / AGENT_8090 rows, sub-15s clock-skew phantoms & rapid duplicate re-entries
            if is_default_live:
                stale_ids = []
                for k, v in self.samples_by_id.items():
                    if v.get("source") in ("AUTO_BOT", "AGENT_8090"):
                        stale_ids.append(k)
                        continue
                    parts_k = str(k).rsplit("_", 1)
                    c_sec = int(parts_k[1]) if len(parts_k) == 2 and parts_k[1].isdigit() else 0
                    res_k = int(v.get("resolved_ms", 0) or 0)
                    if c_sec >= 1_700_000_000 and res_k > 0 and 0 <= (res_k - c_sec * 1000) < 15_000:
                        stale_ids.append(k)
                if stale_ids:
                    for k in stale_ids:
                        self.samples_by_id.pop(k, None)
                    purged = True
                # Also deduplicate live PRED_* samples on same (symbol, side, timeframe) resolved within cooldown window
                ordered_live = sorted(
                    list(self.samples_by_id.items()),
                    key=lambda kv: int(kv[1].get("resolved_ms", 0) or 0),
                )
                last_live_res: Dict[Any, int] = {}
                dup_ids: List[str] = []
                for k, v in ordered_live:
                    if v.get("source") != "PREDICTED_TRADES":
                        continue
                    tf_v = str(v.get("timeframe", "15m"))
                    cd_v = (15 * 60 * 1000) if tf_v in ("3m", "5m") else (30 * 60 * 1000)
                    key_v = (str(v.get("symbol", "")), str(v.get("side", "LONG")).upper(), tf_v)
                    parts_k = str(k).rsplit("_", 1)
                    c_ms_v = (int(parts_k[1]) * 1000) if (len(parts_k) == 2 and parts_k[1].isdigit() and int(parts_k[1]) >= 1_700_000_000) else 0
                    res_v = int(v.get("resolved_ms", 0) or 0)
                    prev_r = last_live_res.get(key_v, 0)
                    if prev_r > 0 and c_ms_v > 0 and 0 <= (c_ms_v - prev_r) < cd_v:
                        dup_ids.append(k)
                        continue
                    if res_v > 0:
                        last_live_res[key_v] = max(prev_r, res_v)
                if dup_ids:
                    for k in dup_ids:
                        self.samples_by_id.pop(k, None)
                    purged = True

            # 1. Predicted Trades (`TP2_WON`, `TP1_BE_WIN`, `STOPPED` only; count & skip unfilled `MISSED_RUN` and adverse chased fills)
            if p_file.exists():
                try:
                    pt_raw = json.loads(p_file.read_text(encoding="utf-8"))
                    valid_pred_ids = set()
                    for sig in pt_raw.get("signals", []):
                        lc = str(sig.get("lifecycle", ""))
                        if lc in ("MISSED_RUN", "EXPIRED", "INVALIDATED"):
                            self.schema_diagnostics["dropped_unfilled_signals"] += 1
                            continue
                        if lc in ("TP2_WON", "TP1_BE_WIN", "STOPPED", "TIME_EXIT", "THESIS_ABORT") and sig.get("realized_r") is not None:
                            row = self._build_sample_from_predicted_signal(sig)
                            if row:
                                valid_pred_ids.add(row["sample_id"])
                                if row["sample_id"] not in self.samples_by_id:
                                    self.samples_by_id[row["sample_id"]] = row
                                    added.append(row)
                            elif is_default_live and sig.get("id"):
                                # Remove previously ingested slippage-corrupted row if present in ledger
                                bad_key = f"PRED_{sig['id']}"
                                if bad_key in self.samples_by_id:
                                    self.samples_by_id.pop(bad_key, None)
                                    purged = True
                except Exception as exc:
                    logger.debug("Bootstrap predicted_trades skipped: %s", exc)

            # 2. Multi-Slot Auto-Bot (`trade_history` aggregated by base trade ID — enabled only when explicitly requested)
            if use_autobot and b_file.exists():
                try:
                    ab_raw = json.loads(b_file.read_text(encoding="utf-8"))
                    grouped: Dict[str, List[Dict[str, Any]]] = {}
                    for tr in ab_raw.get("trade_history", []):
                        raw_id = str(tr.get("id", ""))
                        if not raw_id:
                            continue
                        base_id = raw_id[:-4] if raw_id.endswith("_TP1") else raw_id
                        grouped.setdefault(base_id, []).append(tr)
                    for base_id, legs in grouped.items():
                        # Skip if runner is still open in `open_trades`
                        sym = normalize_symbol(legs[0].get("symbol", ""))
                        open_ots = ab_raw.get("open_trades", {})
                        if isinstance(open_ots, dict) and sym in open_ots and open_ots[sym].get("id") == base_id:
                            continue
                        if len(legs) > 1:
                            self.schema_diagnostics["aggregated_partial_tp1_legs"] += len(legs) - 1
                        row = self._build_sample_from_bot_legs(base_id, legs)
                        if row:
                            prev = self.samples_by_id.get(row["sample_id"])
                            if prev is None or int(row["resolved_ms"]) > int(prev.get("resolved_ms", 0)):
                                self.samples_by_id[row["sample_id"]] = row
                                added.append(row)
                except Exception as exc:
                    logger.debug("Bootstrap auto_bot_state skipped: %s", exc)

            # 3. Walk-Forward Paper Agent (`data/agent/paper_portfolio.json`) — disabled by default so legacy :8090 scraper never pollutes ledger
            if include_legacy_agent and a_file.exists():
                try:
                    ag_raw = json.loads(a_file.read_text(encoding="utf-8"))
                    for idx, ct in enumerate(ag_raw.get("closed_trades", [])):
                        ts = int(ct.get("closed_ts_ms", 0) or 0)
                        sym = normalize_symbol(ct.get("symbol", ""))
                        side = str(ct.get("side", "LONG")).upper()
                        if not sym or ts <= 0:
                            continue
                        sid = f"AGENT_{sym}_{side}_{ts}"
                        if sid in self.samples_by_id:
                            continue
                        net_pnl = float(ct.get("net_pnl_usd", 0.0) or 0.0)
                        # Risk unit ~$0.22 on $100 * 0.22% risk scraper trades
                        est_r = float(np.clip(net_pnl / 0.22, -1.5, 3.0))
                        feats = extract_causal_features(side=side, timeframe="5m")
                        row = {
                            "sample_id": sid,
                            "source": "AGENT_8090",
                            "symbol": sym,
                            "timeframe": "5m",
                            "side": side,
                            "archetype": "SCALP_SCRAPER_EXEC",
                            "grade": "A",
                            "heuristic_prob": 0.56,
                            "realized_r": round(est_r, 4),
                            "win": 1 if net_pnl > 0.005 else 0,
                            "net_pnl_usd": round(net_pnl, 4),
                            "resolved_ms": ts,
                            "features": feats,
                        }
                        self.samples_by_id[sid] = row
                        added.append(row)
                except Exception as exc:
                    logger.debug("Bootstrap agent portfolio skipped: %s", exc)

            if added or purged:
                self._rewrite_ledger()
            if (self.samples_by_id and (added or purged or self.model_version == 0)) or purged:
                return self.train_and_validate()
            return self.get_status_payload()

    # ------------------------------------------------------------------
    # 2. Sample Builders & Live Outcome Ingestion
    # ------------------------------------------------------------------
    def _build_sample_from_predicted_signal(self, sig: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sid = str(sig.get("id", ""))
        if not sid or sig.get("realized_r") is None:
            return None
        # v6.5 Hygiene Guard: Skip sub-15s clock-skew phantom wick fills where explicit created_ms & resolved_ms are <15s apart
        c_ms_sig = int(sig.get("created_ms", 0) or 0)
        res_ms_sig = int(sig.get("resolved_ms", 0) or 0)
        if c_ms_sig > 0 and res_ms_sig > 0 and 0 <= (res_ms_sig - c_ms_sig) < 15_000:
            return None
        # v3.1 Hygiene Guard: Skip v2.9/v3.0 saturation-era trades and v5.2 BE_085R_LOCKED (+0.03R) choked artifacts
        if str(sig.get("engine_version", "")) in ("2.9", "3.0"):
            return None
        if str(sig.get("ratchet_stage", "")) == "BE_085R_LOCKED" or (
            str(sig.get("engine_version", "")) == "5.2"
            and str(sig.get("lifecycle", "")) == "TP1_BE_WIN"
            and float(sig.get("realized_r", 0.0) or 0.0) <= 0.12
        ):
            return None
        # Hygiene Guard: Exclude historical chased fills worse than resting limit `entry_price`
        # (v3.1: allow legitimate E1_40PCT_FRONTRUN fills at/inside the E1 ladder price so E1 winners aren't dropped!)
        if sig.get("fill_price") is not None and sig.get("entry_price"):
            side_chk = str(sig.get("side", "LONG")).upper()
            fill_v = float(sig["fill_price"])
            entry_v = float(sig["entry_price"])
            ladder = sig.get("entry_ladder") if isinstance(sig.get("entry_ladder"), dict) else {}
            e1_v = float(ladder.get("e1_price") or entry_v)
            allowed_long_max = max(entry_v, e1_v) * 1.0005
            allowed_short_min = min(entry_v, e1_v) * 0.9995
            if entry_v > 0 and (
                (side_chk == "LONG" and fill_v > allowed_long_max)
                or (side_chk == "SHORT" and fill_v < allowed_short_min)
            ):
                self.schema_diagnostics["dropped_adverse_fill_signals"] = (
                    int(self.schema_diagnostics.get("dropped_adverse_fill_signals", 0)) + 1
                )
                return None
        # Train strictly on net-of-fees realized R when available
        realized_r = float(sig.get("realized_r_net") if sig.get("realized_r_net") is not None else sig["realized_r"])
        lc = sig.get("liquidity_context") if isinstance(sig.get("liquidity_context"), dict) else None
        wf = sig.get("walk_forward") if isinstance(sig.get("walk_forward"), dict) else None
        cap = sig.get("capital_context") if isinstance(sig.get("capital_context"), dict) else {}
        saved_cal_feats = ((sig.get("ml_calibration") or {}).get("features")) if isinstance(sig.get("ml_calibration"), dict) else None
        # Use causal entry-time entry_distance_atr (never leak post-fill fill_price or exit live_price!)
        dist_atr = float(sig["entry_distance_atr"]) if sig.get("entry_distance_atr") is not None else None
        counter_sc = float(sig["counter_score"]) if sig.get("counter_score") is not None else None

        alpha_ctx = {
            "archetype": str(sig.get("archetype", "")),
            "adx14": cap.get("adx14"),
            "chop14": cap.get("chop14"),
            "market_regime": cap.get("market_regime", ""),
            "rs_regime": cap.get("rs_regime", "IN_LINE"),
            "rs_vs_btc_pct": cap.get("rs_vs_btc_pct"),
            "rs_zscore": cap.get("rs_zscore"),
            "trapped_oi_regime": cap.get("trapped_oi_regime", "NONE"),
            "spot_perp_regime": cap.get("spot_perp_regime", "NEUTRAL"),
            "basis_pct": cap.get("basis_pct", 0.0),
            "cross_ex_regime": cap.get("cross_ex_regime", "NEUTRAL"),
        }
        feats = extract_causal_features(
            side=str(sig.get("side", "LONG")),
            timeframe=str(sig.get("timeframe", "15m")),
            confluence_score=float(sig["confluence_score"]) if sig.get("confluence_score") is not None else None,
            counter_score=counter_sc,
            rr_ratio=float(sig["rr_ratio"]) if sig.get("rr_ratio") is not None else None,
            entry_distance_atr=dist_atr,
            wf_stats=wf,
            liquidity_context=lc,
            funding_rate_pct=lc.get("funding_rate_pct") if lc else None,
            obi=lc.get("obi") if lc else None,
            squeeze_intel=lc.get("squeeze_intel") if lc else None,
            alpha_context=alpha_ctx,
        )
        if isinstance(saved_cal_feats, dict):
            for k_extra in ("regime_trend_chop", "candle_physics_5m"):
                if k_extra in saved_cal_feats and abs(float(feats.get(k_extra, 0.0))) < 1e-6:
                    feats[k_extra] = round(float(saved_cal_feats[k_extra]), 4)
        return {
            "sample_id": f"PRED_{sid}",
            "source": "PREDICTED_TRADES",
            "symbol": normalize_symbol(sig.get("symbol", "")),
            "timeframe": str(sig.get("timeframe", "15m")),
            "side": str(sig.get("side", "LONG")).upper(),
            "archetype": str(sig.get("archetype", "MULTI-TF CONFLUENCE PULLBACK")),
            "grade": str(sig.get("grade", "A")),
            "heuristic_prob": round(float(sig.get("heuristic_win_prob_pct", sig.get("win_prob_pct", 60.0))) / 100.0, 4),
            "realized_r": round(float(np.clip(realized_r, -1.5, 3.5)), 4),
            "win": 1 if realized_r > 0.05 else 0,
            "net_pnl_usd": round(realized_r * 0.18, 4),
            "resolved_ms": int(sig.get("resolved_ms") or sig.get("updated_ms") or int(time.time() * 1000)),
            "features": feats,
        }

    def _build_sample_from_bot_legs(self, base_id: str, legs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not legs:
            return None
        latest = max(legs, key=lambda x: int(x.get("closed_ms", 0) or 0))
        total_net_pnl = sum(float(x.get("net_pnl_usd", 0.0) or 0.0) for x in legs)
        init_risk = float(latest.get("initial_risk_usd") or 0.0)
        if init_risk <= 0:
            slot_usd = max(float(x.get("slot_usd", 10.0) or 10.0) for x in legs)
            if slot_usd <= 5.5 and len(legs) > 1:
                slot_usd *= 2.0
            init_risk = max(0.15, slot_usd * 0.018)
        realized_r = float(np.clip(total_net_pnl / init_risk, -1.5, 3.5))

        side = str(latest.get("side", "LONG")).upper()
        tf = str(latest.get("timeframe", "5m"))
        grade = str(latest.get("grade", "A"))
        saved_feats = latest.get("ml_features")
        if isinstance(saved_feats, dict) and all(k in saved_feats for k in FEATURE_NAMES):
            feats = {k: float(saved_feats[k]) for k in FEATURE_NAMES}
        else:
            feats = extract_causal_features(
                side=side,
                timeframe=tf,
                confluence_score=latest.get("confluence_score"),
                rr_ratio=latest.get("rr_ratio"),
                wf_stats=latest.get("walk_forward"),
                liquidity_context=latest.get("liquidity_context"),
            )

        h_prob = float(latest.get("heuristic_prob", 0.68 if grade == "A+" else 0.62))
        return {
            "sample_id": f"BOT_{base_id}",
            "source": "AUTO_BOT",
            "symbol": normalize_symbol(latest.get("symbol", "")),
            "timeframe": tf,
            "side": side,
            "archetype": str(latest.get("archetype", "BOT_SCALP_EXEC")),
            "grade": grade,
            "heuristic_prob": round(float(np.clip(h_prob, 0.30, 0.90)), 4),
            "realized_r": round(realized_r, 4),
            "win": 1 if total_net_pnl > 0.005 else 0,
            "net_pnl_usd": round(total_net_pnl, 4),
            "resolved_ms": int(latest.get("closed_ms", int(time.time() * 1000))),
            "features": feats,
        }

    def record_predicted_trade(self, sig: Dict[str, Any], auto_retrain: bool = True) -> Optional[Dict[str, Any]]:
        """Record a newly resolved Predicted Trade (`TP2_WON`, `TP1_BE_WIN`, `STOPPED`) and retrain."""
        with self._lock:
            row = self._build_sample_from_predicted_signal(sig)
            if not row:
                return None
            is_new = row["sample_id"] not in self.samples_by_id
            self.samples_by_id[row["sample_id"]] = row
            if is_new:
                self._append_ledger_rows([row])
            if auto_retrain:
                return self.train_and_validate()
            return row

    def record_bot_trade(
        self,
        ot: Dict[str, Any],
        final_leg_net_pnl_usd: float,
        closed_ms: Optional[int] = None,
        auto_retrain: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Record a completed full-lifecycle Auto-Bot slot (combining any banked TP1 50% PnL with final runner PnL).
        """
        with self._lock:
            base_id = str(ot.get("id", "")).removesuffix("_TP1")
            if not base_id:
                return None
            total_pnl = float(final_leg_net_pnl_usd) + float(ot.get("tp1_realized_pnl_usd", 0.0) or 0.0)
            init_risk = float(ot.get("initial_risk_usd", 0.0) or 0.0)
            if init_risk <= 0:
                init_risk = max(0.15, float(ot.get("slot_usd", 10.0) or 10.0) * 0.018)

            leg_syn = {
                "id": base_id,
                "symbol": ot.get("symbol", ""),
                "side": ot.get("side", "LONG"),
                "timeframe": ot.get("timeframe", "5m"),
                "grade": ot.get("grade", "A"),
                "archetype": ot.get("archetype", "BOT_SCALP_EXEC"),
                "slot_usd": ot.get("slot_usd", 10.0),
                "initial_risk_usd": init_risk,
                "net_pnl_usd": total_pnl,
                "heuristic_prob": ot.get("heuristic_prob", 0.64),
                "ml_features": ot.get("ml_features"),
                "closed_ms": closed_ms or int(time.time() * 1000),
            }
            row = self._build_sample_from_bot_legs(base_id, [leg_syn])
            if not row:
                return None
            is_new = row["sample_id"] not in self.samples_by_id
            self.samples_by_id[row["sample_id"]] = row
            if is_new:
                self._append_ledger_rows([row])
            else:
                self._rewrite_ledger()
            if auto_retrain:
                return self.train_and_validate()
            return row

    # ------------------------------------------------------------------
    # 3. Leak-Free Chronological Training, Validation & Model Selection
    # ------------------------------------------------------------------
    def train_and_validate(self) -> Dict[str, Any]:
        """
        Chronologically sort all resolved trades, split 80% Train / 20% Out-of-Sample Validation
        BEFORE fitting preprocessing (`mean`, `std`), tune L2 regularization on Val Brier/MAE,
        update recency-weighted Empirical-Bayes slice posteriors, and apply the safety promotion gate.
        """
        with self._lock:
            samples = sorted(self.samples_by_id.values(), key=lambda r: int(r.get("resolved_ms", 0)))
            n_total = len(samples)
            now_ms = int(time.time() * 1000)

            # Recompute missing-value diagnostics cleanly across current ledger
            self.schema_diagnostics["missing_full_context_imputed"] = sum(
                1 for s in samples if float(s["features"].get("has_full_context", 0.0)) < 0.5
            )
            self.schema_diagnostics["missing_walk_forward_imputed"] = sum(
                1 for s in samples if float(s["features"].get("has_walk_forward", 0.0)) < 0.5
            )
            self.schema_diagnostics["missing_obi_imputed"] = sum(
                1 for s in samples if float(s["features"].get("has_obi", 0.0)) < 0.5
            )

            if n_total < 12:
                self._update_empirical_bayes_slices(samples)
                self.model_version += 1
                self.last_trained_ms = now_ms
                self.promoted_linear = False
                self.log_weights = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
                self.log_intercept = 0.0
                self.ridge_weights = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
                self.ridge_intercept = 0.15
                self.metrics = {
                    "status": "WARMING_UP",
                    "total_samples": n_total,
                    "rich_context_samples": sum(1 for s in samples if float(s["features"].get("has_full_context", 0.0)) > 0.5),
                    "train_samples": n_total,
                    "val_samples": 0,
                    "note": f"Collecting clean limit-filled trades ({n_total}/12) before enabling linear weights; Empirical-Bayes slice calibration active.",
                }
                self._save_model_state()
                return self.get_status_payload()

            # 1. STRICT CHRONOLOGICAL SPLIT ON RICH FULL-CONTEXT TRADES (Exclude 8090/legacy dummy rows when >=16 rich samples exist!)
            rich_samples = [
                s for s in samples
                if float(s["features"].get("has_full_context", 0.0)) > 0.5 and s.get("source") != "AGENT_8090"
            ]
            model_samples = rich_samples if len(rich_samples) >= 16 else samples
            n_mod = len(model_samples)

            split_idx = max(8, min(n_mod - 4, int(round(n_mod * 0.80))))
            train_rows = model_samples[:split_idx]
            val_rows = model_samples[split_idx:]

            X_train_raw = np.vstack([features_dict_to_vector(r["features"]) for r in train_rows])
            y_train = np.array([float(r["win"]) for r in train_rows], dtype=np.float64)
            r_train = np.array([float(r["realized_r"]) for r in train_rows], dtype=np.float64)
            h_train = np.array([float(r.get("heuristic_prob", 0.58)) for r in train_rows], dtype=np.float64)

            X_val_raw = np.vstack([features_dict_to_vector(r["features"]) for r in val_rows])
            y_val = np.array([float(r["win"]) for r in val_rows], dtype=np.float64)
            r_val = np.array([float(r["realized_r"]) for r in val_rows], dtype=np.float64)
            h_val = np.array([float(r.get("heuristic_prob", 0.58)) for r in val_rows], dtype=np.float64)

            # 2. FIT STANDARDIZATION STRICTLY ON CHRONOLOGICAL TRAIN SPLIT ONLY (Zero Data Leakage!)
            train_mean = np.mean(X_train_raw, axis=0)
            train_std = np.std(X_train_raw, axis=0)
            train_std = np.where(train_std < 1e-4, 1.0, train_std)

            X_train_std = np.clip((X_train_raw - train_mean) / train_std, -4.5, 4.5)
            X_val_std = np.clip((X_val_raw - train_mean) / train_std, -4.5, 4.5)

            # Gentle recency & rich-feature weighting on Train (22% floor prevents 1,500-sample tail collapse!)
            n_tr = len(train_rows)
            age_steps = np.arange(n_tr - 1, -1, -1, dtype=np.float64)
            recency_w = np.maximum(0.22, np.power(0.996, age_steps))
            rich_w = np.where(X_train_raw[:, FEATURE_NAMES.index("has_full_context")] > 0.5, 1.35, 0.75)
            sw_train = recency_w * rich_w

            # 3. BASELINES ON OUT-OF-SAMPLE CHRONOLOGICAL VALIDATION
            prior_base_prob = float(np.clip(np.mean(y_train), 0.15, 0.85))
            naive_val_probs = np.full_like(y_val, prior_base_prob)
            naive_brier = float(np.mean((naive_val_probs - y_val) ** 2))
            heur_brier = float(np.mean((h_val - y_val) ** 2))
            baseline_brier = min(naive_brier, heur_brier)

            naive_r_pred = np.full_like(r_val, float(np.mean(r_train)))
            baseline_r_mae = float(np.mean(np.abs(naive_r_pred - r_val)))

            # 4. TRAIN MULTIPLE REGULARIZED CANDIDATE MODELS & SELECT ON VALIDATION
            best_brier = 999.0
            best_l2 = 2.0
            best_w = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
            best_b = 0.0
            best_val_probs = naive_val_probs

            # Inner chronological validation split strictly inside train_rows to tune L2 without leaking val_rows!
            n_tr = len(X_train_std)
            inner_cut = max(6, int(n_tr * 0.78))
            has_inner = (n_tr - inner_cut) >= 4
            X_itr = X_train_std[:inner_cut] if has_inner else X_train_std
            y_itr = y_train[:inner_cut] if has_inner else y_train
            r_itr = r_train[:inner_cut] if has_inner else r_train
            sw_itr = sw_train[:inner_cut] if has_inner else sw_train
            X_iva = X_train_std[inner_cut:] if has_inner else X_val_std
            y_iva = y_train[inner_cut:] if has_inner else y_val
            r_iva = r_train[inner_cut:] if has_inner else r_val

            # Permanent Monotonic Domain Sign Guardrail:
            # Because only pre-selected A+/A setups enter the ledger (truncation/collider bias), enforce
            # non-inverted weights on positive domain predictors at ALL sample sizes (even n_mod >= 150).
            _POSITIVE_DOMAIN_FLOORS = {
                "wf_posterior": 0.0,
                "wf_pf_clipped": 0.0,
                "confluence_norm": 0.0,
                "edge_spread_norm": -0.02,
                "liq_magnet_aligned": -0.02,
                "squeeze_aligned": -0.02,
                "sl_protected": -0.02,
                "regime_trend_chop": -0.02,
                "rs_vs_btc_aligned": -0.01,
                "trapped_oi_aligned": -0.01,
                "spot_perp_aligned": -0.01,
                "multi_ex_aligned": -0.01,
                "candle_physics_5m": -0.01,
            }

            def _apply_sign_guard(w_vec: np.ndarray) -> np.ndarray:
                w_out = w_vec.copy()
                for pos_feat, flr in _POSITIVE_DOMAIN_FLOORS.items():
                    if pos_feat in FEATURE_NAMES:
                        fi = FEATURE_NAMES.index(pos_feat)
                        w_out[fi] = max(flr, float(w_out[fi]))
                # v5.2: Zero missingness-indicator weights so historical missing-OBI epochs never penalize live setups!
                for mf in ("has_full_context", "has_walk_forward", "has_obi"):
                    if mf in FEATURE_NAMES:
                        w_out[FEATURE_NAMES.index(mf)] = 0.0
                return w_out

            def _refit_logistic_intercept(
                X_mat: np.ndarray,
                y_vec: np.ndarray,
                w_vec: np.ndarray,
                sw_vec: np.ndarray,
                b_init: float,
            ) -> float:
                """Re-center logistic intercept after post-hoc monotonic weight clamping so mean predicted prob == weighted mean y."""
                lin = X_mat @ w_vec
                b_cur = float(b_init)
                sw_sum = max(float(np.sum(sw_vec)), 1e-9)
                target_sum = float(np.sum(sw_vec * y_vec))
                for _ in range(8):
                    p_cur = _sigmoid(lin + b_cur)
                    grad = float(np.sum(sw_vec * (p_cur - y_vec)))
                    hess = max(float(np.sum(sw_vec * p_cur * (1.0 - p_cur))), 1e-6)
                    step = np.clip(grad / hess, -1.5, 1.5)
                    b_cur -= float(step)
                    if abs(grad) / sw_sum < 1e-5:
                        break
                return float(np.clip(b_cur, -3.5, 3.5))

            def _refit_ridge_intercept(
                X_mat: np.ndarray,
                r_vec: np.ndarray,
                rw_vec: np.ndarray,
                sw_vec: np.ndarray,
            ) -> float:
                sw_sum = max(float(np.sum(sw_vec)), 1e-9)
                resid = r_vec - (X_mat @ rw_vec)
                return float(np.clip(float(np.sum(sw_vec * resid)) / sw_sum, -1.0, 2.0))

            best_inner_brier = 999.0
            best_l2 = 2.5
            if has_inner:
                for cand_l2 in (0.35, 1.0, 2.5, 6.0, 14.0):
                    w_c, b_c = fit_l2_logistic_irls(X_itr, y_itr, l2_reg=cand_l2, sample_weights=sw_itr)
                    w_c = _apply_sign_guard(w_c)
                    b_c = _refit_logistic_intercept(X_itr, y_itr, w_c, sw_itr, b_c)
                    p_iv = _sigmoid(X_iva @ w_c + b_c)
                    b_iv = float(np.mean((p_iv - y_iva) ** 2))
                    if b_iv < best_inner_brier:
                        best_inner_brier = b_iv
                        best_l2 = cand_l2

            # Evaluate chosen L2 once on strictly held-out val_rows
            best_w, best_b = fit_l2_logistic_irls(X_train_std, y_train, l2_reg=best_l2, sample_weights=sw_train)
            best_w = _apply_sign_guard(best_w)
            best_b = _refit_logistic_intercept(X_train_std, y_train, best_w, sw_train, best_b)
            best_val_probs = _sigmoid(X_val_std @ best_w + best_b)
            best_brier = float(np.mean((best_val_probs - y_val) ** 2))

            best_inner_mae = 999.0
            best_ridge_l2 = 4.0
            if has_inner:
                for cand_rl2 in (1.0, 3.0, 8.0, 18.0):
                    rw_c, rb_c = fit_l2_ridge(X_itr, r_itr, l2_reg=cand_rl2, sample_weights=sw_itr)
                    rw_c = _apply_sign_guard(rw_c)
                    rb_c = _refit_ridge_intercept(X_itr, r_itr, rw_c, sw_itr)
                    pred_iv = np.clip(X_iva @ rw_c + rb_c, -1.2, 2.8)
                    mae_iv = float(np.mean(np.abs(pred_iv - r_iva)))
                    if mae_iv < best_inner_mae:
                        best_inner_mae = mae_iv
                        best_ridge_l2 = cand_rl2

            best_rw, best_rb = fit_l2_ridge(X_train_std, r_train, l2_reg=best_ridge_l2, sample_weights=sw_train)
            best_rw = _apply_sign_guard(best_rw)
            best_rb = _refit_ridge_intercept(X_train_std, r_train, best_rw, sw_train)
            best_val_r = np.clip(X_val_std @ best_rw + best_rb, -1.2, 2.8)
            best_r_mae = float(np.mean(np.abs(best_val_r - r_val)))

            # 5. VALIDATION METRICS BEYOND ACCURACY + BOOTSTRAP 95% CI + CONFUSION MATRIX
            eps = 1e-6
            val_logloss = float(
                -np.mean(
                    y_val * np.log(np.clip(best_val_probs, eps, 1.0 - eps))
                    + (1.0 - y_val) * np.log(np.clip(1.0 - best_val_probs, eps, 1.0 - eps))
                )
            )
            preds_bin = (best_val_probs >= 0.50).astype(int)
            y_val_int = y_val.astype(int)
            tp = int(np.sum((preds_bin == 1) & (y_val_int == 1)))
            fp = int(np.sum((preds_bin == 1) & (y_val_int == 0)))
            tn = int(np.sum((preds_bin == 0) & (y_val_int == 0)))
            fn = int(np.sum((preds_bin == 0) & (y_val_int == 1)))
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = (2.0 * precision * recall / max(precision + recall, 1e-9)) if (precision + recall) > 0 else 0.0
            val_acc = float(np.mean(preds_bin == y_val_int)) * 100.0
            val_r_rmse = float(np.sqrt(np.mean((best_val_r - r_val) ** 2)))

            # Precision @ Top-Half Predicted Confidence on Out-of-Sample Validation
            med_p = float(np.median(best_val_probs))
            top_mask = best_val_probs >= med_p
            top_wr = float(np.mean(y_val[top_mask]) * 100.0) if np.any(top_mask) else val_acc
            top_avg_r = float(np.mean(r_val[top_mask])) if np.any(top_mask) else 0.0
            base_val_wr = float(np.mean(y_val) * 100.0)
            base_val_avg_r = float(np.mean(r_val))

            brier_ci = self._bootstrap_brier_ci(best_val_probs, y_val)

            # 6. STRICT SAFETY PROMOTION GATE (Calibration + Positive Out-of-Sample Ranking & Positive Expectancy!)
            # Never promote a model whose top-half predictions have negative avg R or underperform naive base Brier!
            has_positive_ranking = (top_wr >= base_val_wr) and (top_avg_r >= max(0.0, base_val_avg_r - 0.02))
            promote_linear = bool(
                len(val_rows) >= 6
                and has_positive_ranking
                and best_brier <= naive_brier
                and (
                    best_brier <= (baseline_brier - 0.002)
                    or (best_brier <= (heur_brier - 0.015) and best_brier <= (naive_brier - 0.0015))
                )
            )
            top_r_mask = best_val_r >= float(np.median(best_val_r))
            top_r_avg = float(np.mean(r_val[top_r_mask])) if np.any(top_r_mask) else base_val_avg_r
            promote_ridge = bool(
                len(val_rows) >= 6
                and top_r_avg >= base_val_avg_r
                and best_r_mae <= (baseline_r_mae - 0.01)
            )

            # Refit deployment Empirical-Bayes slice posteriors strictly AFTER out-of-sample validation gate
            self._update_empirical_bayes_slices(samples)

            X_all_raw = np.vstack([features_dict_to_vector(r["features"]) for r in model_samples])
            y_all = np.array([float(r["win"]) for r in model_samples], dtype=np.float64)
            r_all = np.array([float(r["realized_r"]) for r in model_samples], dtype=np.float64)

            # Fit deployment scaler & final regularized weights on rich resolved history AFTER validation gate
            full_mean = np.mean(X_all_raw, axis=0)
            full_std = np.std(X_all_raw, axis=0)
            full_std = np.where(full_std < 1e-4, 1.0, full_std)
            X_all_std = np.clip((X_all_raw - full_mean) / full_std, -4.5, 4.5)

            ages_all = np.arange(n_mod - 1, -1, -1, dtype=np.float64)
            sw_all = np.maximum(0.22, np.power(0.996, ages_all)) * np.where(
                X_all_raw[:, FEATURE_NAMES.index("has_full_context")] > 0.5, 1.35, 0.75
            )
            final_w, final_b = fit_l2_logistic_irls(X_all_std, y_all, l2_reg=best_l2, sample_weights=sw_all)
            final_rw, final_rb = fit_l2_ridge(X_all_std, r_all, l2_reg=best_ridge_l2, sample_weights=sw_all)
            final_w = _apply_sign_guard(final_w)
            final_b = _refit_logistic_intercept(X_all_std, y_all, final_w, sw_all, final_b)
            final_rw = _apply_sign_guard(final_rw)
            final_rb = _refit_ridge_intercept(X_all_std, r_all, final_rw, sw_all)

            self.scaler_mean = full_mean
            self.scaler_std = full_std
            self.log_weights = final_w
            self.log_intercept = final_b
            self.ridge_weights = final_rw
            self.ridge_intercept = final_rb
            self.best_l2_logistic = best_l2
            self.best_l2_ridge = best_ridge_l2
            self.promoted_linear = promote_linear
            self.promoted_ridge = promote_ridge
            self.model_version += 1
            self.last_trained_ms = now_ms

            # Interpretability: standardized coefficient magnitude + direction
            importances = sorted(
                [
                    {
                        "feature": fname,
                        "label": FEATURE_LABELS.get(fname, fname),
                        "log_odds_weight": round(float(final_w[i]), 4),
                        "expected_r_weight": round(float(final_rw[i]), 4),
                        "abs_impact": round(abs(float(final_w[i])) + 0.5 * abs(float(final_rw[i])), 4),
                    }
                    for i, fname in enumerate(FEATURE_NAMES)
                ],
                key=lambda d: d["abs_impact"],
                reverse=True,
            )

            source_counts: Dict[str, int] = {}
            for s in samples:
                src = str(s.get("source", "UNKNOWN"))
                source_counts[src] = source_counts.get(src, 0) + 1

            self.metrics = {
                "status": "ACTIVE_CALIBRATED" if promote_linear else "EB_SLICE_GUARDED",
                "total_samples": n_total,
                "rich_context_samples": len(rich_samples),
                "train_samples": len(train_rows),
                "val_samples": len(val_rows),
                "source_breakdown": source_counts,
                "overall_win_rate_pct": round(float(np.mean(y_all)) * 100.0, 1),
                "overall_avg_r": round(float(np.mean(r_all)), 3),
                "val_brier_score": round(best_brier, 4),
                "val_brier_95ci": brier_ci,
                "naive_baseline_brier": round(naive_brier, 4),
                "heuristic_baseline_brier": round(heur_brier, 4),
                "brier_lift_vs_baseline": round(baseline_brier - best_brier, 4),
                "val_log_loss": round(val_logloss, 4),
                "val_accuracy_pct": round(val_acc, 1),
                "val_f1_score": round(f1, 3),
                "val_top_half_win_rate_pct": round(top_wr, 1),
                "val_top_half_avg_r": round(top_avg_r, 3),
                "val_expected_r_mae": round(best_r_mae, 4),
                "val_expected_r_rmse": round(val_r_rmse, 4),
                "baseline_expected_r_mae": round(baseline_r_mae, 4),
                "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
                "feature_importances": importances[:8],
            }
            self._save_model_state()
            return self.get_status_payload()

    @staticmethod
    def _bootstrap_brier_ci(probs: np.ndarray, y: np.ndarray, n_boot: int = 200) -> List[float]:
        n = len(y)
        if n < 4:
            b = float(np.mean((probs - y) ** 2))
            return [round(b, 4), round(b, 4)]
        rng = np.random.default_rng(42)
        idx = rng.integers(0, n, size=(n_boot, n))
        sq_err = (probs - y) ** 2
        boot_means = np.mean(sq_err[idx], axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    def _update_empirical_bayes_slices(self, ordered_samples: List[Dict[str, Any]]) -> None:
        """
        Compute recency-decayed Beta-Binomial win-rate posteriors and shrunk Expected-R per:
        - `symbol` (prior strength = 6.0 virtual trades at 53% WR, +0.12R)
        - `archetype` (prior strength = 7.0 virtual trades at 54% WR, +0.15R)
        - `timeframe_side` (prior strength = 10.0 virtual trades at 53% WR, +0.12R)
        Quarantines repeat-losing coins/archetypes automatically.
        """
        sym_acc: Dict[str, Dict[str, float]] = {}
        arch_acc: Dict[str, Dict[str, float]] = {}
        tfs_acc: Dict[str, Dict[str, float]] = {}

        # Iterate newest -> oldest so recency decay `0.965 ** local_age` is strictly PER-SYMBOL / PER-ARCHETYPE!
        # (Fixes global-age amnesia where active trading on other coins washed out repeat losers' quarantine!)
        for s in reversed(ordered_samples):
            src = str(s.get("source", ""))
            win = float(s.get("win", 0))
            r_val = float(s.get("realized_r", 0.0))
            sym = normalize_symbol(s.get("symbol", ""))
            arch = str(s.get("archetype", "UNKNOWN"))
            tfs = f"{s.get('timeframe', '5m')}_{s.get('side', 'LONG')}"

            for table, key in ((sym_acc, sym), (arch_acc, arch), (tfs_acc, tfs)):
                if not key:
                    continue
                if src == "AGENT_8090":
                    continue
                if src == "AUTO_BOT" and table is arch_acc:
                    continue
                st = table.setdefault(
                    key,
                    {"raw_n": 0.0, "eff_n": 0.0, "eff_w": 0.0, "eff_r": 0.0, "raw_wins": 0.0, "cum_r": 0.0, "last_ms": 0.0},
                )
                local_age = int(st["raw_n"])
                w = (0.965 ** local_age) * (0.45 if src == "AUTO_BOT" else 1.0)
                st["raw_n"] += 1.0
                st["raw_wins"] += win
                st["cum_r"] += r_val
                st["eff_n"] += w
                st["eff_w"] += w * win
                st["eff_r"] += w * r_val
                st["last_ms"] = max(st["last_ms"], float(s.get("resolved_ms", 0) or 0))

        ref_now_ms = int(time.time() * 1000)
        max_sample_ms = max((int(s.get("resolved_ms", 0) or 0) for s in ordered_samples), default=0)
        # Apply wall-clock quarantine expiry only on live clocks (never break historical/synthetic test timestamps)
        live_clock_active = max_sample_ms > 0 and 0 <= (ref_now_ms - max_sample_ms) < (14 * 86_400_000)

        def _finalize(acc: Dict[str, Dict[str, float]], prior_n: float, prior_p: float, prior_r: float) -> Dict[str, Dict[str, Any]]:
            out: Dict[str, Dict[str, Any]] = {}
            for k, v in acc.items():
                post_p = (prior_n * prior_p + v["eff_w"]) / (prior_n + v["eff_n"])
                post_r = (prior_n * prior_r + v["eff_r"]) / (prior_n + v["eff_n"])
                raw_n = int(v["raw_n"])
                raw_w = int(v["raw_wins"])
                out[k] = {
                    "trades": raw_n,
                    "wins": raw_w,
                    "losses": raw_n - raw_w,
                    "raw_win_rate_pct": round((raw_w / max(raw_n, 1)) * 100.0, 1),
                    "posterior_win_prob": round(float(post_p), 4),
                    "posterior_expected_r": round(float(post_r), 3),
                    "cumulative_r": round(float(v["cum_r"]), 2),
                    "last_resolved_ms": int(v.get("last_ms", 0)),
                }
            return out

        self.symbol_posteriors = _finalize(sym_acc, prior_n=6.0, prior_p=0.53, prior_r=0.12)
        self.archetype_posteriors = _finalize(arch_acc, prior_n=7.0, prior_p=0.54, prior_r=0.15)
        self.tf_side_posteriors = _finalize(tfs_acc, prior_n=10.0, prior_p=0.53, prior_r=0.12)

        # Auto-quarantine repeat-loser symbols & archetypes with 48h/72h wall-clock cooldown recovery (no permanent ban deadlock!)
        sym_cooldown_ms = 48 * 3600 * 1000
        arch_cooldown_ms = 72 * 3600 * 1000
        major_guard = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"}
        q_syms: Dict[str, str] = {}
        q_sym_until: Dict[str, int] = {}
        for sym, st in self.symbol_posteriors.items():
            if live_clock_active and st["last_resolved_ms"] > 0 and (ref_now_ms - st["last_resolved_ms"]) >= sym_cooldown_ms:
                continue
            min_tr = 8 if sym in major_guard else 4
            max_wr = 28.0 if sym in major_guard else 35.0
            if (
                st["trades"] >= min_tr
                and st["raw_win_rate_pct"] <= max_wr
                and st["posterior_win_prob"] <= 0.455
                and st["cumulative_r"] <= -2.0
            ) or (st["trades"] >= 12 and st["raw_win_rate_pct"] <= 38.0 and st["cumulative_r"] <= -5.0):
                q_syms[sym] = f"{st['wins']}W-{st['losses']}L ({st['cumulative_r']:+.2f}R)"
                if live_clock_active and st["last_resolved_ms"] > 0:
                    q_sym_until[sym] = int(st["last_resolved_ms"]) + sym_cooldown_ms
        self.quarantined_symbols = q_syms
        self._sym_quarantine_until_ms = q_sym_until

        q_archs: Dict[str, str] = {}
        q_arch_until: Dict[str, int] = {}
        for arch, st in self.archetype_posteriors.items():
            if arch in ("BOT_SCALP_EXEC", "SCALP_SCRAPER_EXEC"):
                continue
            if live_clock_active and st["last_resolved_ms"] > 0 and (ref_now_ms - st["last_resolved_ms"]) >= arch_cooldown_ms:
                continue
            if (
                st["trades"] >= 6
                and st["raw_win_rate_pct"] <= 33.0
                and st["posterior_win_prob"] <= 0.46
                and st["cumulative_r"] <= -2.50
            ) or (
                st["trades"] >= 15
                and st["raw_win_rate_pct"] <= 38.0
                and st["posterior_expected_r"] <= -0.04
                and st["cumulative_r"] <= -8.0
            ):
                q_archs[arch] = f"{st['wins']}W-{st['losses']}L ({st['cumulative_r']:+.2f}R)"
                if live_clock_active and st["last_resolved_ms"] > 0:
                    q_arch_until[arch] = int(st["last_resolved_ms"]) + arch_cooldown_ms
        self.quarantined_archetypes = q_archs
        self._arch_quarantine_until_ms = q_arch_until

    # ------------------------------------------------------------------
    # 4. Live Setup Scoring & Calibration Feedback Loop
    # ------------------------------------------------------------------
    def score_setup(
        self,
        *,
        symbol: str,
        side: str,
        timeframe: str,
        heuristic_prob: float,
        heuristic_expected_r: float,
        archetype: str = "AUTO",
        confluence_score: Optional[float] = None,
        counter_score: Optional[float] = None,
        rr_ratio: Optional[float] = None,
        entry_distance_atr: Optional[float] = None,
        wf_stats: Optional[Dict[str, Any]] = None,
        liquidity_context: Optional[Dict[str, Any]] = None,
        funding_rate_pct: Optional[float] = None,
        obi: Optional[float] = None,
        squeeze_intel: Optional[Dict[str, Any]] = None,
        alpha_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fuse structural heuristic probability + Expected-R with:
        1) Trained L2 Logistic & Ridge models (standardized using saved scaler), and
        2) Empirical-Bayes symbol, archetype & timeframe+side posteriors.
        Returns calibrated `win_prob`, `expected_r`, `quarantined` flag, and entry `features`.
        """
        feats = extract_causal_features(
            side=side,
            timeframe=timeframe,
            confluence_score=confluence_score,
            counter_score=counter_score,
            rr_ratio=rr_ratio,
            entry_distance_atr=entry_distance_atr,
            wf_stats=wf_stats,
            liquidity_context=liquidity_context,
            funding_rate_pct=funding_rate_pct,
            obi=obi,
            squeeze_intel=squeeze_intel,
            alpha_context=alpha_context,
        )
        sym = normalize_symbol(symbol)
        side_u = str(side or "LONG").upper()
        tfs_key = f"{timeframe}_{side_u}"

        with self._lock:
            n_samples = len(self.samples_by_id)
            h_p = float(np.clip(heuristic_prob, 0.25, 0.90))
            h_r = float(heuristic_expected_r)

            # Empirical-Bayes centered slice shifts relative to empirical base win rate (~0.48-0.53 on 2.0R+ setups)
            # Fixes scale-mismatch bug where averaging h_p (~0.70) directly with raw 2.2R base win rates (~0.47-0.51)
            # penalized profitable experienced Majors/archetypes (+22.7R FVG, +37.0R 5m_SHORT, +17.0R SOL) vs 0-history micro-caps!
            overall_wr = float(self.metrics.get("overall_win_rate_pct", 51.0) or 51.0) / 100.0
            eb_base_p = float(np.clip(overall_wr, 0.47, 0.53)) if n_samples >= 25 else 0.53
            now_eb_ms = int(time.time() * 1000)

            sym_st = self.symbol_posteriors.get(sym)
            arch_st = self.archetype_posteriors.get(archetype)
            tfs_st = self.tf_side_posteriors.get(tfs_key)

            def _centered_slice_shift(st: Optional[Dict[str, Any]], *, decay_stale_hours: float = 0.0) -> float:
                if not st:
                    return 0.0
                post_p = float(st.get("posterior_win_prob", eb_base_p))
                cum_r = float(st.get("cumulative_r", 0.0) or 0.0)
                exp_r_sl = float(st.get("posterior_expected_r", 0.0) or 0.0)
                shift = post_p - eb_base_p
                # Never penalize a slice that is net R-profitable in live execution!
                if cum_r >= 1.50 and exp_r_sl >= -0.02 and shift < 0.0:
                    shift = 0.0
                elif cum_r >= 0.50 and shift < -0.015:
                    shift = -0.015
                # Wall-clock recovery for older non-quarantined symbol slumps so Majors never freeze in week-long purgatory
                if decay_stale_hours > 0.0 and shift < 0.0:
                    last_ms = int(st.get("last_resolved_ms", 0) or 0)
                    if last_ms > 0 and now_eb_ms > last_ms + int(36 * 3600 * 1000):
                        stale_hrs = (now_eb_ms - last_ms) / 3_600_000.0
                        shift *= float(0.5 ** (stale_hrs / decay_stale_hours))
                return float(np.clip(shift, -0.18, 0.16))

            shift_terms = [0.0]
            shift_weights = [1.0]
            if sym_st and sym_st["trades"] >= 2:
                shift_terms.append(_centered_slice_shift(sym_st, decay_stale_hours=48.0))
                shift_weights.append(min(0.65, sym_st["trades"] * 0.14))
            if arch_st and arch_st["trades"] >= 3:
                shift_terms.append(_centered_slice_shift(arch_st))
                shift_weights.append(min(0.55, arch_st["trades"] * 0.10))
            if tfs_st and tfs_st["trades"] >= 6:
                shift_terms.append(_centered_slice_shift(tfs_st))
                shift_weights.append(0.35)

            eb_prob = float(np.clip(h_p + float(np.average(shift_terms, weights=shift_weights)), 0.25, 0.90))

            # Linear ML model prediction
            x_vec = features_dict_to_vector(feats)
            x_std = np.clip((x_vec - self.scaler_mean) / np.where(self.scaler_std < 1e-4, 1.0, self.scaler_std), -4.5, 4.5)
            ml_raw_prob = float(_sigmoid(np.array([float(x_std @ self.log_weights + self.log_intercept)]))[0])
            ml_raw_r = float(np.clip(x_std @ self.ridge_weights + self.ridge_intercept, -1.0, 2.8))

            # Authority blend grows smoothly with verified rich-context sample count
            n_rich = int(self.metrics.get("rich_context_samples", n_samples) or n_samples)
            eff_count = max(n_rich, int(n_samples * 0.20))
            authority = min(0.48, eff_count / (eff_count + 28.0)) if eff_count >= 8 else 0.0
            model_base_p = (
                float(_sigmoid(np.array([float(self.log_intercept)]))[0])
                if self.promoted_linear
                else eb_base_p
            )
            ml_edge_vs_base = ml_raw_prob - model_base_p
            ml_centered_p = float(np.clip(h_p + ml_edge_vs_base, 0.25, 0.90))
            if self.promoted_linear and eff_count >= 14:
                model_component_p = 0.55 * eb_prob + 0.45 * ml_centered_p
            else:
                model_component_p = eb_prob

            if getattr(self, "promoted_ridge", False) and eff_count >= 14:
                cal_r = (1.0 - authority * 0.75) * h_r + (authority * 0.75) * (0.55 * ml_raw_r + 0.45 * h_r)
            else:
                cal_r = h_r

            cal_p = (1.0 - authority) * h_p + authority * model_component_p

            # Apply explicit penalty if coin or archetype is in active learned quarantine (live wall-clock expiry check!)
            now_chk_ms = int(time.time() * 1000)
            sym_until = getattr(self, "_sym_quarantine_until_ms", {}).get(sym)
            arch_until = getattr(self, "_arch_quarantine_until_ms", {}).get(archetype)
            sym_q_active = sym in self.quarantined_symbols and (sym_until is None or now_chk_ms < sym_until)
            arch_q_active = archetype in self.quarantined_archetypes and (arch_until is None or now_chk_ms < arch_until)

            quarantined = False
            quarantine_reason = ""
            if sym_q_active:
                quarantined = True
                quarantine_reason = f"Symbol {sym} quarantined ({self.quarantined_symbols[sym]})"
                cal_p -= 0.075
                cal_r -= 0.28
            elif arch_q_active:
                quarantined = True
                quarantine_reason = f"Archetype quarantined ({self.quarantined_archetypes[archetype]})"
                cal_p -= 0.06
                cal_r -= 0.22
            elif sym_st and sym_st["trades"] >= 3 and sym_st["posterior_win_prob"] >= 0.61 and sym_st["cumulative_r"] >= 0.8:
                # Modest Bayesian boost for coins with proven live execution alpha
                cal_p += 0.025
                cal_r += 0.08

            cal_p = float(np.clip(cal_p, 0.28, 0.89))
            cal_r = round(float(np.clip(cal_r, -0.80, 3.20)), 2)

            return {
                "calibrated_win_prob": round(cal_p, 4),
                "calibrated_win_prob_pct": round(cal_p * 100.0, 1),
                "calibrated_expected_r": cal_r,
                "ml_raw_prob_pct": round(ml_raw_prob * 100.0, 1),
                "ml_centered_prob_pct": round(ml_centered_p * 100.0, 1),
                "ml_edge_vs_base_pct": round(ml_edge_vs_base * 100.0, 1),
                "eb_slice_prob_pct": round(eb_prob * 100.0, 1),
                "prob_delta_pct": round((cal_p - h_p) * 100.0, 1),
                "authority_weight": round(authority, 3),
                "quarantined": quarantined,
                "quarantine_reason": quarantine_reason,
                "symbol_history": sym_st,
                "model_version": self.model_version,
                "features": feats,
            }

    def get_status_payload(self) -> Dict[str, Any]:
        with self._lock:
            top_syms = sorted(
                [
                    {"symbol": k, **v}
                    for k, v in self.symbol_posteriors.items()
                    if v["trades"] >= 2
                ],
                key=lambda x: (x["posterior_win_prob"], x["cumulative_r"]),
                reverse=True,
            )
            top_archs = sorted(
                [
                    {"archetype": k, **v}
                    for k, v in self.archetype_posteriors.items()
                    if v["trades"] >= 2
                ],
                key=lambda x: (x["posterior_win_prob"], x["cumulative_r"]),
                reverse=True,
            )
            return {
                "model_version": self.model_version,
                "last_trained_ms": self.last_trained_ms,
                "promoted_linear": self.promoted_linear,
                "promoted_ridge": self.promoted_ridge,
                "best_l2_logistic": self.best_l2_logistic,
                "best_l2_ridge": self.best_l2_ridge,
                "total_samples": len(self.samples_by_id),
                "quarantined_symbols": self.quarantined_symbols,
                "quarantined_archetypes": self.quarantined_archetypes,
                "top_symbols": top_syms[:6],
                "worst_symbols": list(reversed(top_syms[-6:])) if len(top_syms) > 1 else [],
                "archetype_leaderboard": top_archs[:8],
                "tf_side_slices": self.tf_side_posteriors,
                "schema_diagnostics": dict(self.schema_diagnostics),
                "metrics": dict(self.metrics),
            }


_GLOBAL_LEARNER: Optional[OnlineTradingModelLearner] = None
_GLOBAL_LOCK = threading.Lock()


def get_online_learner() -> OnlineTradingModelLearner:
    global _GLOBAL_LEARNER
    if _GLOBAL_LEARNER is None:
        with _GLOBAL_LOCK:
            if _GLOBAL_LEARNER is None:
                _GLOBAL_LEARNER = OnlineTradingModelLearner(auto_bootstrap=True)
    return _GLOBAL_LEARNER
