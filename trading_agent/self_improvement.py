"""Nightly Self-Improvement Loop: Fill & Miss Audit, Brier Score Calibration, Versioned Policy & Rollback."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from trading_agent.schemas import PolicyConfig


@dataclass(frozen=True)
class NightlyReviewReport:
    reviewed_at_utc: str
    records_count: int
    fills_count: int
    misses_count: int
    brier_score: float
    calibration_gap: float
    current_version: int
    proposed_policy: PolicyConfig
    regression_passed: bool
    walk_forward_passed: bool
    staged_policy_path: Optional[str]
    notes: list[str]


def compute_brier_and_calibration(records: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """
    Compute Brier Score = mean((p_pred - outcome)^2) and signed calibration gap mean(p_pred - outcome)
    across BOTH executed fills AND skipped/missed opportunities (`realized_outcome` in {0.0, 1.0}).
    """
    valid: list[tuple[float, float]] = []
    for r in records:
        if "predicted_prob" in r and "realized_outcome" in r and r["realized_outcome"] is not None:
            p = max(0.0, min(1.0, float(r["predicted_prob"])))
            y = 1.0 if float(r["realized_outcome"]) >= 0.5 else 0.0
            valid.append((p, y))
    if not valid:
        return 0.25, 0.0
    brier = sum((p - y) ** 2 for p, y in valid) / len(valid)
    cal_gap = sum((p - y) for p, y in valid) / len(valid)
    return round(brier, 5), round(cal_gap, 5)


class PolicyRegistry:
    """Versioned policy store with monotonic version allocation, staging gate, and instant rollback."""

    def __init__(self, policy_dir: Path) -> None:
        self.policy_dir = policy_dir
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        self.active_pointer = self.policy_dir / "active_paper_policy.json"

    def _version_path(self, version: int) -> Path:
        return self.policy_dir / f"policy_v{version:03d}.json"

    def next_monotonic_version(self) -> int:
        existing = [1]
        for p in self.policy_dir.glob("policy_v*.json"):
            stem_num = p.stem.replace("policy_v", "")
            if stem_num.isdigit():
                existing.append(int(stem_num))
        return max(existing) + 1

    def load_active(self) -> PolicyConfig:
        if self.active_pointer.exists():
            data = json.loads(self.active_pointer.read_text(encoding="utf-8"))
            return PolicyConfig.model_validate(data)
        default = PolicyConfig(version=1, status="active_paper")
        self.save_version(default, activate_for_paper=True)
        return default

    def save_version(self, policy: PolicyConfig, *, activate_for_paper: bool = False) -> Path:
        if policy.status == "approved_live":
            raise PermissionError("Cannot auto-promote policy to approved_live without human sign-off.")
        v_path = self._version_path(policy.version)
        v_path.write_text(policy.model_dump_json(indent=2), encoding="utf-8")
        if activate_for_paper:
            active_copy = policy.model_copy(update={"status": "active_paper"})
            v_path.write_text(active_copy.model_dump_json(indent=2), encoding="utf-8")
            self.active_pointer.write_text(active_copy.model_dump_json(indent=2), encoding="utf-8")
        return v_path

    def rollback_to_parent(self) -> PolicyConfig:
        cur = self.load_active()
        if cur.parent_version is None:
            return cur
        parent_path = self._version_path(cur.parent_version)
        if not parent_path.exists():
            raise FileNotFoundError(f"Parent policy v{cur.parent_version:03d} missing")
        parent = PolicyConfig.model_validate_json(parent_path.read_text(encoding="utf-8"))
        restored = parent.model_copy(update={"status": "active_paper"})
        self.active_pointer.write_text(restored.model_dump_json(indent=2), encoding="utf-8")
        return restored


def run_nightly_self_improvement(
    *,
    journal_path: Path,
    registry: PolicyRegistry,
    walk_forward_passed: bool = True,
) -> NightlyReviewReport:
    """
    Read every fill and miss in `journal.jsonl`, compute Brier calibration, propose bounded adjustments,
    verify invariant safety regressions, and stage a monotonic versioned policy (never auto-live).
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    if journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    fills = [r for r in records if r.get("event_type") == "fill"]
    misses = [r for r in records if r.get("event_type") == "miss"]
    resolved = [r for r in records if r.get("realized_outcome") is not None]
    brier, cal_gap = compute_brier_and_calibration(resolved)

    current = registry.load_active()
    next_ver = max(current.version + 1, registry.next_monotonic_version())
    notes: list[str] = []
    new_conf = current.min_direction_confidence
    new_kelly = current.kelly_fraction_cap
    new_qual = current.min_setup_quality

    if len(resolved) < 8:
        notes.append(f"Resolved sample size small ({len(resolved)} events); retaining baseline thresholds.")
    else:
        if cal_gap > 0.06 or brier > 0.22:
            new_conf = min(0.90, round(current.min_direction_confidence + 0.02, 3))
            new_kelly = max(0.10, round(current.kelly_fraction_cap - 0.03, 3))
            notes.append(
                f"Overconfidence detected (Brier={brier:.4f}, gap={cal_gap:+.3f}): tightened min_direction_confidence -> {new_conf}, kelly_fraction_cap -> {new_kelly}."
            )
        elif brier <= 0.16 and cal_gap < -0.04 and len(misses) > len(fills):
            new_conf = max(0.80, round(current.min_direction_confidence - 0.01, 3))
            new_kelly = min(0.25, round(current.kelly_fraction_cap + 0.02, 3))
            notes.append(
                f"Underconfident calibration (Brier={brier:.4f}, gap={cal_gap:+.3f}): adjusted min_direction_confidence -> {new_conf}, kelly_fraction_cap -> {new_kelly}."
            )
        else:
            notes.append(f"Calibration healthy (Brier={brier:.4f}, gap={cal_gap:+.3f}); thresholds unchanged.")

    proposed = current.model_copy(
        update={
            "version": next_ver,
            "parent_version": current.version,
            "status": "staged",
            "min_direction_confidence": new_conf,
            "kelly_fraction_cap": new_kelly,
            "min_setup_quality": new_qual,
        }
    )

    regression_passed = (
        proposed.max_risk_per_trade_pct <= 0.02
        and proposed.max_daily_loss_pct <= 0.05
        and proposed.max_open_positions <= 3
        and proposed.max_leverage <= 2.0
        and proposed.kill_switch_drawdown_pct <= 0.15
        and proposed.kelly_fraction_cap <= 0.25
        and proposed.min_setup_quality >= 2
        and proposed.min_direction_confidence >= 0.80
        and proposed.status != "approved_live"
    )

    staged_path: Optional[str] = None
    if regression_passed and walk_forward_passed:
        changed = (
            proposed.min_direction_confidence != current.min_direction_confidence
            or proposed.kelly_fraction_cap != current.kelly_fraction_cap
        )
        p = registry.save_version(proposed, activate_for_paper=changed)
        staged_path = str(p)
        notes.append(f"Saved versioned policy v{proposed.version:03d} (paper_activated={changed}, live_promoted=False).")
    else:
        notes.append("Candidate policy rejected by regression/walk-forward gate; active policy untouched.")

    return NightlyReviewReport(
        reviewed_at_utc=now_iso,
        records_count=len(records),
        fills_count=len(fills),
        misses_count=len(misses),
        brier_score=brier,
        calibration_gap=cal_gap,
        current_version=current.version,
        proposed_policy=proposed,
        regression_passed=regression_passed,
        walk_forward_passed=walk_forward_passed,
        staged_policy_path=staged_path,
        notes=notes,
    )
