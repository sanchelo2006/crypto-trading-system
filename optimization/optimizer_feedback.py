"""
Search gradient: what changed, and what it did to the score.

WHY
---
`rejected_changes` used to list every non-acceptable iteration. On a hostile
coin nothing is acceptable, so the list contained the BEST candidate too and
told the model "do not repeat" the only change that worked. It also carried
generic texts ("Local mutation of numeric parameters.") and never showed the
SIZE of the effect, so the model could not learn a direction.

The gradient fixes all three:
  * every row shows the change, the knobs it touched and the score delta;
  * `failed_changes` holds only changes that actually LOWERED the score;
  * `successful_changes` holds the ones that produced a NEW BEST, so the model
    continues in the working direction instead of guessing.

`record` (new best by score) is used instead of `acceptable`: acceptance is a
deployment gate, not a measure of whether a change helped the search.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from optimization.optimizer_diff import spec_diff

NOISE_BAND = 0.5          # score delta below this is treated as noise
MAX_GRADIENT_ROWS = 8
MAX_CHANGE_LIST = 3
GENERIC_LOCAL = "local mutation of numeric parameters."


def _fmt_row(row: Dict) -> str:
    return (
        f"[{row['iter']}] {row['changes']} "
        f"(score {row['delta_prev']:+.2f}, knobs: {row['knobs_count']})"
    )


def build_search_gradient(
    history: List[Dict],
    *,
    anchor_label=None,
    anchor_score: Optional[float] = None,
    limit: int = MAX_GRADIENT_ROWS,
    noise_band: float = NOISE_BAND,
) -> List[Dict]:
    """
    Experiment log measured against each row's PARENT — the spec the change
    was actually applied to.

    Both the knob list and the score delta must use the parent. Diffing
    against the previous chronological row is wrong after every rollback:
    the next candidate is derived from the anchor, so the diff also contains
    the UNDO of the rejected change, and the delta contains the recovery from
    it. On SOLUSDT a 2-knob edit was reported as 7 knobs with +33.94, and the
    model learned a direction that never existed.

    `delta_prev` is therefore the delta versus the previous version OF THIS
    LINEAGE, not versus the previous log line. `record` stays chronological:
    "new best so far" is inherently a running maximum.

    `parent_iteration` is written by the optimizer. When it is absent the row
    falls back to the previous row, which IS the parent whenever no rollback
    happened.
    """
    rows: List[Dict] = []
    best_score = None

    by_label = {
        h.get("iteration"): h
        for h in (history or [])
        if h.get("iteration") is not None
    }

    prev = None
    for h in history or []:
        score = float(h.get("selection_score", 0.0) or 0.0)
        spec = h.get("spec")

        parent = by_label.get(h.get("parent_iteration"))
        if parent is None:
            parent = prev

        knobs: List[str] = []
        parent_spec = parent.get("spec") if parent is not None else None
        if isinstance(parent_spec, dict) and isinstance(spec, dict):
            try:
                knobs = spec_diff(parent_spec, spec).names()
            except Exception:
                knobs = []

        changes = (h.get("changes_summary") or "").strip()
        if changes.lower() == GENERIC_LOCAL and knobs:
            changes = "local: " + ", ".join(knobs[:6])

        is_baseline = parent is None
        parent_score = (
            float(parent.get("selection_score", 0.0) or 0.0)
            if parent is not None else 0.0
        )
        delta_prev = 0.0 if is_baseline else round(score - parent_score, 4)

        if delta_prev > noise_band:
            verdict = "improved"
        elif delta_prev < -noise_band:
            verdict = "worse"
        else:
            verdict = "noise"

        record = best_score is None or score > best_score
        if record:
            best_score = score

        rows.append({
            "iter": h.get("iteration"),
            "changes": changes or "n/a",
            "knobs": knobs[:6],
            "knobs_count": len(knobs),
            "score": round(score, 4),
            "delta_prev": delta_prev,
            "test_exp": h.get("test_expectancy_pct", 0),
            "test_pf": h.get("test_profit_factor", 0),
            "test_trades": h.get("test_trades", 0),
            "accepted": bool(h.get("acceptable", False)),
            "verdict": verdict,
            "record": bool(record),
            "is_baseline": bool(is_baseline),
        })

        prev = h

    if anchor_score is None:
        anchor_score = best_score if best_score is not None else 0.0
    for r in rows:
        r["delta_anchor"] = round(r["score"] - float(anchor_score), 4)

    return rows[-limit:]


def change_lists(
    gradient: List[Dict],
    *,
    anchor_label=None,
    limit: int = MAX_CHANGE_LIST,
) -> Tuple[List[str], List[str]]:
    """
    Returns (successful_changes, failed_changes), newest first.

    successful = changes that produced a NEW BEST by score (baseline excluded).
    failed     = changes that lowered the score; the anchor is NEVER included,
                 which is the regression this module exists to prevent.
    """
    successful = [
        _fmt_row(r) for r in gradient
        if r.get("record") and not r.get("is_baseline")
    ]
    failed = [
        _fmt_row(r) for r in gradient
        if r.get("verdict") == "worse"
        and not r.get("record")
        and r.get("iter") != anchor_label
    ]
    return list(reversed(successful))[:limit], list(reversed(failed))[:limit]