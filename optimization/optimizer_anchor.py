"""
Elite hill-climbing anchor for the optimization search.

PROBLEM
-------
The old rollback used `best`, which is updated ONLY for candidates that pass
the acceptance gate. When no candidate passes (the usual case on a hostile
coin), best stays None, the rollback never fires, and every AI iteration
starts from the LAST spec - which may be far worse than everything found
before. The search then drifts downhill: iteration 3 worse than 2, 4 worse
than 3.

SOLUTION
--------
Separate two concerns:
  * anchor - the best candidate BY SCORE, regardless of acceptance. It is
    the base for the next iteration. Its score never decreases.
  * best   - the best ACCEPTABLE candidate. Only this one can be saved.

The anchor gives a ratchet: a small drop is tolerated (search noise), a real
degradation rolls the base back to the anchor and tells the model exactly
what it broke.

NOTE ON METHODOLOGY
-------------------
This does NOT make TEST monotonically improve - that is impossible without
leaking TEST into the selection. It makes the SEARCH BASE monotone, which
is what actually prevents downhill drift.
"""
from __future__ import annotations

from typing import Dict, List, Optional

# A drop smaller than this is treated as noise and does not trigger rollback.
ANCHOR_MIN_ABS_DROP = 0.5
ANCHOR_REL_DROP = 0.02


class SearchAnchor:
    """Holds the best-by-score candidate and decides when to roll back."""

    def __init__(
        self,
        min_abs_drop: float = ANCHOR_MIN_ABS_DROP,
        rel_drop: float = ANCHOR_REL_DROP,
    ):
        self.min_abs_drop = float(min_abs_drop)
        self.rel_drop = float(rel_drop)
        self.payload: Optional[Dict] = None
        self.offers: List[Dict] = []

    @property
    def score(self) -> float:
        if self.payload is None:
            return 0.0
        return float(self.payload.get("selection_score", 0.0) or 0.0)

    @property
    def label(self):
        return None if self.payload is None else self.payload.get("iteration")

    @property
    def rank(self) -> tuple:
        """
        (has_sample, score) — feasibility first, then the objective.

        With almost no trades the return, drawdown and gap penalties all
        vanish, so "do nothing" scores higher than any honest losing spec.
        On SOLUSDT a 7-trade candidate (-3.65) displaced an 81-trade anchor
        (-49.38), and the search then mutated the empty spec for two
        iterations. A measurable sample is a hard constraint, not a bonus.
        """
        if self.payload is None:
            return (False, 0.0)
        return (bool(self.payload.get("has_sample", False)), self.score)

    def offer(self, payload: Dict) -> bool:
        """
        Offers a candidate as the new anchor.
        Acceptance is deliberately NOT considered: the anchor drives the
        search, the gate drives deployment. Feasibility IS considered.
        Returns True when the anchor was replaced.
        """
        score = float(payload.get("selection_score", 0.0) or 0.0)
        candidate_rank = (bool(payload.get("has_sample", False)), score)
        improved = self.payload is None or candidate_rank > self.rank
        self.offers.append({
            "iteration": payload.get("iteration"),
            "score": round(score, 4),
            "delta_vs_anchor": round(score - self.score, 4) if self.payload else 0.0,
            "became_anchor": improved,
        })
        if improved:
            self.payload = payload
        return improved

    def drop_tolerance(self) -> float:
        return max(self.min_abs_drop, abs(self.score) * self.rel_drop)

    def should_rollback(
        self, current_score: float, current_has_sample: Optional[bool] = None
    ) -> bool:
        """
        `current_has_sample=None` means the caller did not declare feasibility:
        the comparison then falls back to the score alone, exactly as before
        the tier existed. "Unknown" must not be conflated with "infeasible" —
        doing so flipped every legacy comparison.
        """
        if self.payload is None:
            return False
        if current_has_sample is not None:
            anchor_has_sample = self.rank[0]
            if anchor_has_sample != current_has_sample:
                # Roll back only TOWARD the feasible side, never away from it.
                return anchor_has_sample
        return float(current_score) < self.score - self.drop_tolerance()

    def verdict(
        self,
        *,
        current_label,
        current_score: float,
        changes: str = "",
        rolled_back: bool = False,
        current_has_sample: Optional[bool] = None,
    ) -> Dict:
        """
        Machine-readable feedback for the model about its LAST iteration.
        Without this the model sees only numbers and cannot tell that its
        change was harmful.
        """
        current_score = float(current_score or 0.0)
        delta = round(current_score - self.score, 4)
        # Feasibility is optional metadata: when the caller does not declare
        # it, rank by score alone (the pre-tier behaviour).
        if current_has_sample is None:
            improved = current_score > self.score
        else:
            improved = (current_has_sample, current_score) > self.rank
        out = {
            "previous_iteration": current_label,
            "previous_score": round(current_score, 4),
            "previous_changes": changes or "",
            "anchor_iteration": self.label,
            "anchor_score": round(self.score, 4),
            "delta_vs_anchor": delta,
            "improved": improved,
            "rolled_back": bool(rolled_back),
        }
        if self.payload is None:
            out["instruction"] = "No anchor yet - establish a measurable baseline."
        elif rolled_back and current_has_sample is False:
            out["instruction"] = (
                f"Your iteration {current_label} DESTROYED THE SAMPLE: TEST trades "
                f"fell below the acceptance minimum. The score rose only because "
                f"the drawdown, return and gap penalties vanished along with the "
                f"trades - that is NOT an improvement. The base was ROLLED BACK to "
                f"iteration {self.label}. The change you made was: '{changes}'. "
                f"Do NOT repeat it. Keep the entries that produced the sample and "
                f"move ONE different lever."
            )
        elif rolled_back:
            out["instruction"] = (
                f"Your iteration {current_label} LOWERED the score by {abs(delta):.4f} "
                f"(anchor {self.label} = {self.score:+.4f}). The base was ROLLED BACK "
                f"to iteration {self.label}. The change you made was: "
                f"'{changes}'. Do NOT repeat it. Make ONE small, different change "
                f"to the anchor spec and keep everything else identical."
            )
        elif delta > 0:
            out["instruction"] = (
                f"Your iteration {current_label} IMPROVED the score by {delta:+.4f}. "
                f"The change '{changes}' worked - continue in that direction with "
                f"ONE further small change."
            )
        else:
            out["instruction"] = (
                f"Your iteration {current_label} changed the score by {delta:+.4f} "
                f"(within noise). The change '{changes}' had no real effect - try a "
                f"different single lever, not a bigger rewrite."
            )
        return out