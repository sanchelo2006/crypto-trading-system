"""
Per-run cache of TRAIN/TEST slices for the optimizer.

The windows are fixed for a whole optimization run; only the spec changes.
So we slice each window once and convert it to row dicts once.

Row dicts are attached via DataFrame.attrs, which pandas propagates through
.copy() and boolean filtering, so the engine can pick them up without any
signature change.

Safety:
  * payload carries length + column order -> engine uses it only on an exact
    match, otherwise it recomputes (identical results);
  * only the optimizer attaches the payload; live trading never does;
  * the cache is bound to one full_df (identity + size + time range), so a
    different frame (e.g. holdout) bypasses it automatically.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd

RECORDS_ATTR = "_bt_cached_records"


class SplitFrameCache:
    """Caches split slices + their row dicts for one optimization run."""

    def __init__(self, full_df: Optional[pd.DataFrame], enabled: bool = True):
        self.enabled = bool(enabled) and full_df is not None and len(full_df) > 0
        self._df = full_df
        self._slices: Dict[Tuple, pd.DataFrame] = {}
        self._signature = self._make_signature(full_df) if self.enabled else None
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _make_signature(df):
        if df is None or len(df) == 0:
            return None
        ts = df["timestamp"]
        return (id(df), len(df), ts.iloc[0], ts.iloc[-1])

    def matches(self, full_df) -> bool:
        return self.enabled and self._signature == self._make_signature(full_df)

    def get(self, full_df, start, end, *, inclusive_end: bool) -> pd.DataFrame:
        """Returns the slice; cached (with row dicts) when bound to full_df."""
        if not self.matches(full_df):
            return self._plain_slice(full_df, start, end, inclusive_end)

        key = (start, end, bool(inclusive_end))
        cached = self._slices.get(key)
        if cached is not None:
            self.hits += 1
            return cached

        self.misses += 1
        frame = self._plain_slice(full_df, start, end, inclusive_end)
        frame.attrs[RECORDS_ATTR] = {
            "n": len(frame),
            "cols": tuple(frame.columns),
            "records": frame.to_dict("records"),
        }
        self._slices[key] = frame
        return frame

    @staticmethod
    def _plain_slice(full_df, start, end, inclusive_end) -> pd.DataFrame:
        ts = full_df["timestamp"]
        mask = ts >= start
        mask &= (ts <= end) if inclusive_end else (ts < end)
        return full_df[mask].copy()

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "slices": len(self._slices)}

def payload_of(frame):
    """Cached-rows payload attached to a frame by SplitFrameCache, or None."""
    try:
        return frame.attrs.get(RECORDS_ATTR)
    except Exception:
        return None