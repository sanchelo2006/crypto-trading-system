"""
Strategy mutations and local search.
"""

import copy
import json
import logging
import random
from typing import Dict, List, Optional

from strategy_spec import validate_strategy_spec, ensure_engine_defaults

logger = logging.getLogger(__name__)

LOCAL_SEARCH_MUTATIONS = 8

# Risk bounds for mutation WITHOUT exit_corridor.
# These are the SAME bounds INIT_PROMPT / OPTIMIZE_PROMPT declare.
# When we later relax the prompt's RR rule, change MUT_MIN_RR here too.
MUT_STOP_RANGE = (2.5, 4.0)
MUT_TAKE_RANGE = (5.0, 8.0)
MUT_MIN_RR = 2.0

# A mutation must keep a usable sample on TRAIN.
# TRAIN (not TEST) is used on purpose: local search optimises TRAIN,
# so guarding on TRAIN introduces no TEST leakage.
LOCAL_SEARCH_MIN_TRAIN_TRADES = 30


def _step_numeric(current, lo, hi, frac=0.2):
    """Small attributable step inside [lo, hi] (not a fresh random draw)."""
    try:
        cur = float(current)
    except (TypeError, ValueError):
        cur = (lo + hi) / 2.0
    span = max(hi - lo, 1e-9)
    delta = random.choice([-1.0, 1.0]) * random.uniform(0.05, frac) * span
    return round(max(lo, min(hi, cur + delta)), 2)


class OptimizerMutations:
    def __init__(self, engine):
        self.engine = engine

    @staticmethod
    def mutate_one_knob(spec: Dict) -> Dict:
        """
        Perturbs exactly ONE knob. Programmatic fallback under the change
        budget: mutate_numeric() changes many knobs at once and would always
        be rejected, destroying attribution.

        Ranges are clipped so the RR floor still holds WITHOUT touching a
        second knob (stop is capped by take/RR, take is floored by stop*RR).
        """
        s = copy.deepcopy(spec)
        corridor = s.get("exit_corridor") or {}
        options = []

        def add(label, fn):
            options.append((label, fn))

        for side in ("long", "short"):
            block = s.get(side)
            if not isinstance(block, dict):
                continue
            stop = block.get("stop_loss_atr_mult")
            take = block.get("take_profit_atr_mult")

            if isinstance(stop, (int, float)):
                lo, hi = corridor.get("stop_loss_atr_mult", MUT_STOP_RANGE)
                if not corridor and isinstance(take, (int, float)):
                    hi = min(hi, take / MUT_MIN_RR)
                if hi > lo:
                    add(f"{side}.stop_loss", lambda b=block, lo=lo, hi=hi:
                        b.__setitem__("stop_loss_atr_mult",
                                      _step_numeric(b["stop_loss_atr_mult"], lo, hi)))

            if isinstance(take, (int, float)):
                lo, hi = corridor.get("take_profit_atr_mult", MUT_TAKE_RANGE)
                if not corridor and isinstance(stop, (int, float)):
                    lo = max(lo, MUT_MIN_RR * stop)
                if hi > lo:
                    add(f"{side}.take_profit", lambda b=block, lo=lo, hi=hi:
                        b.__setitem__("take_profit_atr_mult",
                                      _step_numeric(b["take_profit_atr_mult"], lo, hi)))

            mgmt = block.get("management")
            if isinstance(mgmt, dict) and isinstance(mgmt.get("max_hold_candles"), int):
                lo, hi = corridor.get("max_hold_candles", (8, 192))
                lo, hi = int(lo), int(hi)
                if hi > lo:
                    def _hold(m=mgmt, lo=lo, hi=hi):
                        step = max(1, int(round((hi - lo) * 0.15)))
                        m["max_hold_candles"] = max(
                            lo, min(hi, m["max_hold_candles"] + random.choice([-step, step]))
                        )
                    add(f"{side}.management.max_hold_candles", _hold)

            if not s.get("frozen_entries"):
                conds = list(block.get("entry") or [])
                for group in block.get("entry_any") or []:
                    conds.extend(group or [])
                for c in conds:
                    if not isinstance(c, dict):
                        continue
                    if c.get("type") == "volume":
                        add(f"{side}.entry.volume", lambda c=c:
                            c.__setitem__("mult", _step_numeric(c.get("mult", 1.2), 0.8, 3.0)))
                    elif c.get("type") == "range" and c.get("value") == "rsi_14":
                        def _rsi(c=c):
                            key = random.choice(["min", "max"])
                            val = _step_numeric(c.get(key, 50.0), 0.0, 100.0, frac=0.08)
                            if key == "min":
                                val = min(val, float(c.get("max", 100.0)) - 5.0)
                            else:
                                val = max(val, float(c.get("min", 0.0)) + 5.0)
                            c[key] = round(max(0.0, min(100.0, val)), 1)
                        add(f"{side}.entry.rsi_14", _rsi)
                    elif (c.get("type") == "compare" and c.get("left") == "adx_14"
                          and isinstance(c.get("right"), (int, float))):
                        add(f"{side}.entry.adx_14", lambda c=c:
                            c.__setitem__("right", _step_numeric(c["right"], 10.0, 40.0, frac=0.15)))

        rc = s.get("risk_controls")
        if (isinstance(rc, dict) and rc.get("enabled")
                and isinstance(rc.get("pause_candles_after_losses"), int)):
            def _cooldown(rc=rc):
                rc["pause_candles_after_losses"] = max(
                    4, min(48, rc["pause_candles_after_losses"] + random.choice([-4, 4]))
                )
            add("risk_controls.pause_candles_after_losses", _cooldown)

        if not options:
            return s
        _, fn = random.choice(options)
        fn()
        return s


    def local_search(
        self, *, spec, rules, splits, full_df, symbol,
        initial_capital, commission_pct, n_mutations,
        rejected_fingerprints, base_train_score,
        evaluate_func, train_score_func, spec_fingerprint_func,
        min_train_trades: int = LOCAL_SEARCH_MIN_TRAIN_TRADES,
    ) -> Optional[tuple]:
        """
        Greedy hill-climbing on TRAIN: N single-knob steps, each applied to
        the BEST spec found so far, not to the original.

        One knob per step keeps attribution: the gradient can name exactly
        which parameter produced the TRAIN gain. The removed multi-knob
        mutator changed 4-8 parameters at once and could silently undo the
        very lever the AI had just discovered (SOLUSDT 21.11: 5-local
        dropped the short breakeven that had just flipped TEST positive).

        Only TRAIN takes part in the selection here, so TEST stays unseen.
        """
        best_candidate = None
        best_eval = None
        best_score = base_train_score
        current = spec

        for _ in range(n_mutations):
            candidate = ensure_engine_defaults(self.mutate_one_knob(current))
            if validate_strategy_spec(candidate) is not None:
                continue
            if spec_fingerprint_func(candidate) in rejected_fingerprints:
                continue

            evaluation = evaluate_func(
                spec=candidate, rules=rules, splits=splits, full_df=full_df,
                symbol=symbol, initial_capital=initial_capital,
                commission_pct=commission_pct,
            )
            if 'error' in evaluation:
                continue

            train_stats = evaluation['aggregated']['train_stats']
            if int(train_stats.get('total_trades', 0) or 0) < min_train_trades:
                continue

            score = train_score_func(train_stats)
            if score > best_score:
                best_score = score
                best_candidate = candidate
                best_eval = evaluation
                current = candidate          # climb from the improved spec

        if best_candidate is None:
            return None
        return best_candidate, best_eval