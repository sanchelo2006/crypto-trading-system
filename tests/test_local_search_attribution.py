"""
Local search must climb in attributable single-knob steps.

Regression (SOLUSDT 21.11): the multi-knob mutator changed 6-7 parameters
per step and 5-local removed the short breakeven that had just flipped
TEST positive. Greedy continuation from the improved spec keeps every
step named in the gradient.
"""
import json
import random

import optimization.optimizer_mutations as om
from optimization.optimizer_mutations import OptimizerMutations
from optimization.optimizer_scoring import OptimizerScoring
from optimization.optimizer_diff import spec_diff
from strategy_spec import default_strategy_spec, ensure_engine_defaults


def _base_spec():
    s = ensure_engine_defaults(default_strategy_spec())
    for side in ("long", "short"):
        s[side]["stop_loss_atr_mult"] = 3.0
        s[side]["take_profit_atr_mult"] = 8.0
    return s


def _fp(spec):
    return json.dumps(spec, sort_keys=True)


class _Recorder:
    """Stub evaluator: TRAIN score follows a scripted sequence."""

    def __init__(self, scores, trades=50):
        self.scores = list(scores)
        self.trades = trades
        self.specs = []

    def __call__(self, *, spec, rules, splits, full_df, symbol,
                 initial_capital, commission_pct):
        i = len(self.specs)
        self.specs.append(spec)
        pnl = self.scores[min(i, len(self.scores) - 1)]
        return {"aggregated": {"train_stats": {
            "total_trades": self.trades,
            "total_pnl_pct": pnl,
            "max_drawdown_pct": 0.0,
        }}}


def _climb(rec, base, *, n=6, base_score=0.0, fingerprints=None,
           fingerprint_func=_fp, min_trades=30):
    return OptimizerMutations(engine=None).local_search(
        spec=base, rules="", splits=[], full_df=None, symbol="TESTUSDT",
        initial_capital=1000.0, commission_pct=0.05, n_mutations=n,
        rejected_fingerprints=set() if fingerprints is None else fingerprints,
        base_train_score=base_score,
        evaluate_func=rec,
        train_score_func=OptimizerScoring.train_score,
        spec_fingerprint_func=fingerprint_func,
        min_train_trades=min_trades,
    )


def test_every_step_is_one_knob_from_the_previous_accepted_spec():
    random.seed(7)
    base = _base_spec()
    rec = _Recorder([1, 2, 3, 4, 5, 6])
    result = _climb(rec, base)

    assert result is not None
    assert len(rec.specs) == 6
    chain = [base] + rec.specs
    for parent, child in zip(chain, chain[1:]):
        assert spec_diff(parent, child).count <= 1, (
            "a step changed more than one knob — attribution is broken"
        )
    # non-greedy would mutate the ORIGINAL each time: consecutive
    # candidates would then differ by 2 knobs, failing the chain above.
    assert spec_diff(base, result[0]).count >= 2, "no accumulation happened"


def test_returns_none_without_train_improvement():
    random.seed(1)
    rec = _Recorder([-1, -2, -3])
    assert _climb(rec, _base_spec(), n=3) is None


def test_skips_candidates_below_min_train_trades():
    random.seed(1)
    rec = _Recorder([10, 20], trades=5)
    assert _climb(rec, _base_spec(), n=2, min_trades=30) is None


def test_skips_already_rejected_fingerprints():
    random.seed(1)
    rec = _Recorder([1, 2])
    result = _climb(rec, _base_spec(), n=2,
                    fingerprints={"SAME"}, fingerprint_func=lambda s: "SAME")
    assert result is None
    assert rec.specs == []          # evaluator never called


def test_multi_knob_mutators_are_removed():
    assert not hasattr(OptimizerMutations, "mutate_numeric")
    assert not hasattr(om, "_bounded_numeric")


def test_single_knob_respects_exit_corridor():
    random.seed(3)
    s = _base_spec()
    s["frozen_entries"] = True
    s["exit_corridor"] = {
        "stop_loss_atr_mult": [2.8, 3.2],
        "take_profit_atr_mult": [7.5, 8.5],
        "max_hold_candles": [100, 140],
    }
    for _ in range(40):
        c = OptimizerMutations.mutate_one_knob(s)
        for side in ("long", "short"):
            assert 2.8 <= c[side]["stop_loss_atr_mult"] <= 3.2
            assert 7.5 <= c[side]["take_profit_atr_mult"] <= 8.5
            assert c[side]["entry"] == s[side]["entry"]

def test_stop_and_take_steps_respect_bounds_and_rr_floor():
    random.seed(11)
    base = _base_spec()                      # stop 3.0, take 8.0, no corridor
    for _ in range(200):
        c = OptimizerMutations.mutate_one_knob(base)
        for side in ("long", "short"):
            stop = c[side]["stop_loss_atr_mult"]
            take = c[side]["take_profit_atr_mult"]
            if stop != base[side]["stop_loss_atr_mult"]:
                assert 2.5 <= stop <= 4.0
                assert take >= 2.0 * stop - 1e-9
            if take != base[side]["take_profit_atr_mult"]:
                assert 5.0 <= take <= 8.0
                assert take >= 2.0 * stop - 1e-9


def test_out_of_range_stop_lands_inside_range_as_a_single_attributed_step():
    random.seed(5)
    s = _base_spec()
    for side in ("long", "short"):
        s[side]["stop_loss_atr_mult"] = 4.5   # archetype grid value, above MUT range
        s[side]["take_profit_atr_mult"] = 8.0
    seen = 0
    for _ in range(200):
        c = OptimizerMutations.mutate_one_knob(s)
        for side in ("long", "short"):
            stop = c[side]["stop_loss_atr_mult"]
            if stop != 4.5:
                seen += 1
                assert 2.5 <= stop <= 4.0
                assert spec_diff(s, c).count == 1, "the clamp must be the ONLY change"
    assert seen > 0, "stop knob was never picked — fixture is not exercising it"