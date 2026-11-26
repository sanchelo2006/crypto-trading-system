"""
The search gradient must attribute a change to its PARENT, not to the
previous log line.

After a rollback the next candidate is derived from the anchor, so a
chronological diff also contains the UNDO of the rejected change and the
delta contains the recovery from it. Real symptom: a 2-knob AI edit was
reported as 7 knobs with +33.94.
"""
from optimization.optimizer_diff import spec_diff
from optimization.optimizer_feedback import build_search_gradient

SPEC_A = {"long": {"stop_loss_atr_mult": 3.0, "take_profit_atr_mult": 6.0}}
SPEC_B = {"long": {"stop_loss_atr_mult": 4.0, "take_profit_atr_mult": 5.0}}
SPEC_C = {"long": {"stop_loss_atr_mult": 3.5, "take_profit_atr_mult": 6.0}}


def row(label, score, spec, parent=None, changes="edit"):
    r = {
        "iteration": label,
        "selection_score": score,
        "spec": spec,
        "changes_summary": changes,
        "test_expectancy_pct": 0.1,
        "test_profit_factor": 1.2,
        "test_trades": 50,
        "acceptable": False,
    }
    if parent is not None:
        r["parent_iteration"] = parent
    return r


def by_iter(rows):
    return {r["iter"]: r for r in rows}


def lineage():
    # A -> B (rejected, rolled back) -> C derived from A, not from B
    return [
        row(1, 10.0, SPEC_A),
        row(2, 2.0, SPEC_B, parent=1),
        row(3, 12.0, SPEC_C, parent=1),
    ]


def test_knobs_measured_against_parent_after_rollback():
    rows = by_iter(build_search_gradient(lineage()))
    expected = spec_diff(SPEC_A, SPEC_C).names()
    wrong = spec_diff(SPEC_B, SPEC_C).names()
    assert rows[3]["knobs"] == expected[:6]
    assert rows[3]["knobs_count"] == len(expected)
    assert len(expected) != len(wrong), "fixture must distinguish the two diffs"


def test_delta_measured_against_parent_after_rollback():
    rows = by_iter(build_search_gradient(lineage()))
    assert rows[3]["delta_prev"] == 2.0        # 12 - 10 (parent A)
    assert rows[3]["delta_prev"] != 10.0       # NOT 12 - 2 (previous line B)


def test_verdict_uses_parent_delta():
    hist = lineage() + [row(4, 11.0, SPEC_A, parent=3)]
    rows = by_iter(build_search_gradient(hist))
    assert rows[4]["delta_prev"] == -1.0
    assert rows[4]["verdict"] == "worse"       # chronological would say +9


def test_record_flag_stays_chronological():
    hist = lineage() + [row(4, 11.0, SPEC_A, parent=1)]
    rows = by_iter(build_search_gradient(hist))
    assert rows[1]["record"] is True
    assert rows[2]["record"] is False
    assert rows[3]["record"] is True
    assert rows[4]["record"] is False          # 11 < running best 12
    assert rows[4]["delta_prev"] == 1.0        # but it DID beat its parent


def test_local_row_parent_is_the_iteration_row():
    hist = [
        row(1, 10.0, SPEC_A),
        row("1-local", 13.0, SPEC_C, parent=1,
            changes="Local mutation of numeric parameters."),
    ]
    rows = by_iter(build_search_gradient(hist))
    assert rows["1-local"]["delta_prev"] == 3.0
    assert rows["1-local"]["changes"].startswith("local: ")


def test_baseline_row_has_no_parent_no_knobs_zero_delta():
    rows = build_search_gradient(lineage())
    first = rows[0]
    assert first["is_baseline"] is True
    assert first["knobs"] == []
    assert first["knobs_count"] == 0
    assert first["delta_prev"] == 0.0


def test_fallback_without_lineage_is_chronological():
    hist = [row(1, 10.0, SPEC_A), row(2, 2.0, SPEC_B), row(3, 12.0, SPEC_C)]
    rows = by_iter(build_search_gradient(hist))
    assert rows[3]["delta_prev"] == 10.0
    assert rows[3]["knobs_count"] == len(spec_diff(SPEC_B, SPEC_C).names())


def test_delta_anchor_unchanged():
    rows = by_iter(build_search_gradient(lineage(), anchor_score=12.0))
    assert rows[1]["delta_anchor"] == -2.0
    assert rows[3]["delta_anchor"] == 0.0