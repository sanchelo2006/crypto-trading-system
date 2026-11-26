"""
Producer-side wiring for the search gradient's lineage.

The gradient diffs each candidate against its PARENT. That only works if the
optimizer records which candidate the spec was derived from — including after
a rollback, where the base is the anchor rather than the previous iteration.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "optimization" / "backtest_optimizer.py").read_text(encoding="utf-8")
TREE = ast.parse(SRC)


def _run():
    cls = next(
        n for n in ast.walk(TREE)
        if isinstance(n, ast.ClassDef) and n.name == "BacktestOptimizer"
    )
    return next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "run"
    )


def _record_candidate():
    return next(
        n for n in ast.walk(_run())
        if isinstance(n, ast.FunctionDef) and n.name == "record_candidate"
    )


def _assigns_to(run, name):
    return [
        n for n in ast.walk(run)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    ]


def test_record_candidate_requires_parent_label():
    rec = _record_candidate()
    names = [a.arg for a in rec.args.args]
    assert "parent_label" in names
    assert not rec.args.defaults, "parent_label must be required, not defaulted"


def test_history_row_carries_parent_iteration():
    keys = {
        k.value
        for d in ast.walk(_record_candidate()) if isinstance(d, ast.Dict)
        for k in d.keys
        if isinstance(k, ast.Constant) and isinstance(k.value, str)
    }
    assert "parent_iteration" in keys


def test_both_call_sites_pass_six_arguments():
    calls = [
        n for n in ast.walk(_run())
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "record_candidate"
    ]
    assert len(calls) == 2
    assert all(len(c.args) == 6 for c in calls), "a call site lost the parent"


def test_parent_label_starts_as_none():
    assert any(
        isinstance(n.value, ast.Constant) and n.value.value is None
        for n in _assigns_to(_run(), "parent_label")
    ), "baseline iteration must have no parent"


def test_parent_label_reset_to_anchor_on_rollback():
    assert any(
        isinstance(n.value, ast.Attribute)
        and n.value.attr == "label"
        and isinstance(n.value.value, ast.Name)
        and n.value.value.id == "anchor"
        for n in _assigns_to(_run(), "parent_label")
    ), "after a rollback the parent is the anchor, not the rejected candidate"