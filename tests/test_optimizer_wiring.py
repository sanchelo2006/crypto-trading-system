"""
Wiring guards for the optimizer.

1. block_fragile_best_candidate is threaded UI -> settings -> run(); it must
   actually gate the fragile-vs-robust replacement rule, not just be accepted.
2. OptimizerScoring.selection_score is dead code (score_and_flags uses
   compute_raw_selection_score_v2) and penalises directional skew, which
   would punish a legitimate short-only candidate. It must stay deleted.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPT = ROOT / "optimization" / "backtest_optimizer.py"
SCORING = ROOT / "optimization" / "optimizer_scoring.py"


def _run_node() -> ast.FunctionDef:
    tree = ast.parse(OPT.read_text(encoding="utf-8"))
    cls = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "BacktestOptimizer"
    )
    return next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "run"
    )


def test_block_fragile_parameter_is_read_inside_run():
    run = _run_node()
    declared = {a.arg for a in run.args.args + run.args.kwonlyargs}
    assert "block_fragile_best_candidate" in declared

    # record_candidate is a closure inside run, so ast.walk covers it
    loaded = {
        n.id for n in ast.walk(run)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    assert "block_fragile_best_candidate" in loaded, (
        "parameter accepted but never read — the settings checkbox is dead"
    )


def test_dead_selection_score_removed():
    tree = ast.parse(SCORING.read_text(encoding="utf-8"))
    names = {
        n.name for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "selection_score" not in names
    assert "compute_raw_selection_score_v2" in names

def test_no_call_sites_of_dead_selection_score():
    """
    AST, not substring: a comment or a string literal mentioning the name
    is not a call site. Scans the whole project, skipping the venv.
    """
    offenders = []
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "selection_score"
            ):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"call sites left: {offenders}"