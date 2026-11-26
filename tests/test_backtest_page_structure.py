"""
Structural guards for BacktestPage._render_optimization.

1. The candidate tail (metrics / holdout / spec / rules) must NOT live inside
   `if not deployable:` — otherwise a deployable candidate renders nothing.
2. Every widget must be created inside `with self.result_container:` —
   otherwise result_container.clear() cannot remove it and results pile up.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "ui" / "pages" / "backtest_page.py"
SOURCE = SRC.read_text(encoding="utf-8")

WIDGETS = {"label", "table", "expansion", "code", "markdown", "button"}


@pytest.fixture(scope="module")
def tree():
    return ast.parse(SOURCE)


def _method(tree, name):
    cls = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "BacktestPage"
    )
    return next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def _container_with(method):
    for node in ast.walk(method):
        if isinstance(node, ast.With):
            for item in node.items:
                ctx = item.context_expr
                if (
                    isinstance(ctx, ast.Attribute)
                    and ctx.attr == "result_container"
                    and isinstance(ctx.value, ast.Name)
                    and ctx.value.id == "self"
                ):
                    return node
    raise AssertionError("`with self.result_container:` not found")


def _widget_calls(node):
    return [
        n for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "ui"
        and n.func.attr in WIDGETS
    ]


def _research_branch(method):
    for node in ast.walk(method):
        if isinstance(node, ast.If):
            t = node.test
            if (
                isinstance(t, ast.UnaryOp)
                and isinstance(t.op, ast.Not)
                and isinstance(t.operand, ast.Name)
                and t.operand.id == "deployable"
            ):
                return node
    return None


def test_all_widgets_inside_result_container(tree):
    method = _method(tree, "_render_optimization")
    inside = {id(n) for n in _widget_calls(_container_with(method))}
    outside = [n for n in _widget_calls(method) if id(n) not in inside]
    assert not outside, (
        f"{len(outside)} widget(s) created outside result_container "
        f"at lines {[n.lineno for n in outside]}"
    )


def test_research_branch_holds_only_the_warning(tree):
    method = _method(tree, "_render_optimization")
    branch = _research_branch(method)
    assert branch is not None, "guard `if not deployable:` not found"
    assert not branch.orelse
    assert len(branch.body) == 1, (
        "research branch must contain only the warning label; "
        f"found {len(branch.body)} statements — the candidate tail is trapped"
    )
    stores = {
        n.id
        for st in branch.body
        for n in ast.walk(st)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    assert stores == set(), f"assignments trapped in research branch: {stores}"


def test_metrics_defined_for_both_paths(tree):
    method = _method(tree, "_render_optimization")
    container = _container_with(method)
    top_level_targets = {
        tg.id
        for st in container.body
        if isinstance(st, ast.Assign)
        for tg in st.targets
        if isinstance(tg, ast.Name)
    }
    assert {"train_stats", "test_stats"} <= top_level_targets


def test_header_distinguishes_research_candidate(tree):
    src = ast.get_source_segment(SOURCE, _method(tree, "_render_optimization")) or ""
    assert "🔬" in src
    assert "if deployable else" in src


def test_worker_status_reports_research_candidate(tree):
    src = ast.get_source_segment(SOURCE, _method(tree, "run_optimization")) or ""
    assert 'result.get("final_candidate")' in src