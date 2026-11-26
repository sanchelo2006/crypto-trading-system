"""
Tests for the GOAL block of _build_optimize_message.

Contract:
  * the user message states the REAL acceptance gate, including t_stat >= 2.0;
  * it points at diagnostics.rejection_reasons;
  * profile guidance is SYMMETRIC (no built-in 'raise ADX' bias) and requires
    TRAIN/TEST sign agreement;
  * benchmark.instruction has explicit priority over generic frequency advice;
  * everything else in the message (spec, rules, truncation, dynamic
    restrictions, rejected_changes, extra_instruction) is unchanged.

_build_optimize_message touches no instance attributes, so the client is
created via __new__ — no API key, no network.
"""
import json

import pytest

from ai_client import DeepSeekClient


def build(summary=None, spec=None, rules="stub rules", extra=""):
    client = DeepSeekClient.__new__(DeepSeekClient)
    return client._build_optimize_message(
        analysis_summary=summary if summary is not None else {},
        current_spec=spec if spec is not None else {"short": {"entry": []}},
        current_rules=rules,
        extra_instruction=extra,
    )


def calm_summary(**over):
    """Base that triggers no dynamic restrictions."""
    s = {"test_stats": {"profit_factor": 1.0, "total_trades": 100}}
    s.update(over)
    return s


# --------------------------- the gate --------------------------- #
def test_goal_states_the_t_stat_gate():
    msg = build(calm_summary())
    assert "t_stat >= 2.0" in msg


def test_goal_states_all_gate_conditions():
    msg = build(calm_summary())
    assert "TEST trades >= 10" in msg
    assert "profit_factor > 1.0 on TRAIN and TEST" in msg
    assert "expectancy > 0 on TRAIN and TEST" in msg


def test_goal_points_at_rejection_reasons():
    msg = build(calm_summary())
    assert "diagnostics.rejection_reasons" in msg


def test_goal_orders_quality_before_frequency():
    msg = build(calm_summary())
    assert "STATISTICALLY SIGNIFICANT" in msg
    assert "only then scale trade frequency" in msg


# --------------------------- the ADX bias regression --------------------------- #
def test_old_biased_adx_instruction_is_gone():
    """
    Regression guard: this exact phrase pushed the model to RAISE ADX and
    destroyed the mean-reversion archetypes (R2/R1/A3) on SOLUSDT.
    """
    msg = build(calm_summary())
    assert "If losses happen at low ADX or high RSI, add filters" not in msg


def test_profile_guidance_is_symmetric():
    msg = build(calm_summary())
    assert "adx_14 < threshold" in msg
    assert "adx_14 > threshold" in msg
    assert "follows the DATA, not a template" in msg


def test_profile_guidance_protects_mean_reversion():
    msg = build(calm_summary())
    assert "Mean-reversion" in msg
    assert "never raise ADX just because ADX is low" in msg


def test_profile_guidance_requires_train_test_sign_agreement():
    msg = build(calm_summary())
    assert "SAME on TRAIN" in msg
    assert "flips sign" in msg


# --------------------------- benchmark priority --------------------------- #
def test_benchmark_payload_still_reaches_the_model():
    summary = calm_summary(benchmark={
        "enabled": True,
        "instruction": "Cut frequency, gate the regime harder.",
    })
    msg = build(summary)
    assert "Cut frequency, gate the regime harder." in msg


# --------------------------- no regressions --------------------------- #
def test_spec_and_results_are_still_embedded():
    spec = {"short": {"entry": [{"type": "compare", "left": "close",
                                 "op": "<", "right": "sma_50"}]}}
    msg = build(calm_summary(), spec=spec)
    assert json.dumps(spec, ensure_ascii=False) in msg
    assert "--- BACKTEST RESULTS ---" in msg
    assert "--- CURRENT strategy_spec ---" in msg


def test_rules_truncation_still_works():
    msg = build(calm_summary(), rules="x" * 2000)
    assert "rules text truncated" in msg
    assert "x" * 900 not in msg


def test_short_rules_are_not_truncated():
    msg = build(calm_summary(), rules="short rule text")
    assert "short rule text" in msg
    assert "rules text truncated" not in msg


def test_entry_freeze_restriction_still_fires():
    msg = build({"test_stats": {"profit_factor": 1.5, "total_trades": 100}})
    assert "STRICTLY FORBIDDEN to change the entry logic" in msg


def test_too_few_trades_restriction_still_fires():
    msg = build({"test_stats": {"profit_factor": 0.9, "total_trades": 12}})
    assert "TOO FEW TRADES" in msg
    assert "entry_any" in msg


def test_no_dynamic_restrictions_on_calm_base():
    msg = build(calm_summary())
    assert "ADDITIONAL REQUIREMENT" not in msg


def test_rejected_changes_are_still_listed():
    msg = build(calm_summary(rejected_changes=["[3] tightened ADX gate"]))
    assert "RECENT FAILED ATTEMPTS" in msg
    assert "[3] tightened ADX gate" in msg


def test_extra_instruction_is_still_appended():
    msg = build(calm_summary(), extra="Make a qualitatively different change.")
    assert "ADDITIONAL REQUIREMENT" in msg
    assert "Make a qualitatively different change." in msg