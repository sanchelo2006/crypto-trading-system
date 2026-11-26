"""
Iterative strategy optimizer with train/test walk-forward splitting.

After refactoring: main coordinating class,
all logic moved to helper modules.
"""

import copy
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Callable

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from strategy_spec import (
    validate_strategy_spec,
    default_strategy_spec,
    ensure_engine_defaults,
)

from optimization.optimizer_data_utils import OptimizerDataUtils
from optimization.optimizer_scoring import OptimizerScoring, MIN_ACCEPT_T_STAT
from optimization.optimizer_robustness import (
    OptimizerRobustness,
    ROBUST_MIN_PROFITABLE_WINDOWS_RATIO,
    ROBUST_MIN_POSITIVE_EXPECTANCY_WINDOWS_RATIO,
    ROBUST_MIN_PF_PASS_WINDOWS_RATIO,
    ROBUST_MIN_MEDIAN_WINDOW_RETURN_PCT,
    ROBUST_MAX_WORST_WINDOW_RETURN_PCT,
    ROBUST_MIN_STABILITY_SCORE,
)
from optimization.optimizer_mutations import (
    OptimizerMutations, LOCAL_SEARCH_MUTATIONS, LOCAL_SEARCH_MIN_TRAIN_TRADES,
)
from optimization.optimizer_summary import OptimizerSummary
from optimization.optimizer_holdout import OptimizerHoldout
from optimization.optimization_report import OptimizationReport
from optimization.split_cache import SplitFrameCache, payload_of
from optimization.benchmark import evaluate_a6_benchmark
from optimization.optimizer_anchor import SearchAnchor
from optimization.optimizer_diff import (
    spec_diff, budget_violation, MAX_CHANGES_PER_ITERATION,
)
from optimization.optimizer_feedback import build_search_gradient, change_lists

logger = logging.getLogger(__name__)

MIN_ACCEPT_TEST_TRADES = 10
PROGRAM_MUTATION_ATTEMPTS = 20
BLOCK_FRAGILE_BEST_CANDIDATE = True
LOCAL_SEARCH_MIN_TRAIN_PF = 0.90


class BacktestOptimizer:
    def __init__(self, engine, ai_client, memory):
        self.engine = engine
        self._split_cache = None
        self.benchmark = None
        self.ai_client = ai_client
        self.memory = memory

        # Initialize helper modules
        self.data_utils = OptimizerDataUtils(engine)
        self.scoring = OptimizerScoring()
        self.robustness = OptimizerRobustness()
        self.mutations = OptimizerMutations(engine)
        self.summary = OptimizerSummary()
        self.holdout = OptimizerHoldout(engine)

    @staticmethod
    def _spec_fingerprint(spec: Dict) -> str:
        """Fingerprint of spec for deduplication."""
        def _norm(x):
            if isinstance(x, dict):
                return {k: _norm(v) for k, v in sorted(x.items())}
            if isinstance(x, list):
                return [_norm(v) for v in x]
            if isinstance(x, bool):
                return x
            if isinstance(x, (int, float)):
                return round(float(x), 2)
            return x

        return json.dumps(_norm(spec), sort_keys=True, ensure_ascii=False)

    @staticmethod
    def _inherit_engine_controls(new_spec: Dict, base_spec: Dict) -> Dict:
        """Preserves engine service blocks (risk_controls, management, frozen_entries)."""
        if not isinstance(new_spec, dict):
            return base_spec
        merged = json.loads(json.dumps(new_spec, ensure_ascii=False))
        if isinstance(base_spec, dict):
            if "risk_controls" in base_spec and "risk_controls" not in merged:
                merged["risk_controls"] = base_spec["risk_controls"]
            if base_spec.get("frozen_entries"):
                merged["frozen_entries"] = True
            if "exit_corridor" in base_spec:
                merged["exit_corridor"] = base_spec["exit_corridor"]
            for side in ("long", "short"):
                base_side = base_spec.get(side)
                new_side = merged.get(side)
                if isinstance(base_side, dict) and isinstance(new_side, dict):
                    if "management" in base_side and "management" not in new_side:
                        new_side["management"] = base_side["management"]
        return merged

    @staticmethod
    def _enforce_frozen_entries(candidate: Dict, base: Dict) -> Dict:
        """
        If base has the frozen_entries flag, forcibly restores entry conditions
        from base into candidate. Candidate's risk parameters are preserved.
        """
        if not isinstance(base, dict) or not base.get("frozen_entries"):
            return candidate
        if not isinstance(candidate, dict):
            return candidate
        for side in ("long", "short"):
            base_side = base.get(side)
            cand_side = candidate.get(side)
            if isinstance(base_side, dict):
                if not isinstance(cand_side, dict):
                    candidate[side] = base_side
                else:
                    for key in ("entry", "entry_any"):
                        if key in base_side:
                            cand_side[key] = base_side[key]
                        elif key in cand_side:
                            del cand_side[key]
            elif side in candidate:
                del candidate[side]
        candidate["frozen_entries"] = True
        return candidate

    @staticmethod
    def _enforce_exit_corridor(candidate: Dict, base: Dict) -> Dict:
        """
        If base has exit_corridor, clips stops/takes/hold to its bounds.
        Trailing and breakeven are fixed to null (laboratory restriction).
        """
        if not isinstance(base, dict) or "exit_corridor" not in base:
            return candidate
        if not isinstance(candidate, dict):
            return candidate
        
        corridor = base["exit_corridor"]
        for side in ("long", "short"):
            cand_side = candidate.get(side)
            if not isinstance(cand_side, dict):
                continue
            
            # Stop
            if "stop_loss_atr_mult" in cand_side and "stop_loss_atr_mult" in corridor:
                lo, hi = corridor["stop_loss_atr_mult"]
                val = cand_side["stop_loss_atr_mult"]
                cand_side["stop_loss_atr_mult"] = round(max(lo, min(hi, val)), 2)
            
            # Take
            if "take_profit_atr_mult" in cand_side and "take_profit_atr_mult" in corridor:
                lo, hi = corridor["take_profit_atr_mult"]
                val = cand_side["take_profit_atr_mult"]
                cand_side["take_profit_atr_mult"] = round(max(lo, min(hi, val)), 2)
            
            # Management
            mgmt = cand_side.get("management")
            if isinstance(mgmt, dict):
                # Trailing and breakeven — always null (laboratory restriction)
                mgmt["trailing_atr_mult"] = None
                mgmt["move_to_breakeven_at_tp_pct"] = None
                # Hold
                if "max_hold_candles" in mgmt and "max_hold_candles" in corridor:
                    lo, hi = corridor["max_hold_candles"]
                    val = mgmt["max_hold_candles"]
                    mgmt["max_hold_candles"] = max(int(lo), min(int(hi), int(val)))
        
        candidate["exit_corridor"] = corridor
        return candidate

    def _evaluate_spec_on_splits(
        self, *, spec, rules, splits, full_df, symbol,
        initial_capital, commission_pct,
        only_first_train: bool = True,
    ) -> Dict:
        """
        Evaluates spec on all TRAIN/TEST windows.

        TRAIN is aggregated only from the FIRST window: its TRAIN ends
        exactly where the first TEST begins, so it overlaps NO test window.
        The last fold's TRAIN spans the whole period and contains 5 of 6
        TEST windows — local search was tuning on TEST through it.

        PERF: slices + row dicts come from self._split_cache when it is
        bound to this full_df, so they are built once per run.
        """
        if not splits:
            return {'error': 'No TRAIN/TEST windows to evaluate.'}

        cache = self._split_cache
        if cache is not None and not cache.matches(full_df):
            cache = None

        fold_results = []
        total_folds = len(splits)

        for fold_index, split in enumerate(splits, start=1):
            if cache is not None:
                test_df = cache.get(
                    full_df, split['test_start'], split['test_end'],
                    inclusive_end=True,
                )
            else:
                test_df = full_df[
                    (full_df['timestamp'] >= split['test_start']) &
                    (full_df['timestamp'] <= split['test_end'])
                ].copy()

            need_train = (not only_first_train) or (fold_index == 1)

            if need_train:
                if cache is not None:
                    train_df = cache.get(
                        full_df, split['train_start'], split['train_end'],
                        inclusive_end=False,
                    )
                else:
                    train_df = full_df[
                        (full_df['timestamp'] >= split['train_start']) &
                        (full_df['timestamp'] < split['train_end'])
                    ].copy()
                train_len = len(train_df)
            else:
                train_df = None
                train_len = int((
                    (full_df['timestamp'] >= split['train_start']) &
                    (full_df['timestamp'] < split['train_end'])
                ).sum())

            if train_len < 60 or len(test_df) < 60:
                return {'error': (
                    f'Not enough candles in window {fold_index}: '
                    f'TRAIN={train_len}, TEST={len(test_df)}.'
                )}

            if need_train:
                train_result = self.engine.run_on_dataframe(
                    df=train_df, symbol=symbol, strategy_spec=spec,
                    initial_capital=initial_capital, commission_pct=commission_pct,
                    rules_text=rules,
                    start_date=split['train_start'], end_date=split['train_end'],
                    cached_records=payload_of(train_df),
                )
                if 'error' in train_result:
                    return {'error': f'TRAIN, window {fold_index}: {train_result["error"]}'}
            else:
                train_result = {
                    'stats': {},
                    'trades': [],
                    'skipped_unused_train': True,
                }

            test_result = self.engine.run_on_dataframe(
                df=test_df, symbol=symbol, strategy_spec=spec,
                initial_capital=initial_capital, commission_pct=commission_pct,
                rules_text=rules,
                start_date=split['test_start'], end_date=split['test_end'],
                cached_records=payload_of(test_df),
            )
            if 'error' in test_result:
                return {'error': f'TEST, window {fold_index}: {test_result["error"]}'}

            fold_results.append({
                'split': split,
                'train_result': train_result,
                'test_result': test_result,
            })

        return {
            'fold_results': fold_results,
            'aggregated': self._aggregate_fold_results(fold_results),
        }

    @staticmethod
    def _aggregate_fold_results(fold_results: List[Dict]) -> Dict:
        """
        TEST is aggregated across all windows (they do not overlap).
        TRAIN is taken ONLY from the FIRST window — it is disjoint from
        every TEST window.
        """
        test_trades_all = []
        test_stats_list = []
        for fold in fold_results:
            test_result = fold.get('test_result', {})
            test_trades_all.extend(test_result.get('trades', []))
            test_stats_list.append(test_result.get('stats', {}))

        first_train = fold_results[0].get('train_result', {})
        train_trades_all = list(first_train.get('trades', []))
        train_stats = OptimizerScoring.merge_stats(
            stats_list=[first_train.get('stats', {})],
            trades_all=train_trades_all,
        )
        test_stats = OptimizerScoring.merge_stats(
            stats_list=test_stats_list,
            trades_all=test_trades_all,
        )
        return {
            'train_stats': train_stats,
            'test_stats': test_stats,
            'train_trades': train_trades_all,
            'test_trades': test_trades_all,
        }

    def _build_score_breakdown(
        self,
        *,
        train_stats: Dict,
        test_stats: Dict,
        train_trades: List[Dict],
        test_trades: List[Dict],
        raw_selection_score: float,
        window_penalty: float,
        final_selection_score: float,
        acceptable: bool,
        window_robustness: Dict,
        min_test_trades: int = MIN_ACCEPT_TEST_TRADES,
        min_t_stat: float = MIN_ACCEPT_T_STAT,
    ) -> Dict:
        """Detailed score diagnostics."""
        train_return = float(train_stats.get("return_pct", 0) or 0)
        test_return = float(test_stats.get("return_pct", 0) or 0)

        train_expectancy = float(
            train_stats.get("expectancy_pct", train_stats.get("avg_trade_pct", 0)) or 0
        )
        test_expectancy = float(
            test_stats.get("expectancy_pct", test_stats.get("avg_trade_pct", 0)) or 0
        )

        train_pf = float(train_stats.get("profit_factor", 0) or 0)
        test_pf = float(test_stats.get("profit_factor", 0) or 0)

        train_dd = float(train_stats.get("max_drawdown_pct", 0) or 0)
        test_dd = float(test_stats.get("max_drawdown_pct", 0) or 0)

        train_trades_count = int(train_stats.get("total_trades", 0) or 0)
        test_trades_count = int(test_stats.get("total_trades", 0) or 0)

        train_minus_test_return = round(train_return - test_return, 4)
        train_minus_test_expectancy = round(train_expectancy - test_expectancy, 4)
        train_minus_test_pf = round(train_pf - test_pf, 4)

        train_profit_concentration = self.scoring.profit_concentration(train_trades)
        test_profit_concentration = self.scoring.profit_concentration(test_trades)

        return {
            "acceptable": acceptable,
            "raw_selection_score": round(float(raw_selection_score), 6),
            "window_stability_penalty": round(float(window_penalty), 6),
            "final_selection_score": round(float(final_selection_score), 6),

            "train_total_trades": train_trades_count,
            "test_total_trades": test_trades_count,

            "train_return_pct": round(train_return, 6),
            "test_return_pct": round(test_return, 6),

            "train_expectancy_pct": round(train_expectancy, 6),
            "test_expectancy_pct": round(test_expectancy, 6),

            "test_expectancy_t_stat": OptimizerScoring.expectancy_t_stat(test_trades),

            "train_profit_factor": round(train_pf, 6),
            "test_profit_factor": round(test_pf, 6),

            "train_max_drawdown_pct": round(train_dd, 6),
            "test_max_drawdown_pct": round(test_dd, 6),

            "train_minus_test_return_pct": train_minus_test_return,
            "train_minus_test_expectancy_pct": train_minus_test_expectancy,
            "train_minus_test_profit_factor": train_minus_test_pf,

            "train_profit_concentration": train_profit_concentration,
            "test_profit_concentration": test_profit_concentration,

            "windows_total": int(window_robustness.get("windows_total", 0) or 0),
            "profitable_windows_ratio": float(
                window_robustness.get("profitable_windows_ratio", 0) or 0
            ),
            "positive_expectancy_windows_ratio": float(
                window_robustness.get("positive_expectancy_windows_ratio", 0) or 0
            ),
            "pf_pass_windows_ratio": float(
                window_robustness.get("pf_pass_windows_ratio", 0) or 0
            ),
            "median_window_return_pct": float(
                window_robustness.get("median_window_return_pct", 0) or 0
            ),
            "worst_window_return_pct": float(
                window_robustness.get("worst_window_return_pct", 0) or 0
            ),
            "window_return_std": float(
                window_robustness.get("return_std", 0) or 0
            ),
            "window_stability_score": float(
                window_robustness.get("stability_score", 0) or 0
            ),
            "rejection_reasons": OptimizerScoring.acceptance_reasons(
                train_stats, test_stats, test_trades,
                min_test_trades, min_t_stat,
            ),
        }

    def _build_optimization_summary(
        self, *, train_stats: Dict, test_stats: Dict,
        train_trades: List[Dict], test_trades: List[Dict],
        iteration: int, rejected_count: int, history: List[Dict],
        fold_results: List[Dict],
        robust_min_profitable_windows_ratio: float,
        robust_min_positive_expectancy_windows_ratio: float,
        robust_min_pf_pass_windows_ratio: float,
        robust_min_median_window_return_pct: float,
        robust_max_worst_window_return_pct: float,
        robust_min_stability_score: float,
        anchor_label=None,
        anchor_score: Optional[float] = None,
    ) -> Dict:
        """Summary for AI."""
        def compact(stats: Dict) -> Dict:
            return {
                "total_trades": stats.get("total_trades", 0),
                "win_rate": stats.get("win_rate", 0),
                "return_pct": stats.get("return_pct", 0),
                "total_pnl_pct": stats.get("total_pnl_pct", 0),
                "profit_factor": stats.get("profit_factor", 0),
                "avg_trade_pct": stats.get("avg_trade_pct", 0),
                "avg_win_pct": stats.get("avg_win_pct", 0),
                "avg_loss_pct": stats.get("avg_loss_pct", 0),
                "expectancy_pct": stats.get("expectancy_pct", stats.get("avg_trade_pct", 0)),
                "max_drawdown_pct": stats.get("max_drawdown_pct", 0),
                "long_trades": stats.get("long_trades", 0),
                "short_trades": stats.get("short_trades", 0),
            }

        window_robustness = self.robustness.compute_window_robustness(fold_results)
        window_diagnostics = self.robustness.compute_window_diagnostics(window_robustness)
        window_robustness["stability_score"] = window_diagnostics.get("stability_score", 0.0)

        robustness_assessment = self.robustness.assess_window_robustness(
            window_robustness,
            min_profitable_windows_ratio=robust_min_profitable_windows_ratio,
            min_positive_expectancy_windows_ratio=robust_min_positive_expectancy_windows_ratio,
            min_pf_pass_windows_ratio=robust_min_pf_pass_windows_ratio,
            min_median_window_return_pct=robust_min_median_window_return_pct,
            max_worst_window_return_pct=robust_max_worst_window_return_pct,
            min_stability_score=robust_min_stability_score,
        )

        window_penalty, window_penalty_reasons = self.robustness.window_stability_penalty(
            window_robustness
        )

        raw_selection_score, acceptable, _, _ = self.scoring.score_and_flags(
            train_stats,
            test_stats,
            test_trades,
            MIN_ACCEPT_TEST_TRADES,
            self.scoring.profit_concentration,
        )
        final_selection_score = raw_selection_score - window_penalty

        score_breakdown = self._build_score_breakdown(
            train_stats=train_stats,
            test_stats=test_stats,
            train_trades=train_trades,
            test_trades=test_trades,
            raw_selection_score=raw_selection_score,
            window_penalty=window_penalty,
            final_selection_score=final_selection_score,
            acceptable=acceptable,
            window_robustness=window_robustness,
        )
        score_breakdown["robustness_status"] = robustness_assessment.get("status", "unstable")
        score_breakdown["robustness_passed"] = robustness_assessment.get("passed", False)
        score_breakdown["robustness_fragile"] = robustness_assessment.get("fragile", False)
        score_breakdown["robustness_warnings"] = robustness_assessment.get("warnings", [])
        score_breakdown["robustness_reasons"] = robustness_assessment.get("reasons", [])

        # Experiment log instead of a ban list: what changed, which knobs,
        # and how much the score moved. The anchor is never banned.
        gradient = build_search_gradient(
            history, anchor_label=anchor_label, anchor_score=anchor_score
        )
        successful_changes, rejected_changes = change_lists(
            gradient, anchor_label=anchor_label
        )

        return {
            "iteration": iteration,
            "rejected_specs_count": rejected_count,
            "selection_goal": (
                "Maximize total P&L on TEST (total_pnl_pct) with moderate drawdown. "
                "Return = expectancy × number of trades. A candidate is acceptable "
                "only if: TEST trades >= 10; expectancy > 0 on TRAIN and on TEST; "
                "profit_factor > 1.0 on TRAIN and on TEST; and TEST expectancy is "
                "statistically significant (t_stat >= 2.0). "
                "Read diagnostics.rejection_reasons for the exact failed conditions. "
                "A positive expectancy on a small sample is NOT an edge: raise the "
                "per-trade edge or the trade count, do not relax required filters."
            ),
            "train_stats": compact(train_stats),
            "test_stats": compact(test_stats),
            "change_budget": MAX_CHANGES_PER_ITERATION,
            "diagnostics": {
                "train_minus_test_return_pct": round(
                    float(train_stats.get("return_pct", 0)) - float(test_stats.get("return_pct", 0)), 4
                ),
                "train_minus_test_expectancy_pct": round(
                    float(train_stats.get("expectancy_pct", 0)) - float(test_stats.get("expectancy_pct", 0)), 4
                ),
                "test_trade_count_warning": (
                    "too_few_trades" if int(test_stats.get("total_trades", 0)) < MIN_ACCEPT_TEST_TRADES else "ok"
                ),
                "window_stability_score": window_diagnostics.get("stability_score", 0),
                "robustness_status": robustness_assessment.get("status", "unstable"),
                "worst_window_return_pct": window_robustness.get("worst_window_return_pct", 0),
                "window_stability_penalty": window_penalty,
                "raw_selection_score": raw_selection_score,
                "final_selection_score": final_selection_score,
                "acceptable": acceptable,
                "test_expectancy_t_stat": self.scoring.expectancy_t_stat(test_trades),
                "rejection_reasons": score_breakdown.get("rejection_reasons", []),
            },
            "iteration_history": self.summary.compact_history(history),
            "search_gradient": gradient,
            "successful_changes": successful_changes,
            "rejected_changes": rejected_changes,
            "train_trade_summary": self.summary.summarize_trades(train_trades, self.summary.derived),
            "test_trade_summary": self.summary.summarize_trades(test_trades, self.summary.derived),
        }

    def run(
        self,
        symbol: str,
        category: str,
        max_iterations: int,
        initial_capital: float,
        commission_pct: float,
        csv_path: str,
        start_date: datetime,
        end_date: datetime,
        train_ratio: float = 0.7,
        walk_forward_folds: int = 6,
        phase0_screen: bool = False,
        min_train_trades: int = 0,
        min_test_trades: int = 0,
        seed_archetype: Optional[str] = None,
        freeze_entries: Optional[bool] = None,
        save_best_to_memory: bool = True,
        progress_callback: Optional[Callable] = None,
        local_search_mutations: int = LOCAL_SEARCH_MUTATIONS,
        allow_weak_holdout_save: bool = False,
        robust_min_profitable_windows_ratio: float = ROBUST_MIN_PROFITABLE_WINDOWS_RATIO,
        robust_min_positive_expectancy_windows_ratio: float = ROBUST_MIN_POSITIVE_EXPECTANCY_WINDOWS_RATIO,
        robust_min_pf_pass_windows_ratio: float = ROBUST_MIN_PF_PASS_WINDOWS_RATIO,
        robust_min_median_window_return_pct: float = ROBUST_MIN_MEDIAN_WINDOW_RETURN_PCT,
        robust_max_worst_window_return_pct: float = ROBUST_MAX_WORST_WINDOW_RETURN_PCT,
        robust_min_stability_score: float = ROBUST_MIN_STABILITY_SCORE,
        block_fragile_best_candidate: bool = BLOCK_FRAGILE_BEST_CANDIDATE,
    ) -> Dict:
        """
        Main optimization method with the full cycle:
        1. Data loading
        2. Split into optimization/holdout
        3. TRAIN/TEST walk-forward windows
        4. Iterative optimization via AI + local search
        5. Holdout validation of the final candidate
        6. Saving the best strategy
        """

        self.last_report_path = ""
        self._split_cache = None
        self.benchmark = None
        report = OptimizationReport(_ROOT, symbol)
        self.last_report_path = str(report.path)

        def emit(message: str):
            logger.info(f'[{symbol}] {message}')
            report.line(message)
            if progress_callback:
                progress_callback({'message': message})

        emit(f'Detailed optimization report: {report.path}')

        cm = self.memory.get(symbol)
        min_test_trades = max(int(min_test_trades or 0), MIN_ACCEPT_TEST_TRADES)

        current_spec = cm.get_state().get('strategy_spec')
        if not current_spec or validate_strategy_spec(current_spec) is not None:
            current_spec = default_strategy_spec()
            current_spec = ensure_engine_defaults(current_spec)
        current_rules = cm.get_rules() or ''

        # Entry freezing control from UI.
        # True  → forcibly freeze entries.
        # False → forcibly unfreeze (remove the flag from spec).
        # None  → use what's already in spec (backward compatibility).
        if freeze_entries is True:
            current_spec["frozen_entries"] = True
        elif freeze_entries is False:
            current_spec.pop("frozen_entries", None)

        # Explicit seed archetype requires Phase 0: that's where its best
        # parameters on the optimization period are taken.
        if seed_archetype and not phase0_screen:
            phase0_screen = True
            emit('Seed archetype specified: enabling Phase 0 to get its best parameters.')

        csv_dir = Path(csv_path)

        emit(
            f'Optimization: period {start_date.strftime("%Y-%m-%d")} → '
            f'{end_date.strftime("%Y-%m-%d")}, iterations: {max_iterations}, '
            f'walk-forward windows: {walk_forward_folds}, '
            f'local mutations per iteration: {local_search_mutations}.'
        )

        # 1. Data loading
        emit('Loading historical candles and computing indicators...')
        prepared = self.data_utils.load_prepared_dataframe(
            symbol=symbol, category=category,
            start_date=start_date, end_date=end_date,
        )
        if 'error' in prepared:
            return {'error': prepared['error'], 'history': []}
        full_df = prepared['df']
        emit(f'Historical data ready: {prepared["candles_count"]} candles.')

        # 2. Split into optimization/holdout — BEFORE any measurement.
        #    Phase 0 and buy&hold used to run on full_df, i.e. they saw the
        #    holdout tail: the seed archetype and its grid parameters were
        #    picked on data that must stay untouched.
        optimization_df, holdout_df, holdout_meta = self.data_utils.split_optimization_and_holdout(
            full_df,
            holdout_ratio=0.15,
            min_holdout_candles=500,
            min_optimization_candles=3000,
        )
        holdout_period = self.data_utils.describe_frame_period(holdout_df)
        optimization_period = self.data_utils.describe_frame_period(optimization_df)
        if holdout_meta.get("enabled"):
            emit(
                f'HOLDOUT reserved: '
                f'{holdout_meta.get("holdout_candles", 0)} candles '
                f'({holdout_period.get("start")} → {holdout_period.get("end")}).'
            )
        else:
            emit(f'HOLDOUT disabled: {holdout_meta.get("reason", "unknown")}.')
        emit(
            f'OPTIMIZATION period: '
            f'{optimization_period.get("start")} → {optimization_period.get("end")}.'
        )
        full_df = optimization_df
        optimization_start_dt, optimization_end_dt = self.data_utils.get_frame_boundary_datetimes(
            optimization_df,
            fallback_start=start_date,
            fallback_end=end_date,
        )

        # 3. TRAIN/TEST windows
        splits = self.data_utils.make_splits(
            start_date=optimization_start_dt,
            end_date=optimization_end_dt,
            train_ratio=train_ratio,
            walk_forward_folds=walk_forward_folds,
        )
        if not splits:
            return {'error': 'Failed to form TRAIN/TEST split.',
                    'history': []}
        
        emit(f'Number of split windows: {len(splits)}.')

        # --- SELECTION frame = the whole OPTIMIZATION period ---
        # Scheme B: Phase 0 and the anchor both select on TRAIN + TEST, so the
        # seed is chosen on a multi-regime sample. TEST is therefore a TUNING
        # sample, not proof of edge; the holdout tail is the only out-of-sample
        # arbiter and stays untouched.
        # Restricting Phase 0 to TRAIN alone was inconsistent: the anchor still
        # ranked by TEST, and a single-regime TRAIN produced regime-overfit seeds.
        from optimization.baselines import buy_and_hold
        bh = buy_and_hold(full_df)
        emit(
            f'BASELINE buy&hold over optimization: {bh["return_pct"]:+.2f}%, '
            f'DD={bh["max_drawdown_pct"]:.1f}%.'
        )
        emit(
            'SAMPLE ROLES: TRAIN = local-search tuning; '
            'TEST = selection/validation (NOT out-of-sample); '
            'HOLDOUT = the only out-of-sample arbiter.'
        )
        report.section("BASELINE / BUY&HOLD", bh)

        # --- PHASE 0: screening on the OPTIMIZATION period only ---
        screen_results: Dict = {}
        if phase0_screen:
            from optimization.screen_runner import run_screen
            screen_text, screen_results = run_screen(
                engine=self.engine,
                df=full_df,
                symbol=symbol,
                commission_pct=commission_pct,
                initial_capital=initial_capital,
            )
            for _line in screen_text.splitlines():
                emit(_line)
            report.section("PHASE 0 / ARCHETYPE SCREENING", screen_text)

        # --- Select starting archetype ---
        # Explicit seed from UI is applied UNCONDITIONALLY. Auto-selection
        # works only when seed is not set and requires PF > 1.0 and
        # superiority over the baseline.
        bh_return = float(bh.get("return_pct", 0.0) or 0.0)
        forced_arch = None
        if seed_archetype:
            forced_arch = (screen_results.get("by_name") or {}).get(seed_archetype)
            if forced_arch is None:
                emit(
                    f'PHASE 0: archetype {seed_archetype} not found in screening '
                    f'results — normal selection.'
                )
        best_arch = forced_arch if forced_arch is not None else screen_results.get("overall")
        beats_baseline = (
            best_arch is not None
            and best_arch["pf"] > 1.0
            and best_arch["return_pct"] > bh_return
        )
        if forced_arch is not None or beats_baseline:
            emit(
                f'PHASE 0: starting from archetype {best_arch["name"]} '
                f'(P&L={best_arch["return_pct"]:+.2f}%, PF={best_arch["pf"]:.2f}, '
                f'trades={best_arch["trades"]}). AI will improve it.'
            )
            current_spec = ensure_engine_defaults(best_arch["spec"])
            if freeze_entries is True:
                current_spec["frozen_entries"] = True
            elif freeze_entries is False:
                current_spec.pop("frozen_entries", None)
            current_rules = f"Starting strategy based on archetype {best_arch['name']}."
        elif phase0_screen:
            emit(
                'PHASE 0: no archetype beat the baseline with PF > 1.0. '
                'Using the current strategy from memory.'
            )


        emit(f'Number of split windows: {len(splits)}.')
        self._split_cache = SplitFrameCache(full_df)
        for idx, split in enumerate(splits, start=1):
            emit(
                f'Window {idx}/{len(splits)}: '
                f'TRAIN {split["train_start"].strftime("%Y-%m-%d")} → '
                f'{split["train_end"].strftime("%Y-%m-%d")} | '
                f'TEST {split["test_start"].strftime("%Y-%m-%d")} → '
                f'{split["test_end"].strftime("%Y-%m-%d")}'
            )

        # --- A6 REFERENCE BENCHMARK: one evaluation, same windows/costs ---
        self.benchmark = evaluate_a6_benchmark(
            evaluate_func=self._evaluate_spec_on_splits,
            splits=splits, full_df=full_df, symbol=symbol,
            initial_capital=initial_capital, commission_pct=commission_pct,
            robustness=self.robustness,
        )
        if self.benchmark.get("enabled"):
            btr = self.benchmark["test"]
            emit(
                f'BENCHMARK {self.benchmark["name"]}: '
                f'TEST trades={btr["total_trades"]}, '
                f'Exp={btr["expectancy_pct"]:+.4f}%, '
                f'PF={btr["profit_factor"]:.2f}, '
                f'Ret={btr["return_pct"]:+.2f}%, '
                f'profitable windows={self.benchmark.get("profitable_windows_ratio", 0):.0%}.'
            )
        else:
            emit(f'BENCHMARK skipped: {self.benchmark.get("reason", "unknown")}.')
        report.section("BENCHMARK / A6_SHORT_MOMENTUM", self.benchmark)

        history = []
        best = None
        anchor = SearchAnchor()
        rejected_fingerprints = set()
        last_changes = 'original spec'

        # Lineage: label of the candidate whose spec is the base for the next
        # one. The gradient must diff against this parent, not the previous
        # log line — after a rollback the base is the anchor.
        parent_label = None

        def record_candidate(label, spec, rules, evaluation, changes, parent_label):
            """Evaluates the candidate, writes history/CSV, updates best."""
            nonlocal best

            agg = evaluation['aggregated']
            train_stats = agg['train_stats']
            test_stats = agg['test_stats']
            train_trades_all = agg['train_trades']
            test_trades_all = agg['test_trades']

            fold_results = evaluation.get('fold_results', [])
            window_robustness = self.robustness.compute_window_robustness(fold_results)

            raw_selection_score, acceptable, train_exp, test_exp = self.scoring.score_and_flags(
                train_stats, test_stats, test_trades_all, min_test_trades,
                self.scoring.profit_concentration,
            )

            window_diag = self.robustness.compute_window_diagnostics(window_robustness)
            window_robustness["stability_score"] = window_diag.get("stability_score", 0.0)
            window_penalty, penalty_reasons = self.robustness.window_stability_penalty(
                window_robustness
            )
            robustness_assessment = self.robustness.assess_window_robustness(
                window_robustness,
                min_profitable_windows_ratio=robust_min_profitable_windows_ratio,
                min_positive_expectancy_windows_ratio=robust_min_positive_expectancy_windows_ratio,
                min_pf_pass_windows_ratio=robust_min_pf_pass_windows_ratio,
                min_median_window_return_pct=robust_min_median_window_return_pct,
                max_worst_window_return_pct=robust_max_worst_window_return_pct,
                min_stability_score=robust_min_stability_score,
            )

            selection_score = raw_selection_score - window_penalty

            score_breakdown = self._build_score_breakdown(
                train_stats=train_stats,
                test_stats=test_stats,
                train_trades=train_trades_all,
                test_trades=test_trades_all,
                raw_selection_score=raw_selection_score,
                window_penalty=window_penalty,
                final_selection_score=selection_score,
                acceptable=acceptable,
                window_robustness=window_robustness,
                min_test_trades=min_test_trades,
            )
            score_breakdown["robustness_status"] = robustness_assessment.get("status", "unstable")
            score_breakdown["robustness_passed"] = robustness_assessment.get("passed", False)
            score_breakdown["robustness_fragile"] = robustness_assessment.get("fragile", False)
            score_breakdown["robustness_warnings"] = robustness_assessment.get("warnings", [])
            score_breakdown["robustness_reasons"] = robustness_assessment.get("reasons", [])

            soft_warnings = []
            if window_robustness.get("profitable_windows_ratio", 0) < 0.5:
                soft_warnings.append("Profitable windows < 50%")
            if window_robustness.get("positive_expectancy_windows_ratio", 0) < 0.5:
                soft_warnings.append("Windows with positive expectancy < 50%")
            if window_robustness.get("pf_pass_windows_ratio", 0) < 0.5:
                soft_warnings.append("Windows with PF > 1 < 50%")
            if window_robustness.get("worst_window_return_pct", 0) < -10:
                soft_warnings.append(
                    f'Worst window {window_robustness.get("worst_window_return_pct", 0):+.1f}%'
                )

            history.append({
                'iteration': label,
                'train_trades': train_stats.get('total_trades', 0),
                'test_trades': test_stats.get('total_trades', 0),
                'train_winrate': train_stats.get('win_rate', 0),
                'test_winrate': test_stats.get('win_rate', 0),
                'train_return_pct': train_stats.get('return_pct', 0),
                'test_return_pct': test_stats.get('return_pct', 0),
                'train_expectancy_pct': train_exp,
                'test_expectancy_pct': test_exp,
                'train_profit_factor': train_stats.get('profit_factor', 0),
                'test_profit_factor': test_stats.get('profit_factor', 0),
                'train_max_drawdown_pct': train_stats.get('max_drawdown_pct', 0),
                'test_max_drawdown_pct': test_stats.get('max_drawdown_pct', 0),
                'test_total_pnl_pct': test_stats.get('total_pnl_pct', 0),
                'selection_score': selection_score,
                'raw_selection_score': raw_selection_score,
                'window_stability_penalty': window_penalty,
                'window_penalty_reasons': penalty_reasons,
                'score_breakdown': score_breakdown,
                'acceptable': acceptable,
                'parent_iteration': parent_label,
                'changes_summary': changes,
                'spec': spec,
                'rules': rules,
                'window_robustness': window_robustness,
                'window_diagnostics': window_diag,
                'window_robustness_assessment': robustness_assessment,
                'soft_warnings': soft_warnings,
            })

            self.summary.save_round(
                csv_dir=csv_dir, symbol=symbol, iteration=label,
                train_stats=train_stats, test_stats=test_stats,
                spec=spec, rules=rules, changes=changes,
                train_trades=train_trades_all, test_trades=test_trades_all,
                selection_score=selection_score, acceptable=acceptable,
            )

            emit(
                f'[{label}] TRAIN: trades={train_stats.get("total_trades", 0)}, '
                f'P&L={train_stats.get("total_pnl_pct", 0):+.2f}%, '
                f'Exp={train_exp:+.4f}%, PF={train_stats.get("profit_factor", 0):.2f}.'
            )
            emit(
                f'[{label}] TEST: trades={test_stats.get("total_trades", 0)}, '
                f'P&L={test_stats.get("total_pnl_pct", 0):+.2f}%, '
                f'Exp={test_exp:+.4f}%, PF={test_stats.get("profit_factor", 0):.2f}, '
                f'DD={test_stats.get("max_drawdown_pct", 0):.2f}%, '
                f'RawScore={raw_selection_score:+.4f}, '
                f'WindowPenalty={window_penalty:+.4f}, '
                f'Score={selection_score:+.4f}, '
                f'{"ACCEPTED" if acceptable else "not accepted"}.'
            )

            if not acceptable:
                reasons = score_breakdown.get("rejection_reasons") or []
                if reasons:
                    emit(f'[{label}] REJECTED: ' + ' | '.join(reasons))

            if soft_warnings:
                emit(f'[{label}] SOFT WARNINGS: ' + ' | '.join(soft_warnings))

            if window_diag.get("recommendations"):
                emit(
                    f'[{label}] RECOMMENDATIONS: ' +
                    ' | '.join(window_diag.get("recommendations", []))
                )

            if window_penalty > 0:
                emit(
                    f'[{label}] WINDOW PENALTY: {window_penalty:+.4f}'
                    + (
                        f' | reasons: {" | ".join(penalty_reasons)}'
                        if penalty_reasons else ''
                    )
                )

            emit(
                f'[{label}] SCORE BREAKDOWN: '
                f'test_return={score_breakdown.get("test_return_pct", 0):+.2f}%, '
                f'test_exp={score_breakdown.get("test_expectancy_pct", 0):+.4f}%, '
                f'test_pf={score_breakdown.get("test_profit_factor", 0):.2f}, '
                f'test_dd={score_breakdown.get("test_max_drawdown_pct", 0):.2f}%, '
                f'gap_ret={score_breakdown.get("train_minus_test_return_pct", 0):+.2f}, '
                f'gap_exp={score_breakdown.get("train_minus_test_expectancy_pct", 0):+.4f}, '
                f'gap_pf={score_breakdown.get("train_minus_test_profit_factor", 0):+.2f}, '
                f'test_conc={score_breakdown.get("test_profit_concentration", 0):.2f}, '
                f'raw={score_breakdown.get("raw_selection_score", 0):+.4f}, '
                f'penalty={score_breakdown.get("window_stability_penalty", 0):+.4f}, '
                f'final={score_breakdown.get("final_selection_score", 0):+.4f}.'
            )

            emit(
                f'[{label}] ROBUSTNESS: '
                f'status={robustness_assessment.get("status", "unstable")}, '
                f'passed={robustness_assessment.get("passed", False)}, '
                f'fragile={robustness_assessment.get("fragile", False)}, '
                f'profitable={window_robustness.get("profitable_windows_ratio", 0):.0%}, '
                f'positive_exp={window_robustness.get("positive_expectancy_windows_ratio", 0):.0%}, '
                f'pf_pass={window_robustness.get("pf_pass_windows_ratio", 0):.0%}, '
                f'worst={window_robustness.get("worst_window_return_pct", 0):+.2f}%, '
                f'median={window_robustness.get("median_window_return_pct", 0):+.2f}%, '
                f'stability={window_robustness.get("stability_score", 0):.3f}'
            )

            candidate_payload = {
                'iteration': label,
                'selection_score': selection_score,
                'spec': spec,
                'rules': rules,
                'train_winrate': train_stats.get('win_rate', 0),
                'test_winrate': test_stats.get('win_rate', 0),
                'aggregated_train_stats': train_stats,
                'aggregated_test_stats': test_stats,
                'train_trades': train_trades_all,
                'test_trades': test_trades_all,
                'train_result': evaluation['fold_results'][0]['train_result'],
                'test_result': evaluation['fold_results'][-1]['test_result'],
                'fold_results': fold_results,
                'window_robustness': window_robustness,
                'window_diagnostics': window_diag,
                'soft_warnings': soft_warnings,
                'raw_selection_score': raw_selection_score,
                'window_stability_penalty': window_penalty,
                'window_penalty_reasons': penalty_reasons,
                'acceptable': acceptable,
                'has_sample': self.scoring.has_sample(test_stats, min_test_trades),
                'score_breakdown': score_breakdown,
                'window_robustness_assessment': robustness_assessment,
                'holdout_summary': None,
            }

            # SEARCH anchor: best by score, ignoring the acceptance gate.
            # This is what keeps the base from drifting downhill when no
            # candidate passes the gate.
            if anchor.offer(candidate_payload):
                emit(f'[{label}] New SEARCH ANCHOR by score ({selection_score:+.4f}).')

            can_be_best = acceptable
            is_fragile = robustness_assessment.get("fragile", False)

            if can_be_best and (best is None or selection_score > best['selection_score']):
                if block_fragile_best_candidate and is_fragile and best is not None:
                    current_robust = best.get("window_robustness_assessment", {}).get("status") == "robust"
                    if current_robust and selection_score < best['selection_score'] * 1.10:
                        emit(f'[{label}] Fragile candidate does not displace robust best: needs +10% score.')
                        can_be_best = False

            if can_be_best and (best is None or selection_score > best['selection_score']):
                best = candidate_payload
                emit(f'[{label}] New best candidate by TEST-score.')

            return train_stats, test_stats, train_trades_all, test_trades_all, selection_score, fold_results

        # 4. Main iteration loop
        for iteration in range(1, max_iterations + 1):
            emit(f'Iteration {iteration}/{max_iterations}: running TRAIN/TEST...')
            rejected_fingerprints.add(self._spec_fingerprint(current_spec))

            evaluation = self._evaluate_spec_on_splits(
                spec=current_spec, rules=current_rules, splits=splits,
                full_df=full_df, symbol=symbol,
                initial_capital=initial_capital, commission_pct=commission_pct,
            )
            if 'error' in evaluation:
                return {'error': evaluation['error'], 'history': history}

            (
                train_stats,
                test_stats,
                train_trades_all,
                test_trades_all,
                selection_score,
                current_fold_results,
            ) = record_candidate(
                iteration, current_spec, current_rules, evaluation, last_changes,
                parent_label)
            parent_label = iteration

            # Local search
            base_train_pf = float(train_stats.get("profit_factor", 0) or 0)
            run_local_search = (
                local_search_mutations > 0
                and base_train_pf >= LOCAL_SEARCH_MIN_TRAIN_PF
            )
            if local_search_mutations > 0 and not run_local_search:
                emit(
                    f'Local search skipped: TRAIN PF={base_train_pf:.2f} < '
                    f'{LOCAL_SEARCH_MIN_TRAIN_PF:.2f} — no edge to polish yet.'
                )
            if run_local_search:
                refined = self.mutations.local_search(
                    spec=current_spec, rules=current_rules, splits=splits,
                    full_df=full_df, symbol=symbol,
                    initial_capital=initial_capital,
                    commission_pct=commission_pct,
                    n_mutations=local_search_mutations,
                    rejected_fingerprints=rejected_fingerprints,
                    base_train_score=self.scoring.train_score(train_stats),
                    evaluate_func=self._evaluate_spec_on_splits,
                    train_score_func=self.scoring.train_score,
                    spec_fingerprint_func=self._spec_fingerprint,
                    min_train_trades=LOCAL_SEARCH_MIN_TRAIN_TRADES,
                )
                if refined is not None:
                    r_spec, r_eval = refined
                    rejected_fingerprints.add(self._spec_fingerprint(r_spec))
                    label = f'{iteration}-local'
                    emit(f'Local search improved TRAIN-score, fixing {label}.')

                    (
                        train_stats,
                        test_stats,
                        train_trades_all,
                        test_trades_all,
                        selection_score,
                        current_fold_results,
                    ) = record_candidate(
                        label, r_spec, current_rules, r_eval,
                        'Local mutation of numeric parameters.', iteration)

                    current_spec = r_spec
                    parent_label = label

            if iteration >= max_iterations:
                emit('Optimization iteration limit reached.')
                break

            # Hill-climbing
            base_spec = current_spec
            base_rules = current_rules
            base_train_stats = train_stats
            base_test_stats = test_stats
            base_train_trades = train_trades_all
            base_test_trades = test_trades_all
            base_fold_results = current_fold_results

            current_has_sample = self.scoring.has_sample(test_stats, min_test_trades)
            rolled_back = anchor.should_rollback(selection_score, current_has_sample)
            if rolled_back:
                base_spec = anchor.payload['spec']
                parent_label = anchor.label
                base_rules = anchor.payload['rules']
                base_train_stats = anchor.payload['aggregated_train_stats']
                base_test_stats = anchor.payload['aggregated_test_stats']
                base_train_trades = anchor.payload['train_trades']
                base_test_trades = anchor.payload['test_trades']
                base_fold_results = anchor.payload['fold_results']
                emit(
                    f'ROLLBACK to anchor {anchor.label} '
                    f'(score {anchor.score:+.4f}); current {selection_score:+.4f} '
                    f'is worse by more than {anchor.drop_tolerance():.4f}.'
                )

            search_feedback = anchor.verdict(
                current_label=iteration,
                current_score=selection_score,
                changes=last_changes,
                rolled_back=rolled_back,
                current_has_sample=current_has_sample,
            )

            # AI forms the next spec
            summary = self._build_optimization_summary(
                train_stats=base_train_stats,
                test_stats=base_test_stats,
                train_trades=base_train_trades,
                test_trades=base_test_trades,
                iteration=iteration,
                rejected_count=len(rejected_fingerprints),
                history=history,
                fold_results=base_fold_results,
                robust_min_profitable_windows_ratio=robust_min_profitable_windows_ratio,
                robust_min_positive_expectancy_windows_ratio=robust_min_positive_expectancy_windows_ratio,
                robust_min_pf_pass_windows_ratio=robust_min_pf_pass_windows_ratio,
                robust_min_median_window_return_pct=robust_min_median_window_return_pct,
                robust_max_worst_window_return_pct=robust_max_worst_window_return_pct,
                robust_min_stability_score=robust_min_stability_score,
                anchor_label=anchor.label,
                anchor_score=anchor.score,
            )
            summary['search_feedback'] = search_feedback
            emit(f'Iteration {iteration}: AI analyzes results...')

            new_spec = None
            changes_summary = 'AI changed strategy_spec.'
            new_rules_candidate = base_rules
            max_ai_attempts = 3

            retry_instruction = (
                "The previous suggestion was invalid or matched an already "
                "tested one. Make a qualitatively different change."
            )
            for attempt in range(1, max_ai_attempts + 1):
                extra_instruction = "" if attempt == 1 else retry_instruction

                report.section(
                    f"ITERATION {iteration} / AI INPUT DATA",
                    {
                        "base_spec": base_spec,
                        "base_rules": base_rules,
                        "analysis_summary": summary,
                        "rejected_fingerprints": list(rejected_fingerprints),
                        "extra_instruction": extra_instruction,
                    },
                )

                optimization_result = self.ai_client.optimize_strategy(
                    analysis_summary=summary,
                    current_spec=base_spec,
                    current_rules=base_rules,
                    rejected_specs=list(rejected_fingerprints),
                    extra_instruction=extra_instruction,
                )

                report.section(
                    f"ITERATION {iteration} / AI RESPONSE",
                    optimization_result,
                )

                if not optimization_result:
                    continue

                candidate_spec = optimization_result.get('strategy_spec')
                if not candidate_spec:
                    continue

                validation_error = validate_strategy_spec(candidate_spec)
                if validation_error is not None:
                    continue

                candidate_spec = self._inherit_engine_controls(
                    new_spec=candidate_spec, base_spec=base_spec)
                candidate_spec = self._enforce_frozen_entries(
                    candidate_spec, base_spec)
                candidate_spec = self._enforce_exit_corridor(
                    candidate_spec, base_spec)
                candidate_spec = ensure_engine_defaults(candidate_spec)
                # ensure_engine_defaults may erase flags — restore from base
                if base_spec.get("frozen_entries"):
                    candidate_spec["frozen_entries"] = True
                if "exit_corridor" in base_spec:
                    candidate_spec["exit_corridor"] = base_spec["exit_corridor"]

                violation = budget_violation(
                    base_spec, candidate_spec, MAX_CHANGES_PER_ITERATION
                )
                if violation:
                    emit(f'Iteration {iteration}: {violation}')
                    retry_instruction = violation
                    continue

                if self._spec_fingerprint(candidate_spec) in rejected_fingerprints:
                    continue

                new_spec = candidate_spec
                new_rules_candidate = (
                    optimization_result.get('new_rules', base_rules) or base_rules)
                changes_summary = optimization_result.get(
                    'changes_summary', changes_summary)
                break

            # Fallback: programmatic mutation
            if new_spec is None:
                emit('AI did not provide a new spec — applying programmatic mutation.')
                for _ in range(PROGRAM_MUTATION_ATTEMPTS):
                    candidate = ensure_engine_defaults(
                        self.mutations.mutate_one_knob(base_spec))
                    candidate = self._enforce_frozen_entries(
                        candidate, base_spec)
                    candidate = self._enforce_exit_corridor(
                        candidate, base_spec)
                    err = validate_strategy_spec(candidate)
                    if err is not None:
                        emit(f'Fallback: invalid candidate: {err}')
                        continue
                    if self._spec_fingerprint(candidate) in rejected_fingerprints:
                        emit('Fallback: duplicate of already rejected candidate.')
                        continue
                    new_spec = candidate
                    new_rules_candidate = base_rules
                    changes_summary = 'Programmatic mutation of numeric parameters.'
                    break

            if new_spec is None:
                emit('Failed to form a new spec. Optimization stopped.')
                break

            current_spec = new_spec
            current_rules = new_rules_candidate
            last_changes = changes_summary
            emit(f'Iteration {iteration}: new spec accepted.')

        # 5. Holdout validation.
        #    The anchor is the best candidate BY SCORE and already carries the
        #    full payload. When nothing passes the acceptance gate we still
        #    validate it out-of-sample: otherwise the run yields no information
        #    at all. Deployment stays gated on `best`.
        final_candidate = best if best is not None else anchor.payload
        holdout_summary = {
            "enabled": False,
            "reason": "not_run",
            "status": "not_run",
            "passed": False,
            "weak_pass": False,
            "warnings": [],
            "recommendations": [],
        }
        if final_candidate is not None:
            if holdout_meta.get("enabled") and len(holdout_df) > 0:
                emit(
                    f'Final HOLDOUT validation of candidate '
                    f'{final_candidate["iteration"]} '
                    f'({"acceptable" if best is not None else "research only"})...'
                )
                holdout_evaluation = self.holdout.evaluate_spec_on_holdout(
                    spec=final_candidate["spec"],
                    rules=final_candidate["rules"],
                    holdout_df=holdout_df,
                    symbol=symbol,
                    initial_capital=initial_capital,
                    commission_pct=commission_pct,
                )
                if "error" not in holdout_evaluation:
                    holdout_stats = holdout_evaluation.get("stats", {}) or {}
                    holdout_trades = holdout_evaluation.get("trades", []) or []
                    holdout_quality = self.holdout.assess_holdout_quality(holdout_stats)
                    holdout_summary = self.holdout.build_holdout_summary(
                        holdout_stats=holdout_stats,
                        holdout_trades=holdout_trades,
                        holdout_quality=holdout_quality,
                        holdout_meta=holdout_meta,
                        holdout_period=holdout_period,
                        profit_concentration_func=self.scoring.profit_concentration,
                    )
                    emit(
                        f'HOLDOUT: trades={holdout_summary.get("total_trades", 0)}, '
                        f'P&L={holdout_summary.get("return_pct", 0):+.2f}%, '
                        f'Status={holdout_summary.get("status", "failed")}.'
                    )
                else:
                    emit(f'HOLDOUT: error — {holdout_evaluation.get("error")}')
                    holdout_summary = {
                        "enabled": True,
                        "reason": "evaluation_error",
                        "error": holdout_evaluation.get("error"),
                        "status": "failed",
                    }
            final_candidate["holdout_summary"] = holdout_summary

        # 6. Save the best strategy
        holdout_status = holdout_summary.get("status", "not_run")
        holdout_blocks_save = (
            holdout_meta.get("enabled")
            and holdout_status == "failed"
        )
        holdout_is_weak_but_allowed = (
            holdout_meta.get("enabled")
            and holdout_status == "weak_pass"
            and allow_weak_holdout_save
        )
        holdout_is_weak_but_blocked = (
            holdout_meta.get("enabled")
            and holdout_status == "weak_pass"
            and not allow_weak_holdout_save
        )

        if save_best_to_memory and best is not None and not holdout_blocks_save and not holdout_is_weak_but_blocked:
            cm.update_state({'strategy_spec': best['spec']})
            cm.update_rules(best['rules'])
            cm.save()
            bt = best['aggregated_test_stats']
            emit(
                f'Best strategy saved: iteration {best["iteration"]}, '
                f'TEST P&L={bt.get("total_pnl_pct", 0):+.2f}%.'
            )
        elif best is None:
            if final_candidate is None:
                emit('No candidates were evaluated.')
            else:
                emit(
                    f'No strategy passed the requirements. Research candidate '
                    f'{final_candidate["iteration"]} '
                    f'(score {final_candidate["selection_score"]:+.4f}) was '
                    f'validated on holdout but NOT saved.'
                )
        elif holdout_is_weak_but_blocked:
            emit('Best strategy not saved: holdout has weak_pass status.')
        elif holdout_blocks_save:
            emit('Best strategy not saved: holdout not passed.')

        report.section("FINAL / BEST CANDIDATE", final_candidate)
        report.section("FINAL / HOLDOUT", holdout_summary)
        report.section("FINAL / FULL ITERATION HISTORY", history)
        emit(f'Report saved: {report.path}')

        return {
            'history': history,
            'best': best,
            'final_candidate': final_candidate,
            'splits': splits,
            'walk_forward_folds': walk_forward_folds,
            'train_ratio': train_ratio,
            'csv_dir': str(csv_dir),
            'holdout': holdout_summary,
            'report_path': str(report.path),
        }