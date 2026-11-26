"""
Scoring and strategy fitness evaluation.
"""

import logging
from typing import Dict, List, Tuple
import math

logger = logging.getLogger(__name__)

# Minimum one-sample t-statistic of TEST expectancy: t = mean / (std / sqrt(n)).
# t >= 2 means the mean trade result is at least 2 standard errors above zero,
# i.e. the edge is not explainable by sampling noise alone.
# NOTE: trades are not perfectly independent (regimes, cooldown clusters), so
# this is an OPTIMISTIC bound. Raise to 2.5-3.0 when many candidates are tested.
MIN_ACCEPT_T_STAT = 2.0

# Weight of the significance term in the ranking score. Calibrated so the
# spread between t=0 and the cap is comparable to the TEST-return term:
# the existing penalties (drawdown, gaps, window stability) and the anchor's
# 0.5 noise band keep their meaning.
T_STAT_SCORE_WEIGHT = 10.0

# t is an OPTIMISTIC bound: trades cluster by regime, and the best of ~40
# candidates is picked on the same TEST. Beyond ~3 extra t adds little
# evidence. The cap is also required for correctness: expectancy_t_stat()
# returns 999.0 for a zero-variance sample, which must not dominate ranking.
T_STAT_SCORE_CAP = 3.0


class OptimizerScoring:
    @staticmethod
    def compute_raw_selection_score_v2(
        *,
        train_stats: Dict,
        test_stats: Dict,
        test_trades: List[Dict],
        profit_concentration_func,
        min_test_trades: int,
    ) -> float:
        """
        Ranking score, aligned with the acceptance gate.

        The gate's binding condition is the significance of TEST expectancy,
        so the main score term is that SAME t-statistic. t already contains
        per-trade edge, sample size and dispersion:
            t = expectancy * sqrt(n) / sigma
        Rewarding n separately double-counted it, and the old cap at 80 made a
        LOSING 84-trade baseline outrank a robust 23-trade candidate with
        expectancy +0.81% (SOLUSDT, run 1).

        Significance is credited only at or above the gate's own
        min_test_trades. Below it the candidate is not deployable, and a tiny
        low-dispersion sample must not buy its way to the top of the ranking.

        Money is represented by TEST return. TRAIN is confirmation only.
        """
        def _safe_return(stats: Dict) -> float:
            r = float(stats.get("return_pct", stats.get("total_pnl_pct", 0.0)) or 0.0)
            return max(-100.0, min(r, 2000.0))

        def _f(stats: Dict, key: str, default: float = 0.0) -> float:
            try:
                return float(stats.get(key, default) or default)
            except Exception:
                return float(default)

        def _i(stats: Dict, key: str, default: int = 0) -> int:
            try:
                return int(stats.get(key, default) or default)
            except Exception:
                return int(default)

        train_return = _safe_return(train_stats)
        test_return = _safe_return(test_stats)

        train_expectancy = _f(
            train_stats, "expectancy_pct", _f(train_stats, "avg_trade_pct", 0.0)
        )
        test_expectancy = _f(
            test_stats, "expectancy_pct", _f(test_stats, "avg_trade_pct", 0.0)
        )
        train_pf = _f(train_stats, "profit_factor", 0.0)
        test_pf = _f(test_stats, "profit_factor", 0.0)
        test_dd = _f(test_stats, "max_drawdown_pct", 0.0)
        train_trades_count = _i(train_stats, "total_trades", 0)
        test_trades_count = _i(test_stats, "total_trades", 0)

        gap_return = min(abs(train_return - test_return), 200.0)
        gap_expectancy = abs(train_expectancy - test_expectancy)
        test_profit_concentration = profit_concentration_func(test_trades)

        score = 0.0

        # 1) Statistical significance of TEST expectancy — the gate's own
        #    metric. No separate trade-count bonus: n enters through t.
        if test_trades_count >= max(1, int(min_test_trades)):
            t_stat = OptimizerScoring.expectancy_t_stat(test_trades)
            score += T_STAT_SCORE_WEIGHT * min(t_stat, T_STAT_SCORE_CAP)

        # 2) Money and payoff on TEST
        score += 0.30 * test_return
        score += 1.5 * (min(test_pf, 2.5) - 1.0)

        # 3) TRAIN — confirmation only
        score += 1.5 * train_expectancy
        score += 0.8 * (min(train_pf, 2.5) - 1.0)
        score += 0.015 * min(train_trades_count, 80)

        # 4) Soft penalties
        score -= 0.30 * max(test_dd - 2.0, 0.0)
        score -= 0.08 * max(gap_return - 10.0, 0.0)
        score -= 4.0 * max(gap_expectancy - 0.15, 0.0)
        score -= 1.5 * max(test_profit_concentration - 0.60, 0.0)

        return round(score, 4)

    @staticmethod
    def expectancy_t_stat(trades: List[Dict]) -> float:
        """
        One-sample t-statistic of the mean trade result against zero.
        t = mean / (std / sqrt(n)), std with ddof=1 (sample std).

        Returns 0.0 when it cannot be estimated (n < 2, or non-positive mean
        with zero variance). Zero variance with a positive mean returns 999.0
        (same convention as profit_factor) so JSON stays valid.
        """
        vals = []
        for t in trades or []:
            # Only real observations count. A missing/non-numeric result is a
            # malformed record, NOT a breakeven trade: zero-filling it would
            # fabricate samples and corrupt n, sigma and therefore t.
            # An explicit 0.0 IS a valid scratch trade and is kept.
            if not isinstance(t, dict):
                continue
            raw = t.get("result_pct", None)
            if raw is None:
                continue
            try:
                v = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isnan(v) or math.isinf(v):
                continue
            vals.append(v)

        n = len(vals)
        if n < 2:
            return 0.0

        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        if var <= 0:
            return 999.0 if mean > 0 else 0.0

        se = math.sqrt(var) / math.sqrt(n)
        if se <= 0:
            return 999.0 if mean > 0 else 0.0
        return round(mean / se, 4)

    @staticmethod
    def has_sample(test_stats: Dict, min_test_trades: int) -> bool:
        """
        The gate's own sample condition, shared by ranking and rollback.
        Below it the edge is not measurable, so the score of such a candidate
        is not comparable with a measurable one.
        """
        return int(test_stats.get("total_trades", 0) or 0) >= int(min_test_trades)    

    @staticmethod
    def acceptance_reasons(
        train_stats: Dict,
        test_stats: Dict,
        test_trades: List[Dict],
        min_test_trades: int,
        min_t_stat: float = MIN_ACCEPT_T_STAT,
    ) -> List[str]:
        """
        Explicit list of FAILED acceptance conditions (empty list = acceptable).
        Single source of truth for the gate: score_and_flags() delegates here,
        and the optimizer shows the same list to the user and to the model,
        so a rejection is never silent.
        """
        def _pf(stats: Dict) -> float:
            # Prefer the unrounded PF; fall back for legacy stats dicts.
            raw = stats.get("profit_factor_raw")
            if raw is None:
                raw = stats.get("profit_factor", 0.0)
            try:
                return float(raw or 0.0)
            except (TypeError, ValueError):
                return 0.0

        train_exp = float(
            train_stats.get("expectancy_pct", train_stats.get("avg_trade_pct", 0.0)) or 0.0
        )
        test_exp = float(
            test_stats.get("expectancy_pct", test_stats.get("avg_trade_pct", 0.0)) or 0.0
        )
        train_pf = _pf(train_stats)
        test_pf = _pf(test_stats)
        n = int(test_stats.get("total_trades", 0) or 0)
        t = OptimizerScoring.expectancy_t_stat(test_trades)

        reasons: List[str] = []
        if not OptimizerScoring.has_sample(test_stats, min_test_trades):
            reasons.append(f"test_trades {n} < {min_test_trades}")
        if train_exp <= 0:
            reasons.append(f"train_expectancy {train_exp:+.4f}% <= 0")
        if test_exp <= 0:
            reasons.append(f"test_expectancy {test_exp:+.4f}% <= 0")
        if train_pf <= 1.0:
            reasons.append(f"train_profit_factor {train_pf:.2f} <= 1.0")
        if test_pf <= 1.0:
            reasons.append(f"test_profit_factor {test_pf:.2f} <= 1.0")
        if t < min_t_stat:
            reasons.append(
                f"test_expectancy_t_stat {t:.2f} < {min_t_stat:.2f} "
                f"(edge not statistically significant on {n} trades)"
            )
        return reasons    

    @staticmethod
    def score_and_flags(
        train_stats: Dict,
        test_stats: Dict,
        test_trades: List[Dict],
        min_test_trades: int,
        profit_concentration_func,
        min_t_stat: float = MIN_ACCEPT_T_STAT,
    ) -> Tuple[float, bool, float, float]:
        """
        Returns: (raw_selection_score, acceptable, train_expectancy, test_expectancy)

        The acceptance gate now also requires TEST expectancy to be
        statistically significant (t >= min_t_stat). Pass min_t_stat=0 to
        restore the previous behaviour.
        """
        train_exp = float(
            train_stats.get("expectancy_pct", train_stats.get("avg_trade_pct", 0.0)) or 0.0
        )
        test_exp = float(
            test_stats.get("expectancy_pct", test_stats.get("avg_trade_pct", 0.0)) or 0.0
        )

        raw_selection_score = OptimizerScoring.compute_raw_selection_score_v2(
            train_stats=train_stats,
            test_stats=test_stats,
            test_trades=test_trades,
            profit_concentration_func=profit_concentration_func,
            min_test_trades=min_test_trades,
        )

        acceptable = not OptimizerScoring.acceptance_reasons(
            train_stats, test_stats, test_trades, min_test_trades, min_t_stat
        )

        return raw_selection_score, acceptable, train_exp, test_exp

    @staticmethod
    def train_score(train_stats: Dict) -> float:
        """Score on TRAIN for local search."""
        trades = int(train_stats.get('total_trades', 0) or 0)
        if trades == 0:
            return -999.0
        total_pnl = float(train_stats.get('total_pnl_pct', 0) or 0)
        drawdown = float(train_stats.get('max_drawdown_pct', 0) or 0)
        return total_pnl - 0.5 * drawdown

    @staticmethod
    def profit_concentration(trades: List[Dict]) -> float:
        """
        Share of the largest profitable trade in total profit (0..1).

        High value (e.g. > 0.5) means all profit depends on one or two trades —
        a statistically unreliable strategy.
        """
        profits = [
            float(t.get("result_pct", 0))
            for t in trades
            if float(t.get("result_pct", 0)) > 0
        ]
        total = sum(profits)
        if total <= 0:
            return 0.0
        return round(max(profits) / total, 3)

    @staticmethod
    def merge_stats(
        stats_list: List[Dict],
        trades_all: List[Dict],
    ) -> Dict:
        """
        Calculates aggregated statistics on combined trades.

        Return and max drawdown are averaged across windows:
        each walk-forward window has its own virtual capital,
        so summing return_pct between windows is incorrect.
        """
        if not stats_list:
            return {
                'total_trades': 0,
                'win_rate': 0.0,
                'total_pnl_pct': 0.0,
                'return_pct': 0.0,
                'max_drawdown_pct': 0.0,
                'profit_factor': 0.0,
                'profit_factor_raw': 0.0,
                'avg_trade_pct': 0.0,
                'expectancy_pct': 0.0,
                'avg_win_pct': 0.0,
                'avg_loss_pct': 0.0,
                'long_trades': 0,
                'short_trades': 0,
            }

        total_trades = len(trades_all)

        wins = [
            trade for trade in trades_all
            if trade.get('result_pct', 0) > 0
        ]

        losses = [
            trade for trade in trades_all
            if trade.get('result_pct', 0) <= 0
        ]

        total_pnl = sum(
            trade.get('result_pct', 0)
            for trade in trades_all
        )

        gross_profit = sum(
            trade.get('result_pct', 0)
            for trade in wins
        )

        gross_loss = abs(sum(
            trade.get('result_pct', 0)
            for trade in losses
        ))

        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = 10.0
        else:
            profit_factor = 0.0

        expectancy = (
            total_pnl / total_trades
            if total_trades > 0
            else 0.0
        )

        avg_win = (
            sum(trade.get('result_pct', 0) for trade in wins) / len(wins)
            if wins
            else 0.0
        )

        avg_loss = (
            abs(sum(trade.get('result_pct', 0) for trade in losses)) / len(losses)
            if losses
            else 0.0
        )

        # Compound return of consecutive windows instead of averaging:
        # TEST windows go chronologically one after another.
        compounded = 1.0
        for stat in stats_list:
            compounded *= 1.0 + float(stat.get('return_pct', 0) or 0) / 100.0
        total_return = (compounded - 1.0) * 100.0

        # Worst drawdown among windows is more honest than average.
        worst_drawdown = max(
            float(stat.get('max_drawdown_pct', 0) or 0)
            for stat in stats_list
        )

        return {
            'total_trades': total_trades,
            'win_rate': round(
                len(wins) / total_trades * 100,
                1,
            ) if total_trades > 0 else 0.0,
            'total_pnl_pct': round(total_pnl, 2),
            'return_pct': round(total_return, 2),
            'max_drawdown_pct': round(worst_drawdown, 2),
            'profit_factor': round(profit_factor, 2),
            # Unrounded PF for the acceptance gate: round(1.004, 2) == 1.0 and
            # `> 1.0` would reject a genuinely profitable candidate.
            'profit_factor_raw': profit_factor,
            'avg_trade_pct': round(expectancy, 4),
            'expectancy_pct': round(expectancy, 4),
            'avg_win_pct': round(avg_win, 4),
            'avg_loss_pct': round(avg_loss, 4),
            'long_trades': sum(
                1 for trade in trades_all
                if trade.get('direction') == 'long'
            ),
            'short_trades': sum(
                1 for trade in trades_all
                if trade.get('direction') == 'short'
            ),
        }