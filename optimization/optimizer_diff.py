"""
Change budget: how many independent knobs differ between two specs.

WHY
---
When the model changes 8 things at once and the score drops, nothing is
learned: the effect cannot be attributed to any single change. The search
degenerates into a random walk. Limiting an iteration to 1-2 knobs turns
every iteration into a controlled experiment with a readable gradient.

WHAT COUNTS AS ONE KNOB
-----------------------
* stop_loss / take_profit: the ATR multiplier AND its percentage fallback
  are ONE knob (the model normally updates both for consistency);
* every `management` key, every `risk_controls` key;
* one changed / added / removed entry or filter condition;
* a whole added or removed `entry_any` group = ONE knob (one hypothesis).

IGNORED
-------
* `frozen_entries` and `exit_corridor` - restored by the optimizer itself;
* ordering of conditions and of entry_any groups;
* engine defaults: both specs are normalised before comparison, so blocks
  filled by ensure_engine_defaults do not consume the budget.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from strategy_spec import ensure_engine_defaults

MAX_CHANGES_PER_ITERATION = 2
IGNORED_TOP_KEYS = ("frozen_entries", "exit_corridor")


def _norm_value(v: Any) -> Any:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(float(v), 6)
    return v


def _cond_sig(cond: Dict) -> str:
    return json.dumps(cond, sort_keys=True, ensure_ascii=False)


def _cond_label(sig: str) -> str:
    try:
        c = json.loads(sig)
    except Exception:
        return "?"
    key = c.get("value") or c.get("left") or c.get("a") or c.get("ref") or "?"
    return f"{c.get('type')}:{key}"


def _groups(block: Any) -> List[List[str]]:
    """entry and entry_any are normalised to the same shape: list of groups."""
    if not isinstance(block, dict):
        return []
    any_groups = block.get("entry_any")
    if isinstance(any_groups, list) and any_groups:
        return [[_cond_sig(c) for c in g if isinstance(c, dict)] for g in any_groups]
    entry = block.get("entry")
    if isinstance(entry, list) and entry:
        return [[_cond_sig(c) for c in entry if isinstance(c, dict)]]
    return []


def _scalars(spec: Dict) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for side in ("long", "short"):
        block = spec.get(side)
        if not isinstance(block, dict):
            continue
        for name, atr_key, pct_key in (
            ("stop_loss", "stop_loss_atr_mult", "stop_loss_pct"),
            ("take_profit", "take_profit_atr_mult", "take_profit_pct"),
        ):
            if block.get(atr_key) is not None:
                out[f"{side}.{name}"] = ("atr", _norm_value(block[atr_key]))
            elif block.get(pct_key) is not None:
                out[f"{side}.{name}"] = ("pct", _norm_value(block[pct_key]))
        mgmt = block.get("management")
        if isinstance(mgmt, dict):
            for k, v in mgmt.items():
                out[f"{side}.management.{k}"] = _norm_value(v)
    rc = spec.get("risk_controls")
    if isinstance(rc, dict):
        for k, v in rc.items():
            out[f"risk_controls.{k}"] = _norm_value(v)
    return out


def _match_groups(old: List[List[str]], new: List[List[str]]):
    """
    Greedy best-overlap matching, so reordering groups is not a change.

    Leftover old/new groups are then paired POSITIONALLY: a group replaced
    in the same slot is a REWRITE and must be counted per condition.
    Otherwise a full entry rewrite would cost only 2 knobs (one removal +
    one addition) and pass the budget - exactly the failure mode the budget
    exists to block.
    """
    candidates = []
    for i, a in enumerate(old):
        for j, b in enumerate(new):
            overlap = len(set(a) & set(b))
            if overlap > 0:
                candidates.append((-overlap, i, j))
    candidates.sort()

    used_a, used_b, out = set(), set(), []
    for _, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((old[i], new[j]))

    rest_a = [i for i in range(len(old)) if i not in used_a]
    rest_b = [j for j in range(len(new)) if j not in used_b]

    for i, j in zip(rest_a, rest_b):
        out.append((old[i], new[j]))          # rewrite in the same slot
    for i in rest_a[len(rest_b):]:
        out.append((old[i], None))            # genuinely removed group
    for j in rest_b[len(rest_a):]:
        out.append((None, new[j]))            # genuinely added group
    return out


def _count_group(name, old, new, changed, added, removed) -> None:
    if old is None:
        added.append(f"{name}[added group]")
        return
    if new is None:
        removed.append(f"{name}[removed group]")
        return
    sa, sb = set(old), set(new)
    gone, came = sorted(sa - sb), sorted(sb - sa)
    for k in range(max(len(gone), len(came))):
        label = (
            _cond_label(gone[k]) if k < len(gone)
            else _cond_label(came[k])
        )
        changed.append(f"{name}[{label}]")


@dataclass
class SpecDiff:
    changed: List[str] = field(default_factory=list)
    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.changed) + len(self.added) + len(self.removed)

    def names(self) -> List[str]:
        return self.changed + self.added + self.removed

    def describe(self, limit: int = 8) -> str:
        names = self.names()
        if not names:
            return "no changes"
        shown = ", ".join(names[:limit])
        if len(names) > limit:
            shown += f", +{len(names) - limit} more"
        return shown


def spec_diff(base: Dict, candidate: Dict) -> SpecDiff:
    a = ensure_engine_defaults(base if isinstance(base, dict) else {})
    b = ensure_engine_defaults(candidate if isinstance(candidate, dict) else {})
    for key in IGNORED_TOP_KEYS:
        a.pop(key, None)
        b.pop(key, None)

    changed: List[str] = []
    added: List[str] = []
    removed: List[str] = []

    sa, sb = _scalars(a), _scalars(b)
    for key in sorted(set(sa) | set(sb)):
        if key not in sa:
            added.append(key)
        elif key not in sb:
            removed.append(key)
        elif sa[key] != sb[key]:
            changed.append(key)

    for side in ("long", "short"):
        ga = _groups(a.get(side))
        gb = _groups(b.get(side))
        for old, new in _match_groups(ga, gb):
            _count_group(f"{side}.entry", old, new, changed, added, removed)

    fa = [_cond_sig(c) for c in (a.get("filters") or []) if isinstance(c, dict)]
    fb = [_cond_sig(c) for c in (b.get("filters") or []) if isinstance(c, dict)]
    _count_group("filters", fa, fb, changed, added, removed)

    return SpecDiff(changed=changed, added=added, removed=removed)


def budget_violation(
    base: Dict,
    candidate: Dict,
    max_changes: int = MAX_CHANGES_PER_ITERATION,
) -> Optional[str]:
    """None when within budget, otherwise an instruction for the model."""
    diff = spec_diff(base, candidate)
    if diff.count <= max_changes:
        return None
    return (
        f"CHANGE BUDGET EXCEEDED: {diff.count} knobs changed, the limit is "
        f"{max_changes}. Changed: {diff.describe()}. "
        f"Return a spec that changes AT MOST {max_changes} knobs from the base "
        f"and keeps everything else identical. One hypothesis per iteration - "
        f"otherwise the effect cannot be attributed to any single change."
    )