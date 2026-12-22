"""Compare saved responses using two fallible binary verdict tables.

Before evaluation, fix one rule, two sources, collection procedure and
error limits. Retain the rule pin and bind_intersection policy independently.
Keep each original evaluation JSON and its bind_evaluation role pin.
Apply the rule to the same pairs, blinded to side and to the other table.
Restore dataset order and bind each complete table with bind_verdicts,
the same role pins, rule_pin and max_bad_rows=1. Never select sources or
policies after seeing outputs. Obtain permission to share items and answers
with scorers. max_scores caps score attempts only.

Verify provenance, order, freshness, blinding, judge identities and at most
one erroneous changed row per table independently. Pins cannot attest to
these facts. Errors may overlap. Abstain if the sources interpret the rule
differently, records are incomplete or common errors could exceed either
bound. Results concern this dataset and rule only.
"""

from __future__ import annotations

import hashlib
import json

from omegaprompt.core import judge_objective, judge_verdicts, paired
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeRubric
from omegaprompt.judges.base import Judge

__all__ = ["intersection_bounds", "bind_intersection", "compare_intersection"]

_Pair = tuple[bool, bool]
_Edit = tuple[int, _Pair]
_LOSS = (True, False)
_INVALID = "Invalid intersection input."
_POLICY = b"omegaprompt.intersection.v1/two-correlated/at-most-one-each\0"
_SCENARIO = b"omegaprompt.intersection.v1/conditional-minimum\0"


class _Inconsistent(ValueError):
    """No common table satisfies both error bounds."""


def _delta(pair: _Pair) -> int:
    return pair[1] - pair[0]


def _solve(
    first: list[_Pair], second: list[_Pair],
) -> tuple[int, int, _Edit | None]:
    """Find both extrema and at most one edit attaining the minimum from first."""
    if type(first) is not list or type(second) is not list or len(first) != len(second):
        raise ValueError(_INVALID)
    agreed = drop = rise = 0
    worst = None
    disputed = []
    for i, (a, b) in enumerate(zip(first, second, strict=True)):
        for pair in (a, b):
            if (
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not bool or type(pair[1]) is not bool
            ):
                raise ValueError(_INVALID)
        if a != b:
            # Each dispute consumes at least one error across the two tables.
            if len(disputed) == 2:
                raise _Inconsistent("Inconsistent verdicts.")
            disputed.append(i)
            continue
        d = _delta(a)
        agreed += d
        if d + 1 > drop:
            drop = d + 1
            worst = (i, _LOSS)
        rise = max(rise, 1 - d)

    if not disputed:
        # One shared error can replace a row with any pair.
        return agreed - drop, agreed + rise, worst
    if len(disputed) == 1:
        # Only this row can be wrong. All four pairs are possible here.
        return agreed - 1, agreed + 1, (disputed[0], _LOSS)

    # Two disputes require one correction per table.
    i, j = disputed
    replace_i = agreed + _delta(second[i]) + _delta(first[j])
    replace_j = agreed + _delta(first[i]) + _delta(second[j])
    if replace_i <= replace_j:
        return replace_i, replace_j, (i, second[i])
    return replace_j, replace_i, (j, second[j])


def intersection_bounds(first: list[_Pair], second: list[_Pair]) -> tuple[int, int]:
    """Return sharp bounds on net wins for identically ordered changes.

    Each table may have one incorrect (old_ok, new_ok) pair, including
    both bits. An empty intersection raises ValueError. Runs in linear
    time with constant auxiliary space.
    """
    lower, upper, _ = _solve(first, second)
    return lower, upper


def bind_intersection(
    *,
    dataset: Dataset,
    rubric: JudgeRubric,
    context: dict[str, str],
    rule_pin: str,
    min_gain_bp: int,
    advisory_dimensions: list[str],
) -> str:
    """Commit to the two-source policy before either evaluation.

    Intersection requires an exact built-in dict for context, even when
    bind_objective accepts a dict subclass such as OrderedDict. Use the
    original plain dict from capture_context for each arm. Do not coerce
    untrusted mappings or reconstruct a context after seeing results.
    """
    if type(context) is not dict:
        raise ValueError(_INVALID)
    objective = judge_objective.bind_objective(
        dataset=dataset, rubric=rubric, context=context, rule_pin=rule_pin,
        min_gain_bp=min_gain_bp, advisory_dimensions=advisory_dimensions, max_bad_rows=1,
    )
    return hashlib.sha256(_POLICY + objective.encode("ascii")).hexdigest()


def _rows(payload: str) -> list[dict]:
    saved = json.loads(payload)
    # Paired comparison rejected nonfinite JSON. PromptTarget records one
    # estimate twice. A valid pin can still bind contradictory copies.
    total = saved["estimated_cost_units"]
    nested = saved["metadata"]["estimated_cost_units"]
    if (
        type(total) not in (int, float)
        or type(nested) not in (int, float)
        or total < 0
        or total != nested
    ):
        raise ValueError(_INVALID)
    return saved["item_results"]


def _changes(
    left: str, right: str, dataset: Dataset, first: list[dict], second: list[dict],
) -> tuple[list[str], list[_Pair], list[_Pair]]:
    # Saved replay checked row order. Verdict binding checked row shapes.
    ids, a, b = [], [], []
    for item, old, new, x, y in zip(
        dataset.items, _rows(left), _rows(right), first, second, strict=True,
    ):
        for row in (x, y):
            if row["id"] != item.id or row["left_ok"] is None or row["right_ok"] is None:
                raise ValueError(_INVALID)
        if old["raw_output"] == new["raw_output"]:
            if x["left_ok"] != x["right_ok"] or y["left_ok"] != y["right_ok"]:
                raise ValueError(_INVALID)
            continue
        ids.append(item.id)
        a.append((x["left_ok"], x["right_ok"]))
        b.append((y["left_ok"], y["right_ok"]))
    return ids, a, b


def _defer(reason: str) -> dict:
    return dict(action="DEFER", extra_scores=0, reason=reason)


def compare_intersection(
    left: str,
    right: str,
    *,
    left_pin: str,
    right_pin: str,
    dataset: Dataset,
    rubric: JudgeRubric,
    context: dict[str, str],
    left_judge: Judge | None,
    right_judge: Judge | None,
    min_gain_bp: int,
    max_scores: int,
    rule_pin: str,
    advisory_dimensions: list[str],
    intersection_pin: str,
    first: list[dict],
    second: list[dict],
    first_pin: str,
    second_pin: str,
) -> dict:
    """Require the minimum gain for every feasible truth over the full dataset.

    Use a plain dict context. Include id, left_ok and right_ok for every
    item in both tables, with equal bits within a row for identical answers.
    Require matching nonnegative cost estimates within each saved record.
    Reserve two score calls per change. min_gain_bp ranges from 1 to 10,000.

    Grades and gates are identical across possible truths. Correctness is
    monotone in net gain, so one feasible minimum suffices. Only within this
    scenario does compare_objective use a zero error budget and distinct
    pins. The scenario is never returned as observed evidence. Only
    compare_objective calls scorers and counts attempts.
    """
    spec = dict(dataset=dataset, rubric=rubric, context=context)
    pins = dict(left_pin=left_pin, right_pin=right_pin)
    try:
        saved = paired.compare_saved(left, right, **pins, **spec)
        if saved["action"] == "BLOCK":
            return dict(action="BLOCK", extra_scores=0)
        if saved["action"] == "DEFER":
            return _defer(saved["reason"])
        if saved["action"] not in ("KEEP", "SWITCH"):
            return _defer("invalid_input")

        policy = dict(**spec, min_gain_bp=min_gain_bp, advisory_dimensions=advisory_dimensions)
        if type(intersection_pin) is not str or intersection_pin != bind_intersection(
            **policy, rule_pin=rule_pin,
        ):
            return _defer("invalid_intersection_pin")
        for table, pin in ((first, first_pin), (second, second_pin)):
            if type(pin) is not str or pin != judge_verdicts.bind_verdicts(
                **pins, rule_pin=rule_pin, max_bad_rows=1, verdicts=table,
            ):
                return _defer("invalid_verdict_pin")

        ids, changed_first, changed_second = _changes(left, right, dataset, first, second)
        lower, upper, edit = _solve(changed_first, changed_second)
        required = len(dataset) * min_gain_bp
        if upper * 10_000 < required:
            return _defer("truth_insufficient")
        if lower * 10_000 < required:
            return _defer("truth_unknown")
        if not hasattr(left_judge, "score") or not hasattr(right_judge, "score"):
            return _defer("invalid_judges")

        # Apply the minimizing edit only to the private list of changes.
        if edit is not None:
            index, pair = edit
            changed_first[index] = pair
        scenario = [
            dict(id=key, left_ok=old, right_ok=new)
            for key, (old, new) in zip(ids, changed_first, strict=True)
        ]
        scenario_rule = hashlib.sha256(_SCENARIO + intersection_pin.encode("ascii")).hexdigest()
        conditional = dict(rule_pin=scenario_rule, max_bad_rows=0)
        objective_pin = judge_objective.bind_objective(**policy, **conditional)
        verdict_pin = judge_verdicts.bind_verdicts(**pins, **conditional, verdicts=scenario)
    except _Inconsistent:
        return _defer("inconsistent")
    except Exception:
        return _defer("invalid_input")

    return judge_objective.compare_objective(
        left, right, **pins, **policy, **conditional, objective_pin=objective_pin,
        left_judge=left_judge, right_judge=right_judge, max_scores=max_scores,
        verdicts=scenario, verdict_pin=verdict_pin,
    )
