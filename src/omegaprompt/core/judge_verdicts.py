"""Opt-in verification of the two observed answers under one binary rule.

Use judge_anchor when exhaustive answer keys can be fixed in advance. For
open answers, predeclare the external rule and a bound on erroneous rows
before evaluation. Retain both role-specific evaluation pins independently.
Have an independent verifier apply the same rule to the saved answers,
blinded to side or using a deterministic check. Unblind the results, bind
them once and store the verdict pin separately from the verdicts.

For example, for two route requests with many possible valid itineraries::

    import hashlib
    from omegaprompt.core.paired import bind_evaluation
    from omegaprompt.core.judge_verdicts import bind_verdicts, compare_verified

    # Before either evaluation, fix the route checker, inputs and fault bound.
    rule_pin = hashlib.sha256(rule_bytes).hexdigest()
    max_bad_rows = 0
    spec = dict(dataset=dataset, rubric=rubric, context=context)
    left = old_target.evaluate(old_params, use_cache=False).model_dump_json()
    left_pin = bind_evaluation(left, role="left", **spec)
    right = new_target.evaluate(new_params, use_cache=False).model_dump_json()
    right_pin = bind_evaluation(right, role="right", **spec)

    # After independent verification and unblinding, one side is still unknown.
    evidence = dict(
        left_pin=left_pin, right_pin=right_pin, rule_pin=rule_pin,
        max_bad_rows=max_bad_rows, verdicts=[
            dict(id="route-1", left_ok=False, right_ok=True),
            dict(id="route-2", left_ok=None, right_ok=True),
        ],
    )
    verdict_pin = bind_verdicts(**evidence)
    # Later, use the separately retained pins.
    decision = compare_verified(
        left, right, **spec, **evidence, verdict_pin=verdict_pin,
        left_judge=old_target.judge, right_judge=new_target.judge,
        min_gain_bp=50, max_scores=2 * len(dataset),
    )

Pins check integrity only. The caller must establish verifier authenticity,
blinding, the rule's validity and the error bound. The result cannot establish
open-world correctness, model identity or generalization. Existing scorers
may transmit items and saved answers to providers. Obtain permission first.
"""

from __future__ import annotations

import hashlib
import json
import re

from omegaprompt.core import paired
from omegaprompt.core.judge_margin import compare_margin
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeRubric
from omegaprompt.judges.base import Judge

__all__ = ["bind_verdicts", "verdict_bounds", "compare_verified"]

_Observation = tuple[bool | None, bool | None]


def _valid_pin(value: object) -> bool:
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _valid_id(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _check_budget(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Invalid row budget.")


def _check_bits(left: object, right: object) -> None:
    for bit in (left, right):
        if bit is not None and type(bit) is not bool:
            raise ValueError("Expected binary verdicts or unknowns.")


def bind_verdicts(
    *,
    left_pin: str,
    right_pin: str,
    rule_pin: str,
    verdicts: list[dict],
    max_bad_rows: int,
) -> str:
    """Bind the ordered evidence, both evaluation roles, rule and full budget.

    Omit unverified rows or use None for either unknown side. ID spelling
    and row order are significant. Dictionary key order is immaterial.
    """
    _check_budget(max_bad_rows)
    if not all(map(_valid_pin, (left_pin, right_pin, rule_pin))) or left_pin == right_pin:
        raise ValueError("Invalid evaluation or rule pins.")
    if type(verdicts) is not list:
        raise ValueError("Expected a verdict list.")
    seen = set()
    for row in verdicts:
        if (
            type(row) is not dict
            or any(type(key) is not str for key in row)
            or row.keys() != {"id", "left_ok", "right_ok"}
            or not _valid_id(row["id"])
            or row["id"] in seen
        ):
            raise ValueError("Invalid or duplicate verdict row.")
        seen.add(row["id"])
        _check_bits(row["left_ok"], row["right_ok"])

    # Hex avoids Python's decimal digit limit even for an oversized budget.
    record = dict(
        schema="omegaprompt.verdicts.v1", left_pin=left_pin, right_pin=right_pin,
        rule_pin=rule_pin, max_bad_rows=hex(max_bad_rows), verdicts=verdicts,
    )
    # Preserve exact Python ID spelling, even for surrogate code points.
    data = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8", "surrogatepass")).hexdigest()


def verdict_bounds(
    observations: list[_Observation], *, max_bad_rows: int
) -> tuple[int, int]:
    """Return sharp bounds on net correct answers across changed pairs.

    Supply one (left_ok, right_ok) tuple per change, including (None, None)
    for missing evidence. Unknown bits are unrestricted. An erroneous row
    frees both bits at a cost of one. No independence assumption is needed.
    Time is linear and auxiliary space is constant.
    """
    _check_budget(max_bad_rows)
    if type(observations) is not list:
        raise ValueError("Expected an observation list.")
    budget = min(max_bad_rows, len(observations))
    lower = upper = 0
    drops = [0, 0, 0]
    rises = [0, 0, 0]
    for pair in observations:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("Expected an observation pair.")
        left, right = pair
        _check_bits(left, right)
        lo = (right is True) - (left is not False)
        hi = (right is not False) - (left is True)
        lower += lo
        upper += hi
        # Freeing this row can move its endpoints to -1 and +1 respectively.
        drops[lo + 1] += 1
        rises[1 - hi] += 1

    def impact(counts: list[int]) -> int:
        # For each endpoint separately, take two-point moves before singles.
        doubles = min(budget, counts[2])
        return 2 * doubles + min(budget - doubles, counts[1])

    return lower - impact(drops), upper + impact(rises)


def _observations(
    left: str, right: str, dataset: Dataset, verdicts: list[dict]
) -> list[_Observation]:
    # compare_saved already replayed both JSON records, rejecting duplicate keys.
    old = json.loads(left)["item_results"]
    new = json.loads(right)["item_results"]
    labels = {row["id"]: (row["left_ok"], row["right_ok"]) for row in verdicts}
    seen = set()
    changed = []
    for item, a, b in zip(dataset.items, old, new, strict=True):
        key = item.id
        before, after = a["raw_output"], b["raw_output"]
        if (
            not _valid_id(key)
            or key in seen
            or a["item_id"] != key
            or b["item_id"] != key
            or type(before) is not str
            or type(after) is not str
        ):
            raise ValueError("Invalid saved pair.")
        seen.add(key)
        x, y = labels.get(key, (None, None))
        if before != after:
            changed.append((x, y))
        elif x is not None and y is not None and x != y:
            raise ValueError("Conflicting verdicts for identical answers.")
    if not labels.keys() <= seen:
        raise ValueError("Unmatched verdict.")
    return changed


def _defer(reason: str) -> dict:
    return {"action": "DEFER", "extra_scores": 0, "reason": reason}


def compare_verified(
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
    verdicts: list[dict],
    verdict_pin: str,
    rule_pin: str,
    max_bad_rows: int,
) -> dict:
    """Require guaranteed correctness gain before the full two-judge margin.

    Both checks use the inclusive threshold of 1 to 10,000 basis points over
    the whole dataset. Identical outputs contribute zero and consume no fault
    budget. A shortfall even at the upper bound gives truth_insufficient.
    A shortfall only at the lower bound gives truth_unknown. Only compare_margin
    may invoke scorers, with early stopping and the original score budget.
    """
    pair = dict(
        left_pin=left_pin, right_pin=right_pin, dataset=dataset,
        rubric=rubric, context=context,
    )
    try:
        decision = paired.compare_saved(left, right, **pair)
        if decision["action"] == "SWITCH":
            if type(min_gain_bp) is not int or not 1 <= min_gain_bp <= 10_000:
                return _defer("invalid_threshold")
            if not _valid_pin(verdict_pin) or verdict_pin != bind_verdicts(
                left_pin=left_pin, right_pin=right_pin, rule_pin=rule_pin,
                verdicts=verdicts, max_bad_rows=max_bad_rows,
            ):
                return _defer("invalid_verdict_pin")
            changed = _observations(left, right, dataset, verdicts)
            lower, upper = verdict_bounds(changed, max_bad_rows=max_bad_rows)
            required = min_gain_bp * len(dataset)
            if upper * 10_000 < required:
                return _defer("truth_insufficient")
            if lower * 10_000 < required:
                return _defer("truth_unknown")
            decision = compare_margin(
                left, right, **pair, left_judge=left_judge, right_judge=right_judge,
                min_gain_bp=min_gain_bp, max_scores=max_scores, early_stop=True,
            )
    except Exception:
        # Replay or validation can fail before scoring. compare_margin handles
        # scorer failures itself and reports the failed attempt in its count.
        return _defer("invalid_input")

    result = {"action": decision["action"], "extra_scores": decision.get("extra_scores", 0)}
    if result["action"] == "DEFER":
        result["reason"] = decision["reason"]
    return result
