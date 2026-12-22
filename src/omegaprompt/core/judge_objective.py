"""Opt-in correctness comparison with a predeclared set of advisory scores.

Before either evaluation, fix a trusted binary rule, the maximum number of
incorrectly labelled rows and the policy. Keep the rule pin and the result of
bind_objective independently. Retain each role's bind_evaluation pin when its
PromptTarget runs. Have an external verifier apply the same rule blinded to
side, then unblind and retain a separate bind_verdicts pin for the evidence.

Pins cannot establish identity, timing, authenticity, blinding or the error
bound. A SWITCH certifies only this policy on the supplied dataset. It makes
no claim about open-ended semantic quality or the compare_verified margin.
Obtain permission before scoring as judges may transmit items and answers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

from omegaprompt.core import judge_verdicts, paired
from omegaprompt.core.judge_anchor import _dataset_rows, _nonblank
from omegaprompt.core.judge_margin import _Scale, _unchanged
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import Dimension, HardGate, JudgeResult, JudgeRubric
from omegaprompt.judges.base import Judge, JudgeError, JudgeOutcome

__all__ = ["bind_objective", "compare_objective"]

_SCHEMA = "omegaprompt.objective.v1"


def _fields(obj, model: type) -> dict:
    if (
        type(obj) is not model
        or vars(obj).keys() != model.model_fields.keys()
        or obj.model_extra is not None
    ):
        raise ValueError
    return vars(obj)


def _dimension_names(rubric: JudgeRubric) -> set[str]:
    _fields(rubric, JudgeRubric)
    if (
        type(rubric.dimensions) is not list
        or type(rubric.hard_gates) is not list
        or not rubric.hard_gates
    ):
        raise ValueError
    # Revalidate raw fields, since existing model instances can be mutated
    # and model_validate on an instance can skip nested validation.
    JudgeRubric.model_validate(
        dict(
            dimensions=[_fields(d, Dimension) for d in rubric.dimensions],
            hard_gates=[_fields(g, HardGate) for g in rubric.hard_gates],
        ),
        strict=True,
    )
    if any(not _nonblank(g.name) for g in rubric.hard_gates):
        raise ValueError
    for d in rubric.dimensions:
        if (
            not _nonblank(d.name)
            or type(d.weight) not in (int, float)
            or d.weight <= 0
            or any(type(endpoint) is not int for endpoint in d.scale)
        ):
            raise ValueError
    return {d.name for d in rubric.dimensions}


def bind_objective(
    *,
    dataset: Dataset,
    rubric: JudgeRubric,
    context: dict[str, str],
    rule_pin: str,
    max_bad_rows: int,
    min_gain_bp: int,
    advisory_dimensions: list[str],
) -> str:
    """Commit before evaluation to all inputs and the objective gain threshold.

    List at least one dimension by exact name. Order within this set is
    immaterial. Only these dimensions waive the nondecrease requirement.
    All scores must still be valid and all hard gates must pass.
    """
    try:
        judge_verdicts._check_budget(max_bad_rows)
        if (
            not judge_verdicts._valid_pin(rule_pin)
            or type(min_gain_bp) is not int
            or not 1 <= min_gain_bp <= 10_000
            or type(advisory_dimensions) is not list
            or not advisory_dimensions
            or not all(map(_nonblank, advisory_dimensions))
        ):
            raise ValueError
        names = _dimension_names(rubric)
        advisory = set(advisory_dimensions)
        if len(advisory) != len(advisory_dimensions) or not advisory <= names:
            raise ValueError
        # Check original metadata and extras before paired serializes them.
        rows = _dataset_rows(dataset)
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError

        policy = paired._encode({
            "schema": _SCHEMA,
            "rule_pin": rule_pin,
            "max_bad_rows": hex(max_bad_rows),
            "min_gain_bp": min_gain_bp,
            "advisory_dimensions": sorted(advisory),
        })
        # Canonical JSON escapes embedded newlines, so the boundary is unique.
        digest = hashlib.sha256(policy + b"\n")
        digest.update(paired._material(dataset, rubric, context))
        return digest.hexdigest()
    except Exception:
        raise ValueError("Invalid objective policy or evaluation inputs.") from None


def _truth_veto(
    left: str, right: str, dataset: Dataset, verdicts: list[dict],
    max_bad_rows: int, min_gain_bp: int,
) -> str | None:
    observations = judge_verdicts._observations(left, right, dataset, verdicts)
    lower, upper = judge_verdicts.verdict_bounds(observations, max_bad_rows=max_bad_rows)
    required = len(dataset) * min_gain_bp
    if upper * 10_000 < required:
        return "truth_insufficient"
    if lower * 10_000 < required:
        return "truth_unknown"
    return None


def _stored(judge: dict, scale: _Scale) -> dict[str, int]:
    # Reuse margin's complete grade and gate validation, ignoring its sum.
    scale.points(judge["scores"], judge["gate_results"])
    return judge["scores"]


def compare_objective(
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
    objective_pin: str,
    advisory_dimensions: list[str],
) -> dict:
    """Consider saved KEEP and SWITCH outcomes under the pinned policy only.

    The guaranteed net correctness gain must meet min_gain_bp in basis
    points over the full dataset. Each protected dimension must separately
    hold or improve its total across saved grades and under each judge.
    Each erroneous row can invalidate both verdicts. Omitted changed pairs
    are unknown. Identical outputs count only toward the denominator and
    the stored grade comparison. Reserve two score calls per change, even
    if every dimension is advisory. Failed attempts count against max_scores.
    """
    attempts = 0

    def defer(reason: str) -> dict:
        return dict(action="DEFER", extra_scores=attempts, reason=reason)

    spec = dict(dataset=dataset, rubric=rubric, context=context)
    try:
        saved = paired.compare_saved(
            left, right, left_pin=left_pin, right_pin=right_pin, **spec,
        )
        if saved["action"] == "BLOCK":
            return dict(action="BLOCK", extra_scores=0)
        if saved["action"] == "DEFER":
            return defer(saved["reason"])
        if saved["action"] not in ("KEEP", "SWITCH"):
            return defer("invalid_input")

        if type(objective_pin) is not str or objective_pin != bind_objective(
            **spec, rule_pin=rule_pin, max_bad_rows=max_bad_rows,
            min_gain_bp=min_gain_bp, advisory_dimensions=advisory_dimensions,
        ):
            return defer("invalid_objective_pin")
        if type(verdict_pin) is not str or verdict_pin != judge_verdicts.bind_verdicts(
            left_pin=left_pin, right_pin=right_pin, rule_pin=rule_pin,
            max_bad_rows=max_bad_rows, verdicts=verdicts,
        ):
            return defer("invalid_verdict_pin")
        veto = _truth_veto(left, right, dataset, verdicts, max_bad_rows, min_gain_bp)
        if veto:
            return defer(veto)

        old = json.loads(left)["item_results"]
        new = json.loads(right)["item_results"]
        changed = [
            i for i, (a, b) in enumerate(zip(old, new, strict=True))
            if a["raw_output"] != b["raw_output"]
        ]
        if type(max_scores) is not int or max_scores < 2 * len(changed):
            return defer("invalid_score_budget")
        if left_judge is None or right_judge is None or left_judge is right_judge:
            return defer("invalid_judges")
        forward, reverse = right_judge.score, left_judge.score
        if not callable(forward) or not callable(reverse):
            return defer("invalid_judges")

        scale = _Scale(rubric)
        baseline = [_stored(row["judge"], scale) for row in old]
        candidate = [_stored(row["judge"], scale) for row in new]
        advisory = set(advisory_dimensions)
        protected = [d for d in rubric.dimensions if d.name not in advisory]
        right_bound, left_bound = {}, {}
        for d in protected:
            key = d.name
            lo, hi = d.scale
            if sum(row[key] for row in candidate) < sum(row[key] for row in baseline):
                return defer("stored_loss")
            # Best possible gains start nonnegative for valid grades. Each
            # call replaces one optimistic endpoint with its actual grade.
            right_bound[key] = sum(candidate[i][key] - lo for i in changed)
            left_bound[key] = sum(hi - baseline[i][key] for i in changed)
    except Exception:
        return defer("invalid_input")

    def rescore(score: Callable[..., JudgeOutcome], i: int, answer: str) -> dict[str, int]:
        nonlocal attempts
        original = dataset.items[i]
        item = original.model_copy(deep=True)
        criteria = rubric.model_copy(deep=True)
        attempts += 1
        outcome = score(rubric=criteria, item=item, target_response=answer)
        if (
            not _unchanged(item, original)
            or not _unchanged(criteria, rubric)
            or type(outcome) is not JudgeOutcome
            or type(outcome.degraded_capabilities) is not list
            or outcome.degraded_capabilities
            or type(outcome.result) is not JudgeResult
        ):
            raise JudgeError("Invalid reciprocal score.")
        scale.points(outcome.result.scores, outcome.result.gate_results)
        return outcome.result.scores

    try:
        for i in changed:
            grades = rescore(forward, i, old[i]["raw_output"])
            for d in protected:
                right_bound[d.name] -= grades[d.name] - d.scale[0]
                if right_bound[d.name] < 0:
                    return defer("right_loss")
        for i in changed:
            grades = rescore(reverse, i, new[i]["raw_output"])
            for d in protected:
                left_bound[d.name] -= d.scale[1] - grades[d.name]
                if left_bound[d.name] < 0:
                    return defer("left_loss")
    except Exception:
        return defer("invalid_scoring")
    return dict(action="SWITCH", extra_scores=attempts)
