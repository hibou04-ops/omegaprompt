"""Opt-in margin check for a saved prompt switch under two scoring functions."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from fractions import Fraction

from omegaprompt.core.paired import _encode, compare_saved
from omegaprompt.domain.dataset import Dataset, DatasetItem
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.judges.base import Judge, JudgeError, JudgeOutcome

_SCHEMA = "omegaprompt.margin.v1"


class _Scale:
    """Express all passing grades in the same exact integer units as paired."""

    def __init__(self, rubric: JudgeRubric) -> None:
        self.gates = {g.name for g in rubric.hard_gates}
        weights = {d.name: Fraction(str(d.weight)) for d in rubric.dimensions}
        total = sum(weights.values())
        steps = {
            d.name: weights[d.name] / total / (d.scale[1] - d.scale[0])
            for d in rubric.dimensions
        }
        self.full = math.lcm(*(step.denominator for step in steps.values()))
        self.axes = {
            d.name: (*d.scale, int(steps[d.name] * self.full))
            for d in rubric.dimensions
        }

    def points(self, scores: object, gates: object) -> int:
        # Check even zero-weight dimensions. Mutated results can bypass model
        # validation, and equality alone would let True substitute for 1.
        if (
            type(gates) is not dict
            or gates.keys() != self.gates
            or any(type(k) is not str or v is not True for k, v in gates.items())
            or type(scores) is not dict
            or scores.keys() != self.axes.keys()
            or any(type(k) is not str for k in scores)
        ):
            raise JudgeError("Incomplete grades or failed gates.")
        points = 0
        for name, (lo, hi, step) in self.axes.items():
            value = scores[name]
            if type(value) is not int or not lo <= value <= hi:
                raise JudgeError("Invalid grade.")
            points += (value - lo) * step
        return points


def _unchanged(
    given: DatasetItem | JudgeRubric, original: DatasetItem | JudgeRubric
) -> bool:
    # Model equality alone misses changes like 1 -> True in nested metadata.
    return given == original and _encode(
        given.model_dump(mode="python", warnings="error")
    ) == _encode(original.model_dump(mode="python", warnings="error"))


def compare_margin(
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
    early_stop: bool = False,
) -> dict:
    """Require the saved gain and both within-judge gains to meet a minimum.

    This screens for preference robustness given the two supplied judges.
    It does not prove identity, causality, or statistical significance.
    Verify judge identities independently and obtain permission first. This
    can send saved answers and their items to both scorers if they are remote.
    Answers are never regenerated.

    min_gain_bp is an inclusive threshold of 1 to 10,000 basis points. Reserve
    two calls per changed answer. max_scores caps score invocations, including
    errors, and does not limit retries or fees inside a scorer. The new judge
    scores the old answers first. A shortfall skips the reverse direction.

    early_stop must be a bool. By default a judge finishes its pass unless
    scoring fails. With early_stop=True, check both judges' attainable gains
    before scoring and after each valid grade. Defer early only if the best
    possible remaining grades would leave either judge strictly below the
    minimum. The full budget is still required. A SWITCH always uses both
    calls per changed answer, and a late failure can cost just as much.

    Example with a 50 basis point minimum and budget for every row::

        decision = compare_margin(
            left, right, left_pin=left_pin, right_pin=right_pin,
            dataset=dataset, rubric=rubric, context=context,
            left_judge=old_judge, right_judge=new_judge,
            min_gain_bp=50, max_scores=2 * len(dataset), early_stop=True,
        )

    Any reported gain is the original paired gain. Identical answers count
    as zero change for each judge and remain in both mean denominators.
    """
    decision = compare_saved(
        left,
        right,
        left_pin=left_pin,
        right_pin=right_pin,
        dataset=dataset,
        rubric=rubric,
        context=context,
    )
    if decision["action"] != "SWITCH":
        return dict(decision, schema=_SCHEMA, extra_scores=0)

    attempts = 0

    def defer(reason: str) -> dict:
        return dict(schema=_SCHEMA, action="DEFER", reason=reason, extra_scores=attempts)

    if type(min_gain_bp) is not int or not 1 <= min_gain_bp <= 10_000:
        return defer("Invalid minimum margin.")
    if type(early_stop) is not bool:
        return defer("Invalid early stop option.")

    # Replay established row order and score consistency. The baseline may
    # still have failed gates, and paired's reported float can round to a tie.
    old = json.loads(left)["item_results"]
    new = json.loads(right)["item_results"]
    scale = _Scale(rubric)
    required = Fraction(min_gain_bp * len(old) * scale.full, 10_000)

    def stored_points(rows: list[dict]) -> list[int]:
        return [
            scale.points(row["judge"]["scores"], row["judge"].get("gate_results"))
            for row in rows
        ]

    try:
        old_points = stored_points(old)
        new_points = stored_points(new)
    except JudgeError:
        return defer("Stored grades or gates did not pass.")
    if sum(new_points) - sum(old_points) < required:
        return defer("Stored improvement below minimum.")

    changed = [
        i
        for i, (a, b) in enumerate(zip(old, new, strict=True))
        if a["raw_output"] != b["raw_output"]
    ]
    if not changed:
        return defer("No changed answers.")
    if type(max_scores) is not int or max_scores < 2 * len(changed):
        return defer("Full two-way scoring budget required.")
    if left_judge is None or right_judge is None or left_judge is right_judge:
        return defer("Two separately supplied judges required.")

    def rescore(score: Callable[..., JudgeOutcome], i: int, answer: str) -> int:
        nonlocal attempts
        original = dataset.items[i]
        item = original.model_copy(deep=True)
        criteria = rubric.model_copy(deep=True)
        attempts += 1
        outcome = score(rubric=criteria, item=item, target_response=answer)
        if not _unchanged(item, original) or not _unchanged(criteria, rubric):
            raise JudgeError("Scoring inputs changed.")
        if (
            not isinstance(outcome, JudgeOutcome)
            or type(outcome.degraded_capabilities) is not list
            or outcome.degraded_capabilities
            or not isinstance(outcome.result, JudgeResult)
        ):
            raise JudgeError("Missing or degraded outcome.")
        return scale.points(outcome.result.scores, outcome.result.gate_results)

    try:
        forward, reverse = right_judge.score, left_judge.score
        if not callable(forward) or not callable(reverse):
            return defer("Both scoring methods must be available.")

        # The new judge could give every old answer zero points, and the
        # old judge could give every new answer full points. Each valid
        # score removes only the gap from that optimum. Once a direction
        # is complete its bound equals its actual total gain.
        new_bound = sum(new_points[i] for i in changed)
        old_bound = sum(scale.full - old_points[i] for i in changed)
        if early_stop and min(new_bound, old_bound) < required:
            return defer("Minimum improvement is unattainable.")

        for i in changed:
            new_bound -= rescore(forward, i, old[i]["raw_output"])
            if early_stop and new_bound < required:
                break
        if new_bound < required:
            return defer("New judge improvement below minimum.")

        for i in changed:
            old_bound -= scale.full - rescore(reverse, i, new[i]["raw_output"])
            if early_stop and old_bound < required:
                break
        if old_bound < required:
            return defer("Old judge improvement below minimum.")
    except Exception:
        # Adapter failures may contain saved answers or other private data.
        return defer("Crossed scoring failed or was invalid.")
    return dict(decision, schema=_SCHEMA, extra_scores=attempts)
