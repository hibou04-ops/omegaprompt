"""Opt-in check of saved SWITCH decisions using both original scoring functions."""

from __future__ import annotations

import json

from omegaprompt.core.paired import _encode, compare_saved
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.judges.base import Judge, JudgeOutcome

_SCHEMA = "omegaprompt.crossed.v1"


def _matches(outcome: JudgeOutcome, recorded: dict) -> bool:
    # Free-form notes and usage do not affect grades. A boolean must never
    # equal grade 1 even if an adapter mutated the parsed JudgeResult.
    if (
        not isinstance(outcome, JudgeOutcome)
        or type(outcome.degraded_capabilities) is not list
    ):
        return False
    if outcome.degraded_capabilities or not isinstance(outcome.result, JudgeResult):
        return False
    for key, expected_type in (("scores", int), ("gate_results", bool)):
        actual = getattr(outcome.result, key)
        if type(actual) is not dict or any(
            type(k) is not str or type(v) is not expected_type
            for k, v in actual.items()
        ):
            return False
        if actual != recorded.get(key, {}):
            return False
    return True


def compare_crossed(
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
    max_scores: int,
) -> dict:
    """Check the two saved answers per item using the opposite judges.

    Use only with separately verified, reproducible scoring functions and
    permission to pass each answer and its item to the opposite judge.
    max_scores caps method invocations, not provider retries, tokens or fees.
    Identical answers already scored by both judges need no new calls.
    No target responses are regenerated. Disagreement or missing evidence
    defers the switch; agreement does not establish deployment identity.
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
    attempts = 0

    def defer(reason: str) -> dict:
        return dict(
            schema=_SCHEMA, action="DEFER", reason=reason, extra_scores=attempts
        )

    if decision["action"] != "SWITCH":
        return dict(decision, schema=_SCHEMA, extra_scores=0)
    # Both runs have passed strict replay, including ID and order checks.
    # Identical answers already provide both grades. Check all such anchors
    # before authorizing even the first potentially costly invocation.
    arms = [json.loads(raw)["item_results"] for raw in (left, right)]
    changed = []
    for index, (a, b) in enumerate(zip(*arms, strict=True)):
        if a["raw_output"] != b["raw_output"]:
            changed.append(index)
        elif any(
            a["judge"].get(k, {}) != b["judge"].get(k, {})
            for k in ("scores", "gate_results")
        ):
            return defer("Identical answers received different grades.")
    if not changed:
        return defer("No changed answers.")
    if type(max_scores) is not int or max_scores < 2 * len(changed):
        return defer("Full two-way scoring budget required.")
    if left_judge is None or right_judge is None or left_judge is right_judge:
        return defer("Two separately supplied judges required.")
    try:
        forward, reverse = right_judge.score, left_judge.score
        if not callable(forward) or not callable(reverse):
            return defer("Both scoring methods must be available.")
        # Isolate each callback from the caller and from all later checks.
        items = dataset.model_copy(deep=True).items
        spec = rubric.model_copy(deep=True)
        original_spec = _encode(spec.model_dump(mode="python", warnings="error"))
        # Interleave directions so either kind of systematic change can
        # stop the process on the first affected item.
        for index in changed:
            item = items[index]
            for rows, score in zip(arms, (forward, reverse), strict=True):
                row = rows[index]
                question = item.model_copy(deep=True)
                criteria = spec.model_copy(deep=True)
                attempts += 1
                outcome = score(
                    rubric=criteria, item=question, target_response=row["raw_output"]
                )
                if (
                    question != item
                    or criteria != spec
                    or _encode(question.model_dump(mode="python", warnings="error"))
                    != _encode(item.model_dump(mode="python", warnings="error"))
                    or _encode(criteria.model_dump(mode="python", warnings="error"))
                    != original_spec
                ):
                    return defer("Scoring inputs changed.")
                if not _matches(outcome, row["judge"]):
                    return defer("Crossed grades disagree or are incomplete.")
    except Exception:
        # Adapter errors may contain user data. Never retry or expose their text.
        return defer("Crossed scoring unavailable.")
    return dict(decision, schema=_SCHEMA, extra_scores=attempts)
