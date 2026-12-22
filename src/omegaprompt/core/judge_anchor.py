"""Opt-in veto for saved prompt switches on exact-answer tasks.

There are two independent hurdles: improvement in exact correctness and
the full rubric margin check. Both judges can share a bias. The first
hurdle assumes trusted, externally fixed, exhaustive labels on covered
rows. Omit unverified rows. References are pinned but never used as labels.
This is unsuitable for open-ended tasks without exhaustive answer sets.

Commit and retain the anchor pin separately BEFORE seeing either output.
For example, given two PromptTargets configured for the same dataset,
rubric and test context, and a row named "sum" asking for 2 + 2::

    from omegaprompt.core.judge_anchor import bind_anchors, compare_anchored
    from omegaprompt.core.paired import bind_evaluation

    anchors = [{"id": "sum", "accepted": ["4"], "exhaustive": True}]
    anchor_pin = bind_anchors(dataset=dataset, anchors=anchors)
    spec = dict(dataset=dataset, rubric=rubric, context=context)
    left = old_target.evaluate(old_params, use_cache=False).model_dump_json()
    left_pin = bind_evaluation(left, role="left", **spec)
    right = new_target.evaluate(new_params, use_cache=False).model_dump_json()
    right_pin = bind_evaluation(right, role="right", **spec)
    decision = compare_anchored(
        left, right, left_pin=left_pin, right_pin=right_pin, **spec,
        left_judge=old_target.judge, right_judge=new_target.judge,
        anchors=anchors, anchor_pin=anchor_pin, min_gain_bp=50,
        max_scores=2 * len(dataset),
    )

Retain both evaluation pins separately at evaluation time. Pins check
integrity only. They cannot prove authenticity or label correctness.
Scorers may send items and saved answers to providers. Obtain permission
before use. The bounds concern this dataset alone and make no statistical
or population claim.
"""

from __future__ import annotations

import hashlib

from omegaprompt.core.judge_margin import compare_margin
from omegaprompt.core.paired import _check_json, _encode, _scores, compare_saved
from omegaprompt.domain.dataset import Dataset, DatasetItem
from omegaprompt.domain.judge import JudgeRubric
from omegaprompt.judges.base import Judge

__all__ = ["bind_anchors", "compare_anchored"]

_SCHEMA = "omegaprompt.anchors.v1"


def _nonblank(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _dataset_rows(dataset: Dataset) -> list[dict]:
    if (
        type(dataset) is not Dataset
        or vars(dataset).keys() != {"items"}
        or dataset.model_extra is not None
        or type(dataset.items) is not list
        or not dataset.items
    ):
        raise ValueError

    rows = []
    for item in dataset.items:
        if (
            type(item) is not DatasetItem
            or not _nonblank(item.id)
            or type(item.input) is not str
            or not item.input
            or (item.reference is not None and type(item.reference) is not str)
            or type(item.metadata) is not dict
        ):
            raise ValueError
        # Inspect original values before a model dump could coerce them or
        # silently overwrite a declared field with an extra of the same name.
        fields, extras = vars(item), item.model_extra
        if (
            fields.keys() != DatasetItem.model_fields.keys()
            or type(extras) is not dict
            or not fields.keys().isdisjoint(extras)
        ):
            raise ValueError
        row = fields | extras
        _check_json(row)
        rows.append(row)
    return rows


def bind_anchors(*, dataset: Dataset, anchors: list[dict]) -> str:
    """Hash the ordered dataset and full ordered label list before evaluation.

    Provide at most one entry per ID. Its accepted strings must be unique
    and nonblank. All characters, including surrounding whitespace, matter.
    """
    try:
        rows = _dataset_rows(dataset)
        remaining = {row["id"] for row in rows}
        if len(remaining) != len(rows) or type(anchors) is not list:
            raise ValueError
        for row in anchors:
            if (
                type(row) is not dict
                or any(type(key) is not str for key in row)
                or row.keys() != {"id", "accepted", "exhaustive"}
                or not _nonblank(row["id"])
                or row["id"] not in remaining
                or row["exhaustive"] is not True
            ):
                raise ValueError
            remaining.remove(row["id"])
            answers = row["accepted"]
            if (
                type(answers) is not list
                or not answers
                or not all(_nonblank(answer) for answer in answers)
                or len(set(answers)) != len(answers)
            ):
                raise ValueError
        return hashlib.sha256(_encode([_SCHEMA, {"items": rows}, anchors])).hexdigest()
    except Exception:
        raise ValueError("Invalid dataset or anchors.") from None


def _truth_veto(
    left: str,
    right: str,
    dataset: Dataset,
    rubric: JudgeRubric,
    anchors: list[dict],
    min_gain_bp: int,
) -> str | None:
    # Use paired's full replay and original JSON values for both arms.
    _, old = _scores(left, dataset, rubric)
    _, new = _scores(right, dataset, rubric)
    labels = {row["id"]: row["accepted"] for row in anchors}
    delta = unknown = 0
    for item, a, b in zip(
        dataset.items, old["item_results"], new["item_results"], strict=True
    ):
        before, after = a["raw_output"], b["raw_output"]
        if (
            a["item_id"] != item.id
            or b["item_id"] != item.id
            or type(before) is not str
            or type(after) is not str
        ):
            raise ValueError
        if before == after:
            continue
        accepted = labels.get(item.id)
        if accepted is None:
            unknown += 1
        else:
            delta += (after in accepted) - (before in accepted)

    # Each unverified change could independently gain or lose one correct
    # answer. Unchanged rows contribute zero and still count in the mean.
    required = min_gain_bp * len(dataset)
    if 10_000 * (delta + unknown) < required:
        return "truth_insufficient"
    if 10_000 * (delta - unknown) < required:
        return "truth_unknown"
    return None


def _defer(reason: str) -> dict:
    return {"action": "DEFER", "extra_scores": 0, "reason": reason}


def compare_anchored(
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
    anchors: list[dict],
    anchor_pin: str,
) -> dict:
    """Require the inclusive minimum in both worst-case accuracy and rubric gain.

    Compare exact raw strings without regenerating outputs. With S net
    verified wins and U unverified changes among N rows, the sharp bounds
    are (S-U)/N and (S+U)/N. A shortfall even at the upper bound gives
    truth_insufficient. A shortfall only at the lower bound gives
    truth_unknown. Only a guaranteed win triggers compare_margin.
    """
    pair = dict(
        left_pin=left_pin, right_pin=right_pin, dataset=dataset,
        rubric=rubric, context=context,
    )
    try:
        decision = compare_saved(left, right, **pair)
        if decision["action"] == "SWITCH":
            if type(min_gain_bp) is not int or not 1 <= min_gain_bp <= 10_000:
                return _defer("invalid_threshold")
            if type(anchor_pin) is not str or anchor_pin != bind_anchors(
                dataset=dataset, anchors=anchors
            ):
                return _defer("invalid_anchor_pin")
            veto = _truth_veto(left, right, dataset, rubric, anchors, min_gain_bp)
            if veto:
                return _defer(veto)
            decision = compare_margin(
                left, right, **pair, left_judge=left_judge, right_judge=right_judge,
                min_gain_bp=min_gain_bp, max_scores=max_scores, early_stop=True,
            )
    except Exception:
        # Malformed inputs can fail before scoring. Once scoring begins,
        # compare_margin handles failures and accounts for every attempt.
        return _defer("invalid_input")

    # Both helpers use fixed reasons. Keep all per-item and gain data private.
    result = {
        "action": decision["action"],
        "extra_scores": decision.get("extra_scores", 0),
    }
    if result["action"] == "DEFER":
        result["reason"] = decision["reason"]
    return result
