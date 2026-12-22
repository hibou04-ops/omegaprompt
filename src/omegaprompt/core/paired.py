"""Compare two saved PromptTarget runs with independently retained pins."""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction

from omegaprompt.core.replay import replay_scores
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeRubric
from omegaprompt.domain.params import ResolvedPromptParams
from omegaprompt.domain.result import PerItemScore
from omegaprompt.judges.base import JudgeError

_SCHEMA = "omegaprompt.paired.v1"
_CONTEXT_KEYS = frozenset({"split", "target", "judge", "protocol", "variants"})
_TICKS = 10**12
_REQUEST_ALIASES = (
    ("system_prompt_variant", "system_prompt_idx"),
    ("reasoning_profile", "reasoning_profile_idx"),
    ("output_budget_bucket", "output_budget_idx"),
    ("response_schema_mode", "response_schema_mode_idx"),
    ("tool_policy_variant", "tool_policy_idx"),
)


def _check_json(value: object) -> None:
    """Check before model_dump can turn sets, non-string keys or infinities into other values."""
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise JudgeError("JSON keys must be strings.")
            _check_json(child)
    elif type(value) is list:
        for child in value:
            _check_json(child)
    elif value is None or type(value) in (str, int, bool):
        return
    elif type(value) is not float or not math.isfinite(value):
        raise JudgeError("Expected finite JSON data.")


def _encode(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _material(dataset: Dataset, rubric: JudgeRubric, context: dict[str, str]) -> bytes:
    if (
        not isinstance(context, dict)
        or context.keys() != _CONTEXT_KEYS
        or any(
            type(k) is not str or type(v) is not str or not v.strip()
            for k, v in context.items()
        )
        or context["split"] != "test"
    ):
        raise JudgeError("Invalid or incomplete test context.")
    if not isinstance(dataset, Dataset) or not isinstance(rubric, JudgeRubric):
        raise JudgeError("Missing dataset or rubric.")
    try:
        for item in dataset.items:
            _check_json(item.metadata)
            _check_json(item.model_extra)
        if not math.isfinite(sum(d.weight for d in rubric.dimensions)):
            raise JudgeError("Non-finite rubric weights.")
        # The middle three members of the v1 JSON array are identical on both sides.
        return _encode(
            [dataset.model_dump(mode="json"), rubric.model_dump(mode="json"), context]
        )[1:-1]
    except (
        AttributeError,
        TypeError,
        ValueError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        raise JudgeError("Cannot encode evaluation record.") from exc


def _pin(payload: str, role: str, material: bytes) -> str:
    if (
        type(role) is not str
        or role not in ("left", "right")
        or type(payload) is not str
    ):
        raise JudgeError("Expected a known role and original evaluation JSON.")
    # Hash exactly the v1 bytes without concatenating a second copy of a large dataset.
    try:
        h = hashlib.sha256(_encode([_SCHEMA, role])[:-1] + b",")
        h.update(material)
        h.update(b",")
        h.update(_encode(payload))
        h.update(b"]")
        return h.hexdigest()
    except ValueError as exc:
        raise JudgeError("Cannot encode evaluation JSON.") from exc


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise JudgeError("Non-finite number in evaluation JSON.")
    return value


def _scores(
    payload: str, dataset: Dataset, rubric: JudgeRubric
) -> tuple[tuple[PerItemScore, ...], dict]:
    try:
        # replay_scores validates duplicate keys, IDs, gates and both stored score layers.
        scores = replay_scores(payload, dataset=dataset, rubric=rubric)
        raw = json.loads(payload, parse_constant=_finite, parse_float=_finite)
        return scores, raw
    except (
        JudgeError,
        AttributeError,
        KeyError,
        ValueError,
        TypeError,
        ArithmeticError,
        RecursionError,
    ):
        raise JudgeError("Saved evaluation failed score replay.") from None


def _check_request(params: dict) -> None:
    """PromptTarget resolves indices with int() and discards any shadowed alias."""
    for key, alias in _REQUEST_ALIASES:
        if key in params and alias in params and int(params[key]) != int(params[alias]):
            raise JudgeError("Conflicting request indices.")


def _conditions(record: dict) -> tuple:
    """Check each arm for conflicts before comparing its effective settings."""
    _check_request(record["params"])
    for row in record["item_results"]:
        _check_request(row["params"])
    meta = record["metadata"]
    if (
        record.get("within_guarded_boundaries") is not True
        or meta.get("within_guarded_boundaries") is not True
        or record.get("boundary_warnings") != []
        or record.get("degraded_capabilities") != []
        or meta.get("degraded_capabilities") != []
        or any(
            row.get("degraded_capabilities") or row.get("boundary_warnings")
            for row in record["item_results"]
        )
    ):
        raise JudgeError("Missing guard evidence or degraded evaluation.")
    identity = tuple(
        meta.get(k) for k in ("target_provider", "target_model", "judge_name")
    )
    if any(type(v) is not str or not v.strip() for v in identity):
        raise JudgeError("Missing identity.")
    resolved = record["resolved_params"]
    canonical = ResolvedPromptParams.model_validate(resolved).model_dump(mode="json")
    if (
        _encode(resolved) != _encode(canonical)
        or canonical["system_prompt_variant"] < 0
        or canonical["few_shot_count"] < 0
    ):
        raise JudgeError("Incomplete settings.")
    # PromptTarget also emits the resolved settings with three compatibility aliases.
    expected = dict(
        canonical,
        system_prompt_idx=canonical["system_prompt_variant"],
        output_budget=canonical["output_budget_bucket"],
        tool_policy=canonical["tool_policy_variant"],
    )
    if _encode(meta.get("resolved_params")) != _encode(expected):
        raise JudgeError("Contradictory settings.")
    del canonical["system_prompt_variant"]
    return identity, canonical


def _grade_delta(
    left: dict, right: dict, rubric: JudgeRubric, a: tuple, b: tuple
) -> tuple[float, list[int], bool]:
    """Use integer grade units so translating both scores cannot flip a threshold tie."""
    weights = [Fraction(str(d.weight)) for d in rubric.dimensions]
    total = sum(weights)
    units = [
        w / total / (d.scale[1] - d.scale[0])
        for w, d in zip(weights, rubric.dimensions)
    ]
    scale = math.lcm(*(v.denominator for v in units))
    axes = [
        (d.name, d.scale[0], int(v * scale)) for v, d in zip(units, rubric.dimensions)
    ]

    def points(row: dict, passed: bool) -> int:
        if not passed:
            return 0
        scores = row["judge"]["scores"]
        return sum((scores[name] - lo) * mult for name, lo, mult in axes)

    total_delta = 0
    signs = []
    for x, y, old, new in zip(
        left["item_results"], right["item_results"], a, b, strict=True
    ):
        delta = points(y, new.gates_passed) - points(x, old.gates_passed)
        total_delta += delta
        signs.append(
            1 if delta * _TICKS > scale else -1 if delta * _TICKS < -scale else 0
        )
    denominator = len(signs) * scale
    return total_delta / denominator, signs, total_delta * _TICKS > denominator


def bind_evaluation(
    payload: str,
    *,
    role: str,
    dataset: Dataset,
    rubric: JudgeRubric,
    context: dict[str, str],
) -> str:
    """Validate at evaluation time. Retain the returned pin separately from the raw JSON."""
    pin = _pin(payload, role, _material(dataset, rubric, context))
    _scores(payload, dataset, rubric)
    return pin


def _defer(reason: str) -> dict:
    return {"schema": _SCHEMA, "action": "DEFER", "reason": reason}


def compare_saved(
    left: str,
    right: str,
    *,
    left_pin: str,
    right_pin: str,
    dataset: Dataset,
    rubric: JudgeRubric,
    context: dict[str, str],
) -> dict:
    """Compare saved prompt runs only if both recorded protocols agree."""
    if (
        type(left_pin) is not str
        or type(right_pin) is not str
        or not left_pin
        or not right_pin
    ):
        return _defer("Both evaluation-time pins are required.")
    try:
        material = _material(dataset, rubric, context)
        if left_pin != _pin(left, "left", material):
            return _defer("Left record or context differs from its pin.")
        if right_pin != _pin(right, "right", material):
            return _defer("Right record or context differs from its pin.")
        baseline, a = _scores(left, dataset, rubric)
        candidate, b = _scores(right, dataset, rubric)
        if _conditions(a) != _conditions(b):
            return _defer("Model, judge or non-prompt settings differ.")
        gain, signs, improved = _grade_delta(a, b, rubric, baseline, candidate)
    except (
        JudgeError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        RecursionError,
    ):
        return _defer("Invalid, incomplete or degraded evaluation.")
    blocked = [row.item_id for row in candidate if not row.gates_passed]
    return {
        "schema": _SCHEMA,
        "action": "BLOCK" if blocked else "SWITCH" if improved else "KEEP",
        "gain": gain,
        "wins": signs.count(1),
        "ties": signs.count(0),
        "loss_ids": [
            row.item_id for row, sign in zip(candidate, signs, strict=True) if sign < 0
        ],
        "blocked_ids": blocked,
    }
