"""Offline score consistency checks for JSON emitted by PromptTarget.evaluate."""

from __future__ import annotations

import json
from typing import Any

from omegaprompt.core.fitness import CompositeFitness
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeRubric
from omegaprompt.domain.result import EvalResult, PerItemScore
from omegaprompt.judges.base import JudgeError


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise JudgeError("Duplicate JSON keys in saved evaluation.")
    return fields


def replay_scores(
    payload: str, *, rubric: JudgeRubric, dataset: Dataset
) -> tuple[PerItemScore, ...]:
    """Recompute a single saved trial batch or raise JudgeError.

    Supply the original ordered dataset and rubric. Only scoring consistency
    and row IDs are checked. Independently verify the source and context.
    """
    if not isinstance(payload, str):
        raise JudgeError("Expected EvalResult JSON text.")
    try:
        # Use the standard JSON decoder for round-tripping the original
        # Python floats and catching duplicate keys before model parsing.
        raw = json.loads(payload, object_pairs_hook=_unique_object)
        batch = EvalResult.model_validate_json(payload, strict=True)
    except (ValueError, RecursionError) as exc:
        raise JudgeError("Invalid EvalResult JSON.") from exc
    ids = [item.id for item in dataset.items]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or batch.n_trials != len(ids)
        or [row.item_id for row in batch.item_results] != ids
    ):
        raise JudgeError("Mismatched item IDs, order or trial count.")
    dimensions = {d.name: d.scale for d in rubric.dimensions}
    for row in batch.item_results:
        scores = row.judge.scores
        if scores.keys() != dimensions.keys() or any(
            not lo <= scores[key] <= hi for key, (lo, hi) in dimensions.items()
        ):
            raise JudgeError("Missing, unknown or out-of-range dimension.")
    scorer = CompositeFitness(rubric)
    total = scorer.evaluate((row.item_id, row.judge) for row in batch.item_results)
    rate = scorer.pass_rate()
    meta = raw.get("metadata", {})
    details = meta.get("per_item_scores")
    if (
        raw["fitness"] != total
        or raw.get("hard_gate_pass_rate") != rate
        or type(meta.get("hard_gate_pass_rate")) not in (int, float)
        or meta["hard_gate_pass_rate"] != rate
        or not isinstance(details, list)
        or len(details) != len(ids)
    ):
        raise JudgeError("Inconsistent or incomplete saved score totals.")
    for stored, item in zip(details, scorer.last_per_item, strict=True):
        if (
            not isinstance(stored, dict)
            or stored.get("item_id") != item.item_id
            or stored.get("gates_passed") is not item.gates_passed
            or type(stored.get("soft_score")) not in (int, float)
            or type(stored.get("final_score")) not in (int, float)
            or stored["soft_score"] != item.soft_score
            or stored["final_score"] != item.final_score
        ):
            raise JudgeError("Inconsistent saved per-item scores.")
    return tuple(scorer.last_per_item)
