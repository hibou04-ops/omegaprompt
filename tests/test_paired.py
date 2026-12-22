"""Offline paired decisions using JSON emitted by the actual PromptTarget."""

import hashlib
import json

import pytest

from omegaprompt.core.paired import bind_evaluation, compare_saved
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import Dimension, HardGate, JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeError, JudgeOutcome
from omegaprompt.providers.base import ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


class Echo:
    name = "echo"
    model = "local-v1"

    def call(self, request):
        return ProviderResponse(text=request.system_prompt)


def evaluate(grades, maximum=4):
    """Each ID has two ordinal grades. None denotes a failed gate at full soft score."""
    variants = PromptVariants(system_prompts=["original", "revision"])
    dataset = Dataset.from_items(
        {"id": key, "input": f"질문 {key}", "reference": "답", "metadata": {"extra": [None]}}
        for key in grades
    )
    rubric = JudgeRubric(
        dimensions=[Dimension(name="q", description="품질", weight=1, scale=(0, maximum))],
        hard_gates=[HardGate(name="valid", description="Required format")],
    )

    class LocalJudge:
        name = "local-judge-v1"

        def score(self, *, rubric, item, target_response):
            grade = grades[item.id][variants.system_prompts.index(target_response)]
            result = JudgeResult(
                scores={"q": maximum if grade is None else grade},
                gate_results={"valid": grade is not None},
                notes="private NaN example",
            )
            return JudgeOutcome(result=result, usage={})

    target = PromptTarget(
        target_provider=Echo(), judge=LocalJudge(), dataset=dataset, rubric=rubric,
        variants=variants,
    )
    context = dict(
        split="test", target=Echo.model, judge=LocalJudge.name, protocol="절차 1 ",
        variants=hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
    )
    spec = dict(dataset=dataset, rubric=rubric, context=context)
    records = {}
    for index, role in enumerate(("left", "right")):
        params = {**target.neutral_params(), "system_prompt_variant": index}
        raw = target.evaluate(params).model_dump_json()
        records[role] = raw
        records[role + "_pin"] = bind_evaluation(raw, role=role, **spec)
    return {**records, **spec}


@pytest.fixture
def pair():
    return evaluate({"z": (1, 0), "a": (0, 4), "b": (1, 0), "c": (3, 3)})


def unchecked_pin(pair, role):
    """Independent encoding, including deliberately invalid records for negative tests."""
    data = [
        "omegaprompt.paired.v1", role, pair["dataset"].model_dump(mode="json"),
        pair["rubric"].model_dump(mode="json"), pair["context"], pair[role],
    ]
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def assert_deferred(pair):
    result = compare_saved(**pair)
    assert result["schema"] == "omegaprompt.paired.v1"
    assert result["action"] == "DEFER" and result["reason"].strip()
    assert all(result.get(k) is None for k in ("gain", "wins", "ties", "loss_ids", "blocked_ids"))
    assert "private" not in str(result)


def test_exact_pins_and_ordered_losses_despite_improvement(pair):
    for role in ("left", "right"):
        assert pair[role + "_pin"] == unchecked_pin(pair, role)
    assert compare_saved(**pair) == {
        "schema": "omegaprompt.paired.v1", "action": "SWITCH", "gain": 0.125,
        "wins": 1, "ties": 1, "loss_ids": ["z", "b"], "blocked_ids": [],
    }


def test_gate_failures_block_even_at_positive_gain_and_tied_zero():
    result = compare_saved(**evaluate({"z": (1, None), "a": (None, 4), "b": (0, None)}))
    assert result["gain"] == 0.25 and result["action"] == "BLOCK"
    assert result["blocked_ids"] == ["z", "b"] and result["loss_ids"] == ["z"]
    assert result["ties"] == result["wins"] == 1


def test_only_candidate_gates_block_and_offsetting_changes_keep():
    pair = evaluate({"first": (None, 4), "second": (4, 0)})
    result = compare_saved(**pair)
    assert result["action"] == "KEEP" and result["gain"] == 0
    assert result["loss_ids"] == ["second"] and result["blocked_ids"] == []
    assert result["wins"] == 1 and result["ties"] == 0


@pytest.mark.parametrize("before,after,action,ties", [
    (2, 1, "KEEP", 1), (1, 2, "KEEP", 1), (0, 2, "SWITCH", 0), (2, 0, "KEEP", 0),
])
def test_absolute_tolerance_in_both_directions(before, after, action, ties):
    result = compare_saved(**evaluate({"one": (before, after)}, maximum=10**12))
    assert (result["action"], result["ties"]) == (action, ties)
    assert result["loss_ids"] == (["one"] if before - after > 1 else [])


def test_pin_identity_includes_role_and_exact_whitespace(pair):
    for role in ("left", "right"):
        for bad in (None, "", pair[role + "_pin"].upper(), pair[role + "_pin"] + "\n"):
            assert_deferred({**pair, role + "_pin": bad})
        assert_deferred({**pair, role: pair[role] + "\n"})
    assert_deferred({**pair, "right": pair["left"], "right_pin": pair["left_pin"]})
    with pytest.raises(JudgeError):
        bind_evaluation(pair["left"], role="Left", dataset=pair["dataset"],
                        rubric=pair["rubric"], context=pair["context"])


@pytest.mark.parametrize("field", ["input", "reference", "metadata", "rubric", "order"])
def test_changed_evaluation_material(pair, field):
    rows = pair["dataset"].items
    if field == "order":
        rows.reverse()
    elif field == "rubric":
        pair["rubric"].dimensions[0].description += "!"
    else:
        setattr(rows[0], field, {} if field == "metadata" else "changed")
    assert_deferred(pair)


def test_context_is_exact_and_never_inferred(pair):
    context = pair["context"]
    for key in context:
        assert_deferred({**pair, "context": {**context, key: context[key] + " "}})
    for bad in (None, {}, {**context, "extra": "x"}, {**context, "split": "train"},
                {**context, "target": 1}, {**context, "judge": " \t"}):
        with pytest.raises(JudgeError):
            bind_evaluation(pair["left"], role="left", dataset=pair["dataset"],
                            rubric=pair["rubric"], context=bad)
        changed = {**pair, "context": bad}
        for role in ("left", "right"):
            changed[role + "_pin"] = unchecked_pin(changed, role)
        assert_deferred(changed)


def test_missing_material_defers(pair):
    for key in ("dataset", "rubric", "left", "right"):
        assert_deferred({**pair, key: None})


def test_nonfinite_metadata_cannot_stand_in_for_an_explicit_null(pair):
    metadata = pair["dataset"].items[0].metadata
    spec = {key: pair[key] for key in ("dataset", "rubric", "context")}
    assert metadata["extra"] == [None]
    assert compare_saved(**pair)["action"] == "SWITCH"
    for bad in (float("nan"), float("inf"), float("-inf")):
        metadata["extra"] = [bad]
        with pytest.raises(JudgeError):
            bind_evaluation(pair["left"], role="left", **spec)
        assert_deferred(pair)


@pytest.mark.parametrize("role", ["left", "right"])
def test_matching_pin_cannot_replace_replay(pair, role):
    raw = json.loads(pair[role])
    raw["metadata"]["per_item_scores"][0]["final_score"] = 0.75
    for invalid in (
        "{private", '{"fitness":0,' + pair[role][1:], json.dumps(raw),
        '{"extra":NaN,' + pair[role][1:],
    ):
        with pytest.raises(JudgeError):
            bind_evaluation(invalid, role=role, dataset=pair["dataset"],
                            rubric=pair["rubric"], context=pair["context"])
        changed = {**pair, role: invalid}
        changed[role + "_pin"] = unchecked_pin(changed, role)
        assert_deferred(changed)


@pytest.mark.parametrize("before,after,action,ties", [
    (2, 3, "KEEP", 1), (3, 2, "KEEP", 1),
    (10**12 - 1, 10**12, "KEEP", 1),
    (10**12 - 2, 10**12, "SWITCH", 0),
])
def test_threshold_is_translation_invariant(before, after, action, ties):
    result = compare_saved(**evaluate({"one": (before, after)}, maximum=10**12))
    assert (result["action"], result["ties"]) == (action, ties)
    assert not result["loss_ids"]


@pytest.mark.parametrize("bad", [{float("nan")}, (None,), {1: "ambiguous"}])
def test_reject_lossy_metadata_conversions(pair, bad):
    pair["dataset"].items[0].metadata["extra"] = bad
    with pytest.raises(JudgeError):
        bind_evaluation(pair["left"], role="left", dataset=pair["dataset"],
                        rubric=pair["rubric"], context=pair["context"])
    assert_deferred(pair)


def test_reject_overflow_in_unscored_field(pair):
    pair["right"] = '{"extension":1e309,' + pair["right"][1:]
    pair["right_pin"] = unchecked_pin(pair, "right")
    with pytest.raises(JudgeError):
        bind_evaluation(pair["right"], role="right", dataset=pair["dataset"],
                        rubric=pair["rubric"], context=pair["context"])
    assert_deferred(pair)


@pytest.mark.parametrize("case", [
    "target_provider", "target_model", "judge_name", "few_shot_count",
    "missing_guard", "stale_alias", "guard_failure", "warning",
])
def test_matching_pins_are_not_sufficient_for_a_controlled_comparison(pair, case):
    right = json.loads(pair["right"])
    meta = right["metadata"]
    if case in ("target_provider", "target_model", "judge_name"):
        meta[case] += "-2"
    elif case == "few_shot_count":
        right["resolved_params"][case] = meta["resolved_params"][case] = 1
    elif case == "missing_guard":
        del meta["within_guarded_boundaries"]
    elif case == "stale_alias":
        meta["resolved_params"]["system_prompt_idx"] = 9
    elif case == "guard_failure":
        right["within_guarded_boundaries"] = meta["within_guarded_boundaries"] = False
    else:
        right["boundary_warnings"] = ["limit"]
    pair["right"] = json.dumps(right)
    pair["right_pin"] = unchecked_pin(pair, "right")
    assert_deferred(pair)
