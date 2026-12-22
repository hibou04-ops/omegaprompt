"""Exercise optional crossed scoring on real PromptTarget records, entirely offline."""

import hashlib

import pytest
from omegaprompt.core.cross_judge import compare_crossed
from omegaprompt.core.paired import bind_evaluation, compare_saved
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeOutcome
from omegaprompt.providers.base import CapabilityEvent, ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


class Echo:
    name = "offline"
    model = "echo"

    def call(self, request):
        return ProviderResponse(text=request.system_prompt + "/" + request.user_message)


class Grade:
    name = "local"

    def __init__(self, side, calls, fault=None):
        self.side, self.calls, self.fault = side, calls, fault

    def score(self, *, rubric, item, target_response):
        self.calls.append((self.side, item.id, target_response))
        prompt = target_response.split("/")[0]
        result = JudgeResult(
            scores={"q": 1 if prompt in ("old", "tie") else 5},
            gate_results={"valid": prompt != "bad"},
        )
        outcome = JudgeOutcome(result=result, usage={})
        if self.fault == "score":
            result.scores["q"] = 3
        elif self.fault == "gate":
            result.gate_results["valid"] = False
        elif self.fault == "invalid":
            result.scores["q"] = True  # 1 == True, but a mutated boolean is no grade.
        elif self.fault == "missing":
            return None
        elif self.fault == "degraded":
            outcome.degraded_capabilities.append(
                CapabilityEvent(
                    capability="schema",
                    requested="strict",
                    applied="none",
                    reason="offline",
                    user_visible_note="private",
                )
            )
        elif self.fault == "error":
            raise RuntimeError("private")
        elif self.fault == "notes":
            result.notes = "private explanation"
        elif self.fault == "item":
            item.input = "changed"
        elif self.fault == "alias_weight":
            rubric.dimensions[0].weight = True
        elif self.fault == "alias_item":
            item.metadata["level"] = True
        elif self.fault == "rubric":
            rubric.dimensions[0].description = "changed"
        return outcome


def saved(candidate="new"):
    variants = PromptVariants(system_prompts=["old", candidate])
    dataset = Dataset.from_items(
        [{"id": k, "input": "q" + k, "metadata": {"level": 1}} for k in ("z", "a")]
    )
    rubric = JudgeRubric(
        dimensions=[{"name": "q", "description": "quality", "weight": 1}],
        hard_gates=[{"name": "valid", "description": "required"}],
    )
    context = {
        "split": "test",
        "target": Echo.model,
        "judge": Grade.name,
        "protocol": "offline",
        "variants": hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
    }
    target = PromptTarget(
        dataset=dataset,
        rubric=rubric,
        variants=variants,
        target_provider=Echo(),
        judge=Grade("baseline", []),
    )
    spec = {"dataset": dataset, "rubric": rubric, "context": context}
    pair = {}
    for i, role in enumerate(("left", "right")):
        params = {**target.neutral_params(), "system_prompt_variant": i}
        data = target.evaluate(params, use_cache=False).model_dump_json()
        pair[role] = data
        pair[role + "_pin"] = bind_evaluation(data, role=role, **spec)
    return {**spec, **pair}


ORDER = [
    ("right", "z", "old/qz"),
    ("left", "z", "new/qz"),
    ("right", "a", "old/qa"),
    ("left", "a", "new/qa"),
]


def test_exact_budget_scores_both_saved_arms_in_order():
    pair, calls = saved(), []
    result = compare_crossed(
        **pair,
        left_judge=Grade("left", calls),
        right_judge=Grade("right", calls),
        max_scores=4,
    )
    assert calls == ORDER
    assert result["action"] == "SWITCH" and result["gain"] == 1
    assert result["extra_scores"] == 4


def test_notes_are_not_part_of_the_grade():
    calls = []
    result = compare_crossed(
        **saved(),
        left_judge=Grade("left", calls, "notes"),
        right_judge=Grade("right", calls, "notes"),
        max_scores=4,
    )
    assert calls == ORDER and result["action"] == "SWITCH"
    assert "private" not in str(result)


@pytest.mark.parametrize("fault", ["item", "rubric", "alias_weight", "alias_item"])
def test_scoring_input_mutation_defers_without_changing_caller(fault):
    pair, calls = saved(), []
    before = compare_saved(**pair)
    result = compare_crossed(
        **pair,
        left_judge=Grade("left", calls),
        right_judge=Grade("right", calls, fault),
        max_scores=4,
    )
    assert result["action"] == "DEFER" and result.get("gain") is None
    assert calls == ORDER[:1] and result["extra_scores"] == 1
    assert compare_saved(**pair) == before and before["action"] == "SWITCH"


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "fault", ["score", "gate", "invalid", "missing", "degraded", "error"]
)
def test_first_problem_stops_and_redacts(side, fault):
    calls = []
    left = Grade("left", calls, fault if side == "left" else None)
    right = Grade("right", calls, fault if side == "right" else None)
    result = compare_crossed(
        **saved(), left_judge=left, right_judge=right, max_scores=9
    )
    assert result["action"] == "DEFER" and result.get("gain") is None
    assert calls == ORDER[: 1 if side == "right" else 2]
    assert result["extra_scores"] == len(calls)
    assert "private" not in str(result)


@pytest.mark.parametrize("budget", [3, 0, -1, None, True, 4.0, "4"])
def test_budget_checked_before_any_call(budget):
    calls = []
    result = compare_crossed(
        **saved(),
        left_judge=Grade("left", calls),
        right_judge=Grade("right", calls),
        max_scores=budget,
    )
    assert result["action"] == "DEFER" and result.get("gain") is None
    assert calls == [] and result["extra_scores"] == 0


@pytest.mark.parametrize("missing", ["left", "right", "same"])
def test_two_judges_required(missing):
    calls = []
    left = Grade("left", calls) if missing != "left" else None
    right = Grade("right", calls) if missing != "right" else None
    result = compare_crossed(
        **saved(),
        left_judge=left,
        right_judge=left if missing == "same" else right,
        max_scores=4,
    )
    assert result["action"] == "DEFER" and result.get("gain") is None
    assert calls == [] and result["extra_scores"] == 0


@pytest.mark.parametrize(
    "candidate,action", [("tie", "KEEP"), ("bad", "BLOCK"), ("new", "DEFER")]
)
def test_no_extra_work_on_non_switch(candidate, action):
    pair, calls = saved(candidate), []
    if action == "DEFER":
        pair["right"] += " "  # breaks the saved pin
    original = compare_saved(**pair)
    result = compare_crossed(
        **pair,
        left_judge=Grade("left", calls),
        right_judge=Grade("right", calls),
        max_scores=4,
    )
    assert original["action"] == action
    assert all(
        result[key] == value for key, value in original.items() if key != "schema"
    )
    assert calls == [] and result["extra_scores"] == 0


@pytest.mark.parametrize(
    "changed,drift,budget,decision,attempts",
    [
        (1, False, 2, "SWITCH", 2),
        (1, False, 1, "DEFER", 0),
        (1, True, 20, "DEFER", 0),
        (0, True, 20, "DEFER", 0),
        (10, False, 20, "SWITCH", 20),
        (10, True, 20, "DEFER", 19),
    ],
)
def test_reuse_identical_responses(changed, drift, budget, decision, attempts):
    class Partial(Echo):
        def call(self, request):
            value = (
                request.system_prompt if int(request.user_message) < changed else "old"
            )
            return ProviderResponse(text=value + "/" + request.user_message)

    class Drifting(Grade):
        def score(self, **kwargs):
            result = super().score(**kwargs)
            if (
                self.side in ("right", "baseline")
                and drift
                and kwargs["item"].id == "9"
            ):
                result.result.scores["q"] = 5
            return result

    ds = Dataset.from_items([dict(id=str(i), input=str(i)) for i in range(10)])
    rub = JudgeRubric(
        dimensions=[dict(name="q", description="quality", weight=1)],
        hard_gates=[dict(name="valid", description="required")],
    )
    variants = PromptVariants(system_prompts=["old", "new"])
    context = dict(
        split="test",
        target=Echo.model,
        judge=Grade.name,
        protocol="offline",
        variants=hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
    )
    options = dict(dataset=ds, rubric=rub, context=context)
    calls = []
    args = {}
    for i, role in enumerate(("left", "right")):
        judge = Drifting(role, calls)
        prompt = PromptTarget(
            dataset=ds,
            rubric=rub,
            variants=variants,
            target_provider=Partial(),
            judge=judge,
        )
        params = {**prompt.neutral_params(), "system_prompt_variant": i}
        rec = prompt.evaluate(params, use_cache=False).model_dump_json()
        args[role] = rec
        args[role + "_judge"] = judge
        args[role + "_pin"] = bind_evaluation(rec, role=role, **options)
    calls.clear()
    out = compare_crossed(**args, **options, max_scores=budget)
    assert out["action"] == decision
    assert len(calls) == attempts == out["extra_scores"]
    assert all(int(call[1]) < changed for call in calls)
