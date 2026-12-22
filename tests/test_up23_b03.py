"""UP23 checks saved request aliases using real PromptTarget output and local stubs."""

import hashlib

import pytest

from omegaprompt.core.paired import bind_evaluation, compare_saved
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import HardGate, JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeOutcome
from omegaprompt.providers.base import ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


class Echo:
    name = "local"
    model = "echo-v1"

    def call(self, request):
        return ProviderResponse(text=request.system_prompt)


class Judge:
    name = "local-grade"

    def score(self, *, rubric, item, target_response):
        return JudgeOutcome(
            result=JudgeResult(
                scores={"quality": 1 if target_response == "old" else 5},
                gate_results={"required": target_response != "bad"},
            ),
            usage={},
        )


def compare(configure, *, candidate="new"):
    variants = PromptVariants(system_prompts=["old", candidate])
    dataset = Dataset.from_items([{"id": "one", "input": "question"}])
    rubric = JudgeRubric(
        dimensions=[dict(name="quality", description="quality", weight=1)],
        hard_gates=[HardGate(name="required", description="passes")],
    )
    target = PromptTarget(
        target_provider=Echo(),
        judge=Judge(),
        dataset=dataset,
        rubric=rubric,
        variants=variants,
    )
    context = dict(
        split="test",
        target=Echo.model,
        judge=Judge.name,
        protocol="test",
        variants=hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
    )
    settings = dict(dataset=dataset, rubric=rubric, context=context)
    pair = {}
    for index, role in enumerate(("left", "right")):
        params = {**target.neutral_params(), "system_prompt_variant": index}
        configure(role, params)
        payload = target.evaluate(params, use_cache=False).model_dump_json()
        pair[role] = payload
        pair[role + "_pin"] = bind_evaluation(payload, role=role, **settings)
    return compare_saved(**pair, **settings)


@pytest.mark.parametrize(
    "key,alias",
    [
        ("system_prompt_variant", "system_prompt_idx"),
        ("reasoning_profile", "reasoning_profile_idx"),
        ("output_budget_bucket", "output_budget_idx"),
        ("response_schema_mode", "response_schema_mode_idx"),
        ("tool_policy_variant", "tool_policy_idx"),
    ],
)
@pytest.mark.parametrize(
    "mode", ["conflict-left", "conflict-right", "same", "alias-only"]
)
def test_saved_request_aliases(key, alias, mode):
    def configure(role, params):
        value = params[key]
        if mode == "alias-only" and role == "right":
            params[alias] = params.pop(key)
        elif mode == "same":
            params[alias] = str(value)
        elif mode == f"conflict-{role}":
            params[alias] = int(not value)

    result = compare(configure)
    if mode.startswith("conflict"):
        assert result["action"] == "DEFER"
        assert {"gain", "wins", "ties", "loss_ids", "blocked_ids"}.isdisjoint(result)
    else:
        assert result["action"] == "SWITCH" and result["gain"] == 1


@pytest.mark.parametrize(
    "alias,expected", [(0, "DEFER"), (None, "DEFER"), (1, "BLOCK")]
)
def test_inconsistent_request_precedes_gate_check(alias, expected):
    def configure(role, params):
        if role == "right":
            params["system_prompt_idx"] = alias

    assert compare(configure, candidate="bad")["action"] == expected
