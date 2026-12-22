"""Configuration acquisition must be independent of calls and process identity."""

import json

import pytest

from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.llm_judge import LLMJudge
from omegaprompt.providers.base import CapabilityTier, ProviderCapabilities
from omegaprompt.targets.paired_context import capture_context
from omegaprompt.targets.prompt_target import PromptTarget


class Provider:
    name = "offline"
    model = "same"
    base_url = "https://sensitive-host.invalid/api"
    native_strict_schema = True
    tools = False

    def capabilities(self):
        return ProviderCapabilities(
            provider=self.name,
            tier=CapabilityTier.LOCAL,
            supports_llm_judge=True,
            supports_strict_schema=True,
            supports_tools=self.tools,
        )

    def call(self, request):
        raise AssertionError("No calls during capture")


def arm():
    return PromptTarget(
        dataset=Dataset.from_items([{"id": "q", "input": "one"}]),
        rubric=JudgeRubric(
            dimensions=[dict(name="q", description="quality", weight=1)]
        ),
        variants=PromptVariants(system_prompts=["a", "b"]),
        target_provider=Provider(),
        judge=LLMJudge(provider=Provider()),
    )


def context(t, **kw):
    return capture_context(t, "test-protocol", split="test", **kw)


def test_equivalent_processes_and_redacted_output():
    t = arm()
    d = context(t)
    assert t.total_api_calls == 0 and d == context(arm())
    assert set(d) == {"target", "judge", "split", "variants", "protocol"}
    assert "sensitive-host" not in json.dumps(d)


@pytest.mark.parametrize("side", ["judge", "target"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("native_strict_schema", False),
        ("base_url", None),
        ("tools", True),
        ("model", "next"),
    ],
)
def test_visible_inputs(side, field, value):
    t = arm()
    a = context(t)
    setattr(t.judge.provider if side == "judge" else t.target_provider, field, value)
    b = context(t)
    assert {key for key in a if a[key] != b[key]} == {side}


@pytest.mark.parametrize("side", ["judge", "target"])
def test_trusted_revision(side):
    t = arm()
    k = side + "_revision"
    assert context(t, **{k: "old"})[side] != context(t, **{k: "new"})[side]
    with pytest.raises(ValueError):
        context(t, **{k: " "})


def test_no_implicit_training_split():
    with pytest.raises(ValueError):
        capture_context(arm(), "fixed", split="train")


def test_setting_drift():
    t = arm()
    a = context(t)
    t.max_workers = 2
    assert a["protocol"] != context(t)["protocol"]
    t.max_workers = 1
    t.variants.system_prompts.append("more")
    assert a["variants"] != context(t)["variants"]
