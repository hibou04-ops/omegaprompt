"""Offline comparison of two integer functions. Run with omegaprompt 2.3.0."""

import hashlib
import json

from omegaprompt import (
    CapabilityTier, Dataset, JudgeResult, JudgeRubric, LLMJudge, PromptTarget,
    PromptVariants, ProviderCapabilities, ProviderResponse,
)
from omegaprompt.core.cross_judge import compare_crossed
from omegaprompt.core.judge_anchor import bind_anchors, compare_anchored
from omegaprompt.core.judge_intersection import bind_intersection, compare_intersection
from omegaprompt.core.judge_margin import compare_margin
from omegaprompt.core.judge_objective import bind_objective, compare_objective
from omegaprompt.core.judge_recheck import recheck_step
from omegaprompt.core.judge_verdicts import bind_verdicts, compare_verified
from omegaprompt.core.paired import bind_evaluation, compare_saved
from omegaprompt.core.replay import replay_scores
from omegaprompt.targets.paired_context import capture_context


class Arithmetic:
    name = "synthetic"
    model = "integer-functions"

    def call(self, request):
        factor = {"identity": 1, "double": 2}[request.system_prompt]
        return ProviderResponse(text=str(factor * int(request.user_message)))


class Grades:
    """A deterministic in-memory adapter for the structured judge interface."""

    name = "synthetic"
    model = "integer-grades"

    def capabilities(self):
        return ProviderCapabilities(
            provider=self.name, tier=CapabilityTier.LOCAL,
            supports_strict_schema=True, supports_llm_judge=True,
        )

    def call(self, request):
        row = json.loads(request.user_message)
        answer = row["target_response"]["text"]
        return ProviderResponse(parsed=JudgeResult(
            scores={"accuracy": 5 if answer == row["reference"]["text"] else 1, "style": 3},
            gate_results={"digits": answer.isdecimal()},
        ))


def compare(size):
    # Fixed independently of the two implementations used to label outputs.
    answer_key = ("0", "2", "4", "6")
    dataset = Dataset.from_items(
        dict(id=str(i), input=str(i), reference=answer_key[i]) for i in range(size)
    )
    rubric = JudgeRubric(
        dimensions=[
            dict(name="accuracy", description="Matches the expected integer", weight=3),
            dict(name="style", description="Concise", weight=1),
        ],
        hard_gates=[dict(name="digits", description="Decimal digits only")],
    )
    variants = PromptVariants(system_prompts=["identity", "double"])
    arms = [
        PromptTarget(dataset=dataset, rubric=rubric, variants=variants,
                     target_provider=Arithmetic(), judge=LLMJudge(provider=Grades()))
        for _ in range(2)
    ]
    contexts = [capture_context(arm, "integer-demo", split="test") for arm in arms]
    assert contexts[0] == contexts[1]
    spec = dict(dataset=dataset, rubric=rubric, context=contexts[0])

    # Declare all example policies before generating either set of answers.
    bp = 2500
    rule = hashlib.sha256(b"exact decimal string for twice the input, no padding").hexdigest()
    policy = dict(rule_pin=rule, min_gain_bp=bp, advisory_dimensions=["style"])
    objectives = {
        k: bind_objective(**spec, **policy, max_bad_rows=k) for k in (1, 0)
    }
    intersection = bind_intersection(**spec, **policy)
    anchors = [dict(id=x.id, accepted=[x.reference], exhaustive=True) for x in dataset]
    anchor_pin = bind_anchors(dataset=dataset, anchors=anchors)

    records, pins, outputs = {}, {}, {}
    for i, role in enumerate(("left", "right")):
        arm = arms[i]
        params = dict(arm.neutral_params(), system_prompt_variant=i)
        raw = arm.evaluate(params, use_cache=False).model_dump_json()
        pins[role + "_pin"] = bind_evaluation(
            raw, role=role, dataset=dataset, rubric=rubric, context=contexts[i],
        )
        records[role] = raw
        assert len(replay_scores(raw, dataset=dataset, rubric=rubric)) == size
        outputs[role] = [row["raw_output"] for row in json.loads(raw)["item_results"]]

    pairs = list(zip(dataset, outputs["left"], outputs["right"], strict=True))
    changes = [(x, a, b) for x, a, b in pairs if a != b]
    budget = 2 * len(changes)
    pair = spec | records | pins
    saved = compare_saved(**pair)
    if size == 1:
        assert saved["action"] == "KEEP" and saved["gain"] == 0
        print("1 item, no changes: saved KEEP")
        return
    assert saved["action"] == "SWITCH" and saved["gain"] > 0
    scoring = dict(**pair, left_judge=arms[0].judge, right_judge=arms[1].judge, max_scores=budget)

    # Each comparison below has its own budget. Running all is for teaching only.
    crossed = compare_crossed(**scoring)
    margin = compare_margin(**scoring, min_gain_bp=bp, early_stop=True)
    anchored = compare_anchored(**scoring, min_gain_bp=bp, anchors=anchors, anchor_pin=anchor_pin)
    for result in (crossed, margin, anchored):
        assert result["action"] == "SWITCH" and result["extra_scores"] == budget

    # Two deterministic checks share a specification. Agreement can hide an error.
    def table(expected):
        rows = []
        for item, old, new in pairs:
            key = str(expected(int(item.input)))
            rows.append(dict(id=item.id, left_ok=old == key, right_ok=new == key))
        return rows

    first = table(lambda n: 2 * n)
    second = table(lambda n: n + n)

    def pin(rows, errors):
        return bind_verdicts(**pins, rule_pin=rule, verdicts=rows, max_bad_rows=errors)

    first_pin, second_pin = pin(first, 1), pin(second, 1)
    evidence = dict(verdicts=first, verdict_pin=first_pin, max_bad_rows=1)
    verified = compare_verified(**scoring, **evidence, rule_pin=rule, min_gain_bp=bp)
    objective = compare_objective(**scoring, **policy, **evidence, objective_pin=objectives[1])
    joint = compare_intersection(
        **scoring, **policy, intersection_pin=intersection,
        first=first, first_pin=first_pin, second=second, second_pin=second_pin,
    )
    assert verified == objective == joint
    print(f"{size} items, {len(changes)} changes: saved {saved['action']}, "
          f"one-error objective {objective}")
    if size == 4:
        assert objective == dict(action="SWITCH", extra_scores=6)
        return

    assert objective == dict(action="DEFER", reason="truth_unknown", extra_scores=0)
    # Only this synthetic exercise treats the fixed answer key as error-free.
    observations = [
        (row["left_ok"], row["right_ok"])
        for row, (_, a, b) in zip(first, pairs, strict=True) if a != b
    ]
    checks = []
    while True:
        step = recheck_step(observations=observations, total_items=size,
                            min_gain_bp=bp, checks=checks)
        if step["state"] != "ASK":
            break
        i = step["next_index"]
        item, old, new = changes[i]
        checks.append((i, old == item.reference, new == item.reference))
    if step["state"] != "SUBSET":
        raise AssertionError("Expected a certified subset from the exact key.")
    certified = [dict(id=changes[i][0].id, left_ok=a, right_ok=b) for i, a, b in checks]
    final = compare_objective(
        **scoring, **policy, objective_pin=objectives[0], max_bad_rows=0,
        verdicts=certified, verdict_pin=pin(certified, 0),
    )
    assert final == dict(action="SWITCH", extra_scores=4)
    print(f"After {len(checks)} exact checks: {step['state']}, certified objective {final}")


if __name__ == "__main__":
    compare(4)
    compare(3)
    compare(1)
