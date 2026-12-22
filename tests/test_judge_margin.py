"""Offline margin checks using pinned records from real PromptTarget runs."""

import hashlib

import pytest

from omegaprompt.core.judge_margin import compare_margin
from omegaprompt.core.paired import bind_evaluation, compare_saved
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeOutcome
from omegaprompt.providers.base import CapabilityEvent, ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


class Echo:
    name = "local"
    model = "echo"

    def __init__(self, same):
        self.same = same

    def call(self, request):
        prefix = "old" if request.user_message in self.same else request.system_prompt
        return ProviderResponse(text=prefix + "/private-" + request.user_message)


class Grader:
    name = "local-grader"

    def __init__(self, side, grades, calls, failed):
        self.side = side
        self.grades = grades
        self.calls = calls
        self.failed = failed
        self.alter = None

    def score(self, *, rubric, item, target_response):
        self.calls.append((self.side, item.id, target_response))
        old, new = self.grades[item.id]
        grade = new if target_response.startswith("new/") else old
        gates = {gate.name: True for gate in rubric.hard_gates}
        if (self.side, item.id) == self.failed:
            gates["valid"] = False
        result = JudgeResult(
            scores=grade if isinstance(grade, dict) else {"q": grade},
            gate_results=gates,
            notes=f"private {self.side} notes on {target_response}",
        )
        outcome = JudgeOutcome(result=result, usage={})
        if self.alter is not None:
            return self.alter(outcome, item, rubric)
        return outcome


class Trial:
    """Each judge's table has one (old answer, new answer) grade pair per row."""

    def __init__(
        self, *, old=((1, 5),), new=((1, 5),), same=(), failed=None, rubric=None
    ):
        ids = "zma"[:len(old)]
        dataset = Dataset.from_items(
            dict(id=k, input=k, metadata={"levels": [1]}) for k in ids
        )
        if rubric is None:
            rubric = JudgeRubric(
                dimensions=[dict(name="q", description="quality", weight=1)],
                hard_gates=[dict(name="valid", description="required")],
            )
        variants = PromptVariants(system_prompts=["old", "new"])
        context = dict(
            split="test", target=Echo.model, judge=Grader.name, protocol="offline",
            variants=hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
        )
        spec = dict(dataset=dataset, rubric=rubric, context=context)
        self.calls = []
        self.pair = spec.copy()
        self.judges = {}
        for i, (role, grades) in enumerate((("left", old), ("right", new))):
            judge = Grader(role, dict(zip(ids, grades, strict=True)), self.calls, failed)
            self.judges[role] = judge
            target = PromptTarget(
                target_provider=Echo(same), judge=judge, variants=variants,
                dataset=dataset, rubric=rubric,
            )
            params = dict(target.neutral_params(), system_prompt_variant=i)
            payload = target.evaluate(params, use_cache=False).model_dump_json()
            self.pair[role] = payload
            self.pair[role + "_pin"] = bind_evaluation(payload, role=role, **spec)
        self.calls.clear()

    def decide(self, *, bp=2500, budget=2):
        return compare_margin(
            **self.pair,
            left_judge=self.judges["left"], right_judge=self.judges["right"],
            min_gain_bp=bp, max_scores=budget,
        )


def assert_deferred(result, trial, attempts):
    assert result["action"] == "DEFER"
    assert type(result["extra_scores"]) is int
    assert result["extra_scores"] == len(trial.calls) == attempts
    assert isinstance(result["reason"], str) and 0 < len(result["reason"]) < 120
    assert "gain" not in result and "private" not in str(result)


@pytest.mark.parametrize(
    "bp,budget,action,attempts",
    [(2500, 4, "SWITCH", 4), (2501, 4, "DEFER", 2), (2500, 3, "DEFER", 0)],
)
def test_noisy_judges_full_mean_and_order(bp, budget, action, attempts):
    # Stored gain is 7/12. Ignoring grade drift on the identical middle answer,
    # each judge improves by 3/12, including an individual loss for the old judge.
    trial = Trial(
        old=((4, 3), (1, 1), (1, 5)),
        new=((2, 4), (5, 5), (3, 4)),
        same=("m",),
    )
    result = trial.decide(bp=bp, budget=budget)
    assert trial.calls == [
        ("right", "z", "old/private-z"),
        ("right", "a", "old/private-a"),
        ("left", "z", "new/private-z"),
        ("left", "a", "new/private-a"),
    ][:attempts]
    if action == "DEFER":
        assert_deferred(result, trial, attempts)
    else:
        assert result["action"] == "SWITCH" and result["extra_scores"] == 4
        assert "private" not in str(result)


def test_original_mean_includes_noisy_identical_answers():
    trial = Trial(old=((1, 5), (5, 5)), new=((1, 5), (2, 2)), same=("m",))
    assert compare_saved(**trial.pair)["gain"] == 0.125
    assert_deferred(trial.decide(bp=1251), trial, 0)
    assert trial.decide(bp=1250)["action"] == "SWITCH"
    assert [call[1] for call in trial.calls] == ["z", "z"]


def test_identical_answers_only_cannot_support_switch():
    trial = Trial(old=((1, 1),), new=((5, 5),), same=("z",))
    assert compare_saved(**trial.pair)["action"] == "SWITCH"
    assert_deferred(trial.decide(), trial, 0)


@pytest.mark.parametrize(
    "old,new,attempts",
    [((1, 5), (5, 5), 1), ((1, 1), (1, 5), 2),
     ((1, 5), (4, 5), 1), ((1, 2), (1, 5), 2)],
)
def test_each_judge_must_independently_meet_minimum(old, new, attempts):
    trial = Trial(old=(old,), new=(new,))
    assert_deferred(trial.decide(bp=2501), trial, attempts)


def test_reverse_mean_also_counts_unchanged_rows():
    trial = Trial(old=((1, 3), (1, 1)), new=((1, 5), (5, 5)), same=("m",))
    assert_deferred(trial.decide(bp=2501), trial, 2)


@pytest.mark.parametrize("bp", [1, 10_000])
def test_inclusive_margin_endpoints_without_gates(bp):
    rubric = JudgeRubric(
        dimensions=[dict(name="q", description="quality", weight=1, scale=(0, 10_000))]
    )
    table = ((0, bp),)
    trial = Trial(old=table, new=table, rubric=rubric)
    result = trial.decide(bp=bp)
    assert result["action"] == "SWITCH" and result["extra_scores"] == 2


def test_exact_decimal_weights_and_distinct_integer_scales():
    rubric = JudgeRubric(dimensions=[
        dict(name="q", description="quality", weight=0.7, scale=(-3, 2)),
        dict(name="v", description="value", weight=0.3, scale=(10, 40)),
    ])
    # 0.7 * 2/5 - 0.3 * 4/30 = 0.24 exactly.
    table = ((dict(q=-1, v=16), dict(q=1, v=12)),)
    trial = Trial(old=table, new=table, rubric=rubric)
    assert_deferred(trial.decide(bp=2401), trial, 0)
    assert trial.decide(bp=2400)["action"] == "SWITCH"


@pytest.mark.parametrize("stage,attempts", [("stored", 0), ("new", 1), ("old", 2)])
def test_rounding_to_half_cannot_authorize_switch(stage, attempts):
    rubric = JudgeRubric(dimensions=[
        dict(name="q", description="quality", weight=1, scale=(0, 10)),
        dict(name="v", description="value", weight=1e-18, scale=(0, 1)),
    ])
    # A five-point gain with v unchanged is strictly less than half. With
    # v improving by one it is strictly greater. Both round to the same float.
    trial = Trial(
        rubric=rubric,
        old=((dict(q=0, v=0), dict(q=5, v=0 if stage == "old" else 1)),),
        new=((dict(q=0, v=1 if stage == "new" else 0),
              dict(q=5, v=0 if stage == "stored" else 1)),),
    )
    assert compare_saved(**trial.pair)["gain"] == 0.5
    assert_deferred(trial.decide(bp=5000), trial, attempts)


class IntSubclass(int):
    pass


@pytest.mark.parametrize("bp", [0, -1, 10_001, True, 1.0, "1", None, IntSubclass(1)])
def test_invalid_threshold_prevents_calls(bp):
    trial = Trial()
    assert_deferred(trial.decide(bp=bp), trial, 0)


@pytest.mark.parametrize("budget", [1, 0, -1, False, 2.0, "2", None, IntSubclass(2)])
def test_invalid_or_short_budget_prevents_calls(budget):
    trial = Trial()
    assert_deferred(trial.decide(budget=budget), trial, 0)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("fault", ["absent", "same", "missing_score", "noncallable"])
def test_both_scorers_checked_before_first_call(side, fault):
    trial = Trial()
    if fault == "absent":
        trial.judges[side] = None
    elif fault == "same":
        trial.judges["right"] = trial.judges["left"]
    elif fault == "missing_score":
        trial.judges[side] = object()
    else:
        trial.judges[side].score = 1
    assert_deferred(trial.decide(), trial, 0)


@pytest.mark.parametrize("case", ["KEEP", "BLOCK", "left_pin", "right_pin"])
def test_original_non_switch_precedes_new_options(case):
    trial = Trial(
        new=((1, 1),) if case == "KEEP" else ((1, 5),),
        failed=("right", "z") if case == "BLOCK" else None,
    )
    if case.endswith("_pin"):
        trial.pair[case] = "private broken pin"
    original = compare_saved(**trial.pair)
    result = trial.decide(bp=0, budget=0)
    assert original["action"] == ("DEFER" if case.endswith("_pin") else case)
    assert all(result[k] == v for k, v in original.items() if k != "schema")
    assert not trial.calls and result["extra_scores"] == 0
    if case.endswith("_pin"):
        assert_deferred(result, trial, 0)


def test_failed_stored_baseline_gate_defers_even_on_unchanged_row():
    trial = Trial(
        old=((1, 5), (1, 1)), new=((1, 5), (1, 1)),
        same=("m",), failed=("left", "m"),
    )
    assert compare_saved(**trial.pair)["action"] == "SWITCH"
    assert_deferred(trial.decide(), trial, 0)


@pytest.mark.parametrize("side,attempts", [("right", 1), ("left", 2)])
@pytest.mark.parametrize(
    "field,value",
    [
        ("scores", {}),
        ("scores", {"q": 1, "unknown": 1}),
        ("scores", {"q": True}),
        ("scores", {"q": 1.0}),
        ("scores", {"q": 0}),
        ("scores", {"q": 6}),
        ("scores", None),
        ("gate_results", {}),
        ("gate_results", {"valid": False}),
        ("gate_results", {"valid": 1}),
        ("gate_results", {"valid": True, "extra": True}),
        ("gate_results", None),
        ("degraded_capabilities", ()),
        ("degraded_capabilities", [
            CapabilityEvent(
                capability="schema", requested="strict", applied="none",
                reason="private fallback", user_visible_note="private details",
            )
        ]),
        ("result", {"scores": {"q": 1}, "gate_results": {"valid": True}}),
        ("outcome", None),
        ("outcome", (JudgeResult(scores={"q": 1}, gate_results={"valid": True}), {})),
    ],
)
def test_malformed_or_degraded_outcomes_stop_immediately(side, attempts, field, value):
    def corrupt(outcome, item, rubric):
        if field == "outcome":
            return value
        target = outcome.result if field in ("scores", "gate_results") else outcome
        setattr(target, field, value)
        return outcome

    trial = Trial()
    trial.judges[side].alter = corrupt
    assert_deferred(trial.decide(budget=20), trial, attempts)


def test_zero_weight_grades_are_still_validated():
    rubric = JudgeRubric(dimensions=[
        dict(name="q", description="quality", weight=1),
        dict(name="v", description="value", weight=0),
    ])
    table = ((dict(q=1, v=1), dict(q=5, v=1)),)
    trial = Trial(old=table, new=table, rubric=rubric)

    def corrupt(outcome, item, rubric):
        outcome.result.scores["v"] = 6
        return outcome

    trial.judges["right"].alter = corrupt
    assert_deferred(trial.decide(), trial, 1)


@pytest.mark.parametrize("side,attempts", [("right", 2), ("left", 5)])
def test_partial_gates_on_middle_row_stop_before_next_answer(side, attempts):
    rubric = JudgeRubric(
        dimensions=[dict(name="q", description="quality", weight=1)],
        hard_gates=[
            dict(name="valid", description="required"),
            dict(name="complete", description="all parts answered"),
        ],
    )
    table = ((1, 5),) * 3
    trial = Trial(old=table, new=table, rubric=rubric)

    def drop_gate(outcome, item, rubric):
        if item.id == "m":
            del outcome.result.gate_results["complete"]
        return outcome

    trial.judges[side].alter = drop_gate
    assert_deferred(trial.decide(budget=6), trial, attempts)
    assert trial.calls[-1][:2] == (side, "m")


@pytest.mark.parametrize("side,attempts", [("right", 2), ("left", 5)])
def test_late_exception_is_counted_and_redacted_without_retry(side, attempts):
    def fail(outcome, item, rubric):
        if item.id == "m":
            raise RuntimeError("private scoring error")
        return outcome

    table = ((1, 5),) * 3
    trial = Trial(old=table, new=table)
    trial.judges[side].alter = fail
    result = trial.decide(budget=50)
    assert_deferred(result, trial, attempts)
    assert trial.calls[-1][:2] == (side, "m")
    assert "RuntimeError" not in str(result)


@pytest.mark.parametrize("side,attempts", [("right", 1), ("left", 2)])
@pytest.mark.parametrize("fault", ["input", "metadata", "weight", "gate"])
def test_input_mutation_is_isolated_and_rejected(side, attempts, fault):
    def mutate(outcome, item, rubric):
        if fault == "input":
            item.input = "private replacement"
        elif fault == "metadata":
            item.metadata["levels"][0] = True
        elif fault == "weight":
            rubric.dimensions[0].weight = True
        else:
            rubric.hard_gates[0].description = "private replacement"
        return outcome

    trial = Trial()
    before = compare_saved(**trial.pair)
    trial.judges[side].alter = mutate
    assert_deferred(trial.decide(), trial, attempts)
    assert compare_saved(**trial.pair) == before


def test_fresh_objects_for_each_call_and_free_form_notes_ignored():
    inputs = []

    def observe(outcome, item, rubric):
        inputs.append((item, rubric))
        outcome.result.notes = "private notes for " + item.id
        return outcome

    table = ((1, 5),) * 2
    trial = Trial(old=table, new=table)
    for judge in trial.judges.values():
        judge.alter = observe
    result = trial.decide(budget=4)
    assert result["action"] == "SWITCH" and "private" not in str(result)
    assert len({id(item.metadata) for item, _ in inputs}) == 4
    assert len({id(rubric.dimensions[0]) for _, rubric in inputs}) == 4


def _with_stop(trial, *, bp=5000, budget=2, early_stop=True):
    return compare_margin(
        **trial.pair,
        left_judge=trial.judges["left"], right_judge=trial.judges["right"],
        min_gain_bp=bp, max_scores=budget, early_stop=early_stop,
    )


@pytest.mark.parametrize("flag", [0, 1, 1.0, "False", None, []])
def test_early_stop_requires_an_actual_bool(flag):
    trial = Trial()
    assert_deferred(_with_stop(trial, early_stop=flag), trial, 0)


@pytest.mark.parametrize("action", ["KEEP", "BLOCK", "DEFER"])
def test_original_action_precedes_invalid_early_stop(action):
    trial = Trial(
        new=((1, 1),) if action == "KEEP" else ((1, 5),),
        failed=("right", "z") if action == "BLOCK" else None,
    )
    if action == "DEFER":
        trial.pair["left_pin"] = "bad pin"
    original = trial.decide()
    assert original["action"] == action
    assert _with_stop(trial, early_stop=1) == original
    assert not trial.calls


@pytest.mark.parametrize("old,new,default_calls", [(1, 3, 1), (3, 5, 2)])
def test_either_impossible_bound_stops_before_first_call(old, new, default_calls):
    # The unchanged row inflates stored gain to 6/8. Only the changed row
    # can contribute to each judge's gain, capped at 2/8 for one of them.
    trial = Trial(old=((old, 5), (1, 1)), new=((1, new), (5, 5)), same=("m",))
    assert compare_saved(**trial.pair)["gain"] == 0.75
    default = trial.decide(bp=5000)
    assert_deferred(default, trial, default_calls)
    trial.calls.clear()
    explicit = _with_stop(trial, early_stop=False)
    assert explicit == default
    assert_deferred(explicit, trial, default_calls)
    trial.calls.clear()
    assert_deferred(_with_stop(trial), trial, 0)


def test_bound_at_threshold_requires_full_budget_and_both_scores():
    trial = Trial(old=((1, 5), (1, 1)), new=((1, 5), (5, 5)), same=("m",))
    assert_deferred(_with_stop(trial, budget=1), trial, 0)
    result = _with_stop(trial, budget=2)
    assert result["action"] == "SWITCH" and result["extra_scores"] == 2
    assert result["gain"] == 1.0  # Stored gain, even though each judge gains 0.5.
    assert trial.calls == [
        ("right", "z", "old/private-z"),
        ("left", "z", "new/private-z"),
    ]


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("bp,stop_at", [(7500, 1), (5000, 2)])
def test_stops_on_first_unattainable_prefix_in_either_direction(side, bp, stop_at):
    # The best possible total drops from 12 to 8 to 5. Targets are 9 and 6.
    perfect = ((1, 5),) * 3
    trial = Trial(
        old=((1, 1), (1, 2), (1, 5)) if side == "left" else perfect,
        new=((5, 5), (4, 5), (1, 5)) if side == "right" else perfect,
    )
    attempts = stop_at + (3 if side == "left" else 0)
    assert_deferred(_with_stop(trial, bp=bp, budget=5), trial, 0)
    assert_deferred(_with_stop(trial, bp=bp, budget=6), trial, attempts)
    prefix = trial.calls.copy()
    trial.calls.clear()
    assert_deferred(trial.decide(bp=bp, budget=6), trial, 3 if side == "right" else 6)
    assert prefix == trial.calls[:attempts]
    assert [call[1] for call in prefix] == list("zmazma"[:attempts])


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("shortfall", [0, 1])
def test_weighted_remaining_bound_distinguishes_float_tie(side, shortfall):
    rubric = JudgeRubric(dimensions=[
        dict(name="q", description="quality", weight=1, scale=(-3, 7)),
        dict(name="v", description="value", weight=1e-18, scale=(10, 12)),
    ])
    low, mid, high = dict(q=-3, v=10), dict(q=2, v=11), dict(q=7, v=12)
    # The second row can contribute at most half a point in the tested
    # direction. One step of v below the required first half rounds away.
    perfect = ((low, high),) * 2
    if side == "right":
        old = perfect
        new = ((dict(q=2, v=11 + shortfall), high), (low, mid))
    else:
        old = ((low, dict(q=2, v=11 - shortfall)), (mid, high))
        new = perfect
    trial = Trial(old=old, new=new, rubric=rubric)
    result = _with_stop(trial, budget=4)
    if shortfall:
        assert_deferred(result, trial, 1 if side == "right" else 3)
    else:
        assert result["action"] == "SWITCH" and result["extra_scores"] == 4
        assert len(trial.calls) == 4


def test_early_stop_never_skips_late_validation_after_sufficient_gain():
    def corrupt(outcome, item, rubric):
        if item.id == "a":
            outcome.result.scores["q"] = True
        return outcome

    table = ((1, 5),) * 3
    trial = Trial(old=table, new=table)
    trial.judges["left"].alter = corrupt
    assert_deferred(_with_stop(trial, budget=6), trial, 6)
