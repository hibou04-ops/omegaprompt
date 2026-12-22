"""교집합의 독립 전수검사와 실제 PromptTarget 저장 기록을 이용한 오프라인 검사."""

import hashlib
import json
import re
from copy import deepcopy
from itertools import product
from unittest.mock import patch

import pytest

from omegaprompt.core import judge_objective, judge_verdicts, paired
from omegaprompt.core.judge_intersection import (
    bind_intersection,
    compare_intersection,
    intersection_bounds,
)
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.llm_judge import LLMJudge
from omegaprompt.providers.base import CapabilityTier, ProviderCapabilities, ProviderResponse
from omegaprompt.targets.paired_context import capture_context
from omegaprompt.targets.prompt_target import PromptTarget

WIN, LOSS = (False, True), (True, False)
NONE, BOTH = (False, False), (True, True)
RULE = hashlib.sha256(b"offline binary criterion v1").hexdigest()
ROLES = ("left", "right")
IDS = ("private-z", "private-a", " private-z ", "private-é", "private-5")
ALL = ["style", "detail", "precision"]


def distance(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def net(truth):
    return sum(new for _, new in truth) - sum(old for old, _ in truth)


@pytest.mark.parametrize("size", range(5))
def test_every_small_pair_against_all_possible_truths(size):
    tables = list(product((NONE, WIN, LOSS, BOTH), repeat=size))
    feasible = {a: {t for t in tables if distance(a, t) <= 1} for a in tables}
    for a, b in product(tables, repeat=2):
        first, second = list(a), list(b)
        values = [net(t) for t in feasible[a] & feasible[b]]
        if values:
            bounds = intersection_bounds(first, second)
            assert type(bounds) is tuple and all(type(x) is int for x in bounds)
            assert bounds == (min(values), max(values))
        else:
            with pytest.raises(ValueError):
                intersection_bounds(first, second)
        assert tuple(first) == a and tuple(second) == b


def test_shared_error_and_disputes_at_opposite_ends_of_a_long_table():
    first = [WIN] * 100_000
    second = first.copy()
    assert intersection_bounds(first, second) == (99_998, 100_000)
    first[0] = NONE
    second[0] = BOTH
    assert intersection_bounds(first, second) == (99_998, 100_000)
    second[-1] = LOSS
    assert intersection_bounds(first, second) == (99_997, 99_999)


class Text(str):
    pass


class Number(int):
    pass


class Rows(list):
    pass


class Row(dict):
    pass


class Bits(tuple):
    pass


@pytest.mark.parametrize("bad", [
    None, (WIN,), Rows([WIN]), [], [WIN, WIN], [Bits(WIN)], [list(WIN)], [None],
    [(True,)], [(True, True, False)], [(False, None)], [(None, True)],
    [(0, True)], [(False, 1)], [(Number(0), True)], [(False, "private")],
])
def test_bounds_reject_malformed_input_on_either_side(bad):
    for a, b in ((bad, [WIN]), ([WIN], bad)):
        with pytest.raises(ValueError) as error:
            intersection_bounds(a, b)
        assert 0 < len(str(error.value)) < 100 and "private" not in str(error.value)


class Answers:
    name = "offline"
    model = "fixed-answers"

    def __init__(self, same):
        self.same = same
        self.calls = 0

    def answer(self, i, role):
        suffix = " \n" if role == "right" and i not in self.same else ""
        return f"private-answer-{i}" + suffix

    def call(self, request):
        self.calls += 1
        return ProviderResponse(text=self.answer(int(request.user_message), request.system_prompt))


class Grades:
    name = "offline"
    model = "fixed-grades"

    def __init__(self, role, calls, prefer_new, failed, stored_loss):
        self.role = role
        self.calls = calls
        self.failed = failed
        self.stored_loss = stored_loss
        self.style = 5 if (role == "right") == prefer_new else 1

    def capabilities(self):
        return ProviderCapabilities(
            provider=self.name, tier=CapabilityTier.LOCAL,
            supports_llm_judge=True, supports_strict_schema=True,
        )

    def call(self, request):
        payload = json.loads(request.user_message)
        i = int(payload["input"]["text"])
        self.calls.append((self.role, i, payload["target_response"]["text"]))
        result = JudgeResult(
            scores=dict(
                precision=1, detail=4 if self.stored_loss == (self.role, i) else 5,
                style=self.style,
            ),
            gate_results=dict(safe=True, valid=self.failed != (self.role, i)),
            notes="private notes",
        )
        return ProviderResponse(parsed=result)


def labels(bits):
    return [
        dict(id=IDS[i], left_ok=old, right_ok=new)
        for i, (old, new) in enumerate(bits)
    ]


class Trial:
    def __init__(
        self, first=(WIN,) * 3, second=None, *, bp=1, same=(), prefer_new=False,
        failed=None, stored_loss=None, advisory=("style",),
    ):
        n = len(first)
        self.calls = []
        self.answers = Answers(same)
        dataset = Dataset.from_items(
            dict(id=IDS[i], input=str(i), reference="private", metadata={"n": [i]})
            for i in range(n)
        )
        rubric = JudgeRubric(
            dimensions=[
                dict(name="style", description="style", weight=10),
                dict(name="detail", description="detail", weight=1e-12),
                dict(name="precision", description="precision", weight=1),
            ],
            hard_gates=[
                dict(name="safe", description="safe"), dict(name="valid", description="valid"),
            ],
        )
        targets = [
            PromptTarget(
                target_provider=self.answers, dataset=dataset, rubric=rubric,
                variants=PromptVariants(system_prompts=list(ROLES)),
                judge=LLMJudge(provider=Grades(role, self.calls, prefer_new, failed, stored_loss)),
            )
            for role in ROLES
        ]
        context = capture_context(targets[0], "offline", split="test")
        self.spec = dict(dataset=dataset, rubric=rubric, context=context)
        self.policy = dict(rule_pin=RULE, min_gain_bp=bp, advisory_dimensions=list(advisory))
        self.pin = bind_intersection(**self.spec, **self.policy)
        self.pair = {}
        self.judges = {}
        for index, (role, target) in enumerate(zip(ROLES, targets, strict=True)):
            assert capture_context(target, "offline", split="test") == context
            params = dict(target.neutral_params(), system_prompt_variant=index)
            payload = target.evaluate(params, use_cache=False).model_dump_json()
            self.pair[role] = payload
            self.pair[role + "_pin"] = paired.bind_evaluation(payload, role=role, **self.spec)
            self.judges[role + "_judge"] = target.judge
        assert len(self.calls) == self.answers.calls == 2 * n
        self.calls.clear()
        a, b = labels(first), labels(first if second is None else second)
        self.evidence = dict(first=a, second=b, first_pin=self.bind(a), second_pin=self.bind(b))
        self.budget = 2 * (n - len(same))

    def bind(self, rows, **changes):
        args = dict(
            left_pin=self.pair["left_pin"], right_pin=self.pair["right_pin"],
            rule_pin=RULE, max_bad_rows=1, verdicts=rows,
        )
        return judge_verdicts.bind_verdicts(**(args | changes))

    def decide(self, **changes):
        self.calls.clear()
        args = dict(
            **self.spec, **self.pair, **self.policy, **self.judges, **self.evidence,
            intersection_pin=self.pin, max_scores=self.budget,
        ) | changes
        original = deepcopy((args["first"], args["second"], args["advisory_dimensions"]))
        result = compare_intersection(**args)
        assert original == (args["first"], args["second"], args["advisory_dimensions"])
        assert self.answers.calls == 2 * len(self.spec["dataset"])
        assert type(result) is dict and type(result["extra_scores"]) is int
        assert result["extra_scores"] == len(self.calls)
        assert "private" not in str(result) and "RuntimeError" not in str(result)
        return result


def deferred(result, reason=None, attempts=0):
    assert result.keys() == {"action", "extra_scores", "reason"}
    assert result["action"] == "DEFER" and result["extra_scores"] == attempts
    assert type(result["reason"]) is str and 0 < len(result["reason"]) < 100
    if reason is not None:
        assert result["reason"] == reason


def test_two_sources_certify_when_each_one_alone_defers():
    trial = Trial([WIN, WIN, NONE], [WIN, WIN, BOTH], bp=3333)
    assert paired.compare_saved(**trial.pair, **trial.spec)["action"] == "KEEP"
    for source in ("first", "second"):
        objective = dict(**trial.spec, **trial.policy, max_bad_rows=1)
        result = judge_objective.compare_objective(
            **trial.pair, **trial.judges, **objective, max_scores=6,
            objective_pin=judge_objective.bind_objective(**objective),
            verdicts=trial.evidence[source], verdict_pin=trial.evidence[source + "_pin"],
        )
        deferred(result, "truth_unknown")
        assert not trial.calls
    assert trial.decide() == dict(action="SWITCH", extra_scores=6)


@pytest.mark.parametrize("a,b,minimum", [
    ([WIN, BOTH, WIN, WIN], [WIN, BOTH, WIN, WIN], 1),
    ([WIN, WIN, NONE], [WIN, WIN, BOTH], 1),
    ([WIN, WIN, WIN, LOSS], [WIN, WIN, NONE, WIN], 1),
    ([WIN, BOTH, NONE], [WIN, NONE, BOTH], 1),
    ([WIN, WIN, WIN], [LOSS, LOSS, WIN], 1),
])
def test_single_conditional_up30_call_attains_a_feasible_minimum_in_either_order(a, b, minimum):
    trial = Trial(a, b)
    evidence = trial.evidence
    for x, y in (("first", "second"), ("second", "first")):
        with patch.object(
            judge_objective, "compare_objective", wraps=judge_objective.compare_objective,
        ) as run:
            result = trial.decide(
                first=evidence[x], first_pin=evidence[x + "_pin"],
                second=evidence[y], second_pin=evidence[y + "_pin"],
            )
        assert result == dict(action="SWITCH", extra_scores=trial.budget)
        run.assert_called_once()
        case = run.call_args.kwargs
        assert case["max_bad_rows"] == 0 and case["rule_pin"] != RULE
        assert case["objective_pin"] != trial.pin
        assert [r["id"] for r in case["verdicts"]] == list(IDS[:len(a)])
        truth = [(r["left_ok"], r["right_ok"]) for r in case["verdicts"]]
        assert distance(a, truth) <= 1 and distance(b, truth) <= 1
        assert net(truth) == minimum


@pytest.mark.parametrize("a,b,bp,reason", [
    ([WIN, WIN], [WIN, WIN], 1, "truth_unknown"),
    ([WIN, WIN, NONE], [WIN, WIN, BOTH], 3334, "truth_unknown"),
    ([WIN, WIN, NONE], [WIN, WIN, BOTH], 10_000, "truth_unknown"),
    ([WIN, WIN, WIN], [LOSS, LOSS, WIN], 3334, "truth_insufficient"),
    ([NONE, NONE, NONE], [BOTH, BOTH, BOTH], 1, "inconsistent"),
    ([WIN, WIN, WIN], [LOSS, NONE, BOTH], 1, "inconsistent"),
])
def test_truth_veto_precedes_reduction_even_for_saved_switch(a, b, bp, reason):
    trial = Trial(a, b, bp=bp, prefer_new=True)
    assert paired.compare_saved(**trial.pair, **trial.spec)["action"] == "SWITCH"
    with patch.object(
        judge_objective, "compare_objective", wraps=judge_objective.compare_objective,
    ) as run:
        deferred(trial.decide(), reason)
    run.assert_not_called()


@pytest.mark.parametrize("bp,reason", [
    (2000, None), (2001, "truth_unknown"), (6000, "truth_unknown"),
    (6001, "truth_insufficient"),
])
def test_filter_identical_answers_before_intersection_but_keep_full_denominator(bp, reason):
    trial = Trial(
        [WIN, NONE, WIN, NONE, NONE], [WIN, BOTH, WIN, BOTH, BOTH], same=(1, 3), bp=bp,
    )
    if reason:
        deferred(trial.decide(), reason)
    else:
        assert trial.decide() == dict(action="SWITCH", extra_scores=6)
        assert trial.calls == [
            (role, i, trial.answers.answer(i, other))
            for role, other in (("right", "left"), ("left", "right"))
            for i in (0, 2, 4)
        ]


def test_entirely_unchanged_tables_may_disagree_but_cannot_gain():
    trial = Trial([NONE] * 3, [BOTH] * 3, same=(0, 1, 2))
    deferred(trial.decide(), "truth_insufficient")


def test_unchanged_dispute_does_not_protect_two_wins_from_a_shared_error():
    trial = Trial([WIN, WIN, NONE], [WIN, WIN, BOTH], same=(2,))
    deferred(trial.decide(), "truth_unknown")


def test_saved_switch_at_the_exact_minimum_when_both_sources_must_be_wrong():
    trial = Trial([WIN, WIN], [NONE, NONE], bp=5000, prefer_new=True)
    assert paired.compare_saved(**trial.pair, **trial.spec)["action"] == "SWITCH"
    assert trial.decide() == dict(action="SWITCH", extra_scores=4)
    deferred(Trial([WIN, WIN], [NONE, NONE], bp=5001).decide(), "truth_insufficient")


def test_distinct_policy_commitment_covers_every_input_and_canonicalizes_sets():
    trial = Trial(advisory=ALL)
    base = trial.spec | trial.policy
    pin = trial.pin
    assert type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin)
    reordered = dict(
        advisory_dimensions=ALL[::-1], context=dict(reversed(base["context"].items())),
    )
    assert bind_intersection(**(base | reordered)) == pin
    assert trial.decide(**reordered) == dict(action="SWITCH", extra_scores=6)
    for budget in (0, 1):
        old_pin = judge_objective.bind_objective(**base, max_bad_rows=budget)
        assert old_pin != pin
        deferred(trial.decide(intersection_pin=old_pin))

    dataset = deepcopy(base["dataset"])
    dataset.items[0].metadata["n"].append(1)
    rubric = deepcopy(base["rubric"])
    rubric.hard_gates[0].description += "!"
    for change in (
        dict(dataset=dataset), dict(rubric=rubric),
        dict(context=base["context"] | {"protocol": "different"}),
        dict(rule_pin="a" * 64), dict(min_gain_bp=2), dict(advisory_dimensions=["style"]),
    ):
        assert bind_intersection(**(base | change)) != pin
        deferred(trial.decide(**change))


def test_invalid_policy_never_binds_or_scores():
    trial = Trial()
    base = trial.spec | trial.policy
    for field, values in (
        ("min_gain_bp", (True, Number(1), 1.0, 0, -1, 10_001, None)),
        ("advisory_dimensions", (
            [], ("style",), Rows(["style"]), [Text("style")], ["style", "style"], ["private"],
        )),
        ("rule_pin", (None, RULE.upper(), Text(RULE), RULE + "\n")),
        ("context", (None, Row(base["context"]), base["context"] | {"split": "train"})),
        ("dataset", (base["dataset"].model_dump(), Dataset(items=[]))),
        ("rubric", (base["rubric"].model_dump(), None)),
    ):
        for value in values:
            change = {field: value}
            with pytest.raises(ValueError) as error:
                bind_intersection(**(base | change))
            assert "private" not in str(error.value)
            deferred(trial.decide(**change))


def test_each_pin_is_mandatory_and_specific_to_role_rule_budget_and_table():
    trial = Trial([WIN, WIN, NONE], [WIN, WIN, BOTH])
    pins = dict(
        left_pin=trial.pair["left_pin"], right_pin=trial.pair["right_pin"],
        intersection_pin=trial.pin, first_pin=trial.evidence["first_pin"],
        second_pin=trial.evidence["second_pin"], rule_pin=RULE,
    )
    for field, pin in pins.items():
        for value in (None, Text(pin), pin.upper(), pin + " ", "f" * 64):
            deferred(trial.decide(**{field: value}))
    deferred(trial.decide(first_pin=pins["second_pin"], second_pin=pins["first_pin"]))
    for side in ("first", "second"):
        for change in (
            dict(max_bad_rows=0), dict(max_bad_rows=2), dict(rule_pin="b" * 64),
            dict(left_pin=pins["right_pin"], right_pin=pins["left_pin"]),
        ):
            other = trial.bind(trial.evidence[side], **change)
            deferred(trial.decide(**{side + "_pin": other}))
        deferred(trial.decide(**{side: labels([WIN] * 3)}))


def test_rebinding_both_sources_cannot_update_the_precommitted_policy():
    trial = Trial()
    trial.spec["context"]["protocol"] += "!"
    for role in ROLES:
        trial.pair[role + "_pin"] = paired.bind_evaluation(
            trial.pair[role], role=role, **trial.spec,
        )
    for side in ("first", "second"):
        trial.evidence[side + "_pin"] = trial.bind(trial.evidence[side])
    assert paired.compare_saved(**trial.pair, **trial.spec)["action"] == "KEEP"
    deferred(trial.decide(), "invalid_intersection_pin")


@pytest.mark.parametrize("side", ("first", "second"))
def test_even_fresh_up29_pins_cannot_authorize_partial_unordered_or_conflicting_rows(side):
    trial = Trial([WIN, NONE, WIN, WIN], same=(1,))
    rows = trial.evidence[side]
    for bad in (
        [], rows[:1] + rows[2:], rows[:-1], rows + [dict(rows[0], id=IDS[4])],
        rows[::-1], [dict(rows[0], id="private-Z"), *rows[1:]],
        labels([WIN, WIN, WIN, WIN]), labels([WIN, LOSS, WIN, WIN]),
        labels([WIN, (None, None), WIN, WIN]), labels([(None, True), NONE, WIN, WIN]),
        labels([(False, None), NONE, WIN, WIN]),
    ):
        deferred(trial.decide(**{side: bad, side + "_pin": trial.bind(bad)}))


@pytest.mark.parametrize("side", ("first", "second"))
def test_strict_up29_shapes_keys_ids_and_bits(side):
    trial = Trial()
    rows = trial.evidence[side]
    row = rows[0]
    for bad in (None, tuple(rows), Rows(rows)):
        deferred(trial.decide(**{side: bad}))
    for bad in (
        None, Row(row), rows[1], (row,), {"id": IDS[0], "left_ok": False},
        dict(row, other="private"), {Text(k): v for k, v in row.items()},
        dict(row, id=Text(IDS[0])), dict(row, id=0), dict(row, left_ok=0),
        dict(row, right_ok=1), dict(row, left_ok="private"),
    ):
        deferred(trial.decide(**{side: [bad, *rows[1:]]}))


def test_saved_block_or_defer_has_priority_and_never_returns_saved_details():
    trial = Trial(failed=("right", 1))
    assert paired.compare_saved(**trial.pair, **trial.spec)["action"] == "BLOCK"
    invalid = dict(first=None, second=None, intersection_pin=None, max_scores=False)
    assert trial.decide(**invalid) == dict(action="BLOCK", extra_scores=0)
    damaged = dict(left=trial.pair["left"] + " ")
    saved = paired.compare_saved(**(trial.pair | damaged), **trial.spec)
    assert saved["action"] == "DEFER"
    deferred(trial.decide(**invalid, **damaged), saved["reason"])


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("metadata", [False, True])
def test_adverse_saved_cost_with_matching_pins(role, metadata):
    trial = Trial()
    saved = json.loads(trial.pair[role])
    record = saved["metadata"] if metadata else saved
    record["estimated_cost_units"] = -1.0
    payload = json.dumps(saved)
    trial.pair[role] = payload
    trial.pair[role + "_pin"] = paired.bind_evaluation(payload, role=role, **trial.spec)
    for side in ("first", "second"):
        trial.evidence[side + "_pin"] = trial.bind(trial.evidence[side])
    deferred(trial.decide())


def test_invalid_budgets_and_judges_veto_before_any_call_even_when_all_advisory():
    trial = Trial([WIN, WIN, NONE, WIN], same=(2,), advisory=ALL)
    for budget in (5, 0, -1, 6.0, True, False, Number(6), None):
        deferred(trial.decide(max_scores=budget), "invalid_score_budget")
    for key in trial.judges:
        other = "left_judge" if key == "right_judge" else "right_judge"
        for bad in (None, object(), trial.judges[other]):
            deferred(trial.decide(**{key: bad}), "invalid_judges")
    assert trial.decide(max_scores=6) == dict(action="SWITCH", extra_scores=6)


@pytest.mark.parametrize("index", (0, 1))
def test_original_gates_on_changes_and_identical_answers(index):
    rows = [WIN, NONE, WIN, WIN]
    left = Trial(rows, same=(1,), advisory=ALL, failed=("left", index))
    deferred(left.decide())
    right = Trial(rows, same=(1,), advisory=ALL, failed=("right", index))
    assert right.decide() == dict(action="BLOCK", extra_scores=0)


def test_protected_loss_on_unchanged_row_cannot_be_offset_by_saved_style_gain():
    trial = Trial([WIN, NONE, WIN, WIN], same=(1,), prefer_new=True, stored_loss=("right", 1))
    assert paired.compare_saved(**trial.pair, **trial.spec)["action"] == "SWITCH"
    deferred(trial.decide(), "stored_loss")


@pytest.mark.parametrize("role,attempts", [("right", 1), ("left", 4)])
def test_each_reciprocal_protected_loss_stops_at_first_impossible_prefix(role, attempts):
    trial = Trial(prefer_new=True)
    judge = trial.judges[role + "_judge"]
    score = judge.score

    def change(**args):
        outcome = score(**args)
        if role == "right":
            outcome.result.scores["precision"] = 2
        else:
            outcome.result.scores["detail"] = 4
        return outcome

    judge.score = change
    deferred(trial.decide(), role + "_loss", attempts)


@pytest.mark.parametrize("role,attempts", [("right", 3), ("left", 6)])
@pytest.mark.parametrize("fault", ["gate", "grade", "degraded", "raise", "input", "rubric", "none"])
def test_late_callback_veto_even_with_all_dimensions_advisory(role, attempts, fault):
    trial = Trial(advisory=ALL)
    judge = trial.judges[role + "_judge"]
    score = judge.score

    def change(**args):
        outcome = score(**args)
        if args["item"].id != IDS[2]:
            return outcome
        if fault == "gate":
            outcome.result.gate_results["safe"] = False
        elif fault == "grade":
            outcome.result.scores["style"] = True
        elif fault == "degraded":
            outcome.degraded_capabilities = ["private"]
        elif fault == "raise":
            raise RuntimeError("private error")
        elif fault == "input":
            args["item"].metadata["n"].append(0)
        elif fault == "rubric":
            args["rubric"].hard_gates[0].description += "!"
        else:
            return None
        return outcome

    judge.score = change
    deferred(trial.decide(max_scores=100), "invalid_scoring", attempts)
    assert bind_intersection(**trial.spec, **trial.policy) == trial.pin
