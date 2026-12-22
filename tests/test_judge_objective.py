"""Offline policy checks with real PromptTarget records and independent pins."""

import hashlib
import json
import re

import pytest

from omegaprompt.core import paired
from omegaprompt.core.judge_objective import bind_objective, compare_objective
from omegaprompt.core.judge_verdicts import bind_verdicts, compare_verified
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeError, JudgeOutcome
from omegaprompt.providers.base import ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


RULE = hashlib.sha256(b"offline binary check").hexdigest()
IDS = ("private-z", " private-z ", "private-a", "private-é")
ALL = ["verbosity", "clarity", "coverage"]
ROLES = ("left", "right")


def label(i, left=False, right=True):
    return dict(id=IDS[i], left_ok=left, right_ok=right)


def grade(clarity=0, coverage=12, verbosity=3):
    return dict(clarity=clarity, coverage=coverage, verbosity=verbosity)


def spec(n=2):
    dataset = Dataset.from_items(
        dict(
            id=IDS[i], input=str(i), reference="private reference",
            metadata={"levels": [1, None, {"x": True, "y": 0.5}]},
            source={"revision": 1, "tag": "private tag"},
        )
        for i in range(n)
    )
    rubric = JudgeRubric(
        dimensions=[
            dict(name="clarity", description="clear", weight=1, scale=(-2, 2)),
            dict(name="coverage", description="complete", weight=1e-18, scale=(10, 14)),
            dict(name="verbosity", description="detail", weight=4),
        ],
        hard_gates=[
            dict(name="valid", description="valid format", evaluator="rule"),
            dict(name="safe", description="safe answer"),
        ],
    )
    context = dict(
        split="test", protocol="offline", target=LocalProvider.model, judge=TableJudge.name,
        variants=hashlib.sha256(variants().model_dump_json().encode()).hexdigest(),
    )
    return dict(dataset=dataset, rubric=rubric, context=context)


def variants():
    return PromptVariants(system_prompts=list(ROLES))


class LocalProvider:
    name = "offline"
    model = "table"

    def __init__(self, n, same):
        self.calls = 0
        self.answers = []
        for i in range(n):
            old = f"private-{i}"
            self.answers.append((old, old if i in same else old + " \n"))

    def call(self, request):
        self.calls += 1
        pair = self.answers[int(request.user_message)]
        return ProviderResponse(text=pair[ROLES.index(request.system_prompt)])


class TableJudge:
    name = "offline-grader"

    def __init__(self, role, answers, stored, crossed, calls, failed):
        self.role = role
        self.own = [pair[ROLES.index(role)] for pair in answers]
        self.stored = stored
        self.crossed = crossed
        self.calls = calls
        self.failed = failed
        self.alter = None

    def score(self, *, rubric, item, target_response):
        self.calls.append((self.role, item.id, target_response))
        i = int(item.input)
        table = self.stored if target_response == self.own[i] else self.crossed
        result = JudgeResult(
            scores=table[i], gate_results=dict(valid=True, safe=self.failed != (self.role, i)),
            notes="private notes",
        )
        outcome = JudgeOutcome(result=result, usage={})
        return outcome if self.alter is None else self.alter(outcome, item, rubric)


class Trial:
    """By default both judges prefer the old answer on verbosity only."""

    def __init__(
        self, n=1, *, same=(), left=None, right=None, failed=None,
        rows=None, bp=1, bad=0, advisory=None,
    ):
        self.spec = spec(n)
        self.policy = dict(
            rule_pin=RULE, max_bad_rows=bad, min_gain_bp=bp,
            advisory_dimensions=["verbosity"] if advisory is None else advisory,
        )
        self.objective_pin = bind_objective(**self.spec, **self.policy)
        self.provider = LocalProvider(n, same)
        self.pair = self.spec.copy()
        self.calls = []
        self.judges = {}
        left = left or [grade(verbosity=5)] * n
        right = right or [grade(verbosity=1)] * n
        for i, role in enumerate(ROLES):
            judge = TableJudge(
                role, self.provider.answers, (left, right)[i], (right, left)[i],
                self.calls, failed,
            )
            self.judges[role] = judge
            target = PromptTarget(
                target_provider=self.provider, judge=judge, variants=variants(),
                dataset=self.spec["dataset"], rubric=self.spec["rubric"],
            )
            params = dict(target.neutral_params(), system_prompt_variant=i)
            payload = target.evaluate(params, use_cache=False).model_dump_json()
            self.pair[role] = payload
            self.pair[role + "_pin"] = paired.bind_evaluation(payload, role=role, **self.spec)
        self.calls.clear()
        self.rows = [label(i) for i in range(n) if i not in same] if rows is None else rows
        self.verdict_pin = self.bind_evidence()

    def bind_evidence(self, **changes):
        inputs = dict(
            left_pin=self.pair["left_pin"], right_pin=self.pair["right_pin"],
            verdicts=self.rows, rule_pin=RULE, max_bad_rows=self.policy["max_bad_rows"],
        )
        return bind_verdicts(**(inputs | changes))

    def options(self):
        return dict(
            **self.pair, **self.policy, objective_pin=self.objective_pin,
            verdicts=self.rows, verdict_pin=self.verdict_pin,
            left_judge=self.judges["left"], right_judge=self.judges["right"],
            max_scores=2 * len(self.spec["dataset"]),
        )

    def decide(self, **changes):
        self.calls.clear()
        result = compare_objective(**(self.options() | changes))
        assert self.provider.calls == 2 * len(self.provider.answers)
        assert type(result) is dict and type(result["extra_scores"]) is int
        assert result["extra_scores"] == len(self.calls)
        assert "private" not in str(result) and "RuntimeError" not in str(result)
        return result


def deferred(result, attempts=0, reason=None):
    assert result.keys() == {"action", "extra_scores", "reason"}
    assert result["action"] == "DEFER" and result["extra_scores"] == attempts
    assert type(result["reason"]) is str and 0 < len(result["reason"]) < 100
    if reason is not None:
        assert result["reason"] == reason


def test_full_objective_gain_can_restore_keep_only_under_the_opt_in_policy():
    trial = Trial(bp=10_000)
    old = trial.options()
    del old["objective_pin"], old["advisory_dimensions"]
    assert paired.compare_saved(**trial.pair)["action"] == "KEEP"
    assert compare_verified(**old) == {"action": "KEEP", "extra_scores": 0}
    assert trial.decide() == {"action": "SWITCH", "extra_scores": 2}
    assert compare_verified(**old) == {"action": "KEEP", "extra_scores": 0}
    assert len(trial.calls) == 2


@pytest.mark.parametrize("rows,bad", [
    ([label(3), label(0)], 0),  # One omitted change could lose.
    ([label(2, None, True), label(3), label(0, False, None)], 0),
    ([label(3), label(2), label(1, True, True), label(0)], 1),
])
@pytest.mark.parametrize("bp,reason", [
    (2500, None), (2501, "truth_unknown"), (7500, "truth_unknown"),
    (7501, "truth_insufficient"),
])
def test_sharp_bounds_over_full_dataset_and_exact_crossing_order(rows, bad, bp, reason):
    # All three cases admit [1, 3] net gains on four items.
    trial = Trial(4, same=(1,), rows=rows, bad=bad, bp=bp)
    result = trial.decide(max_scores=6)
    if reason:
        deferred(result, reason=reason)
    else:
        assert result == {"action": "SWITCH", "extra_scores": 6}
        assert trial.calls == [
            (role, IDS[i], trial.provider.answers[i][side])
            for role, side in (("right", 0), ("left", 1))
            for i in (0, 2, 3)
        ]


@pytest.mark.parametrize("rows,reason", [
    ([], "truth_unknown"), ([label(0, None, None)], "truth_unknown"),
    ([label(0, True, False)], "truth_insufficient"),
    ([label(0, None, False)], "truth_insufficient"),
])
def test_even_saved_switch_cannot_impute_correctness(rows, reason):
    trial = Trial(rows=rows, left=[grade(-2)], right=[grade(2)])
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide(), reason=reason)


def test_unchanged_outputs_never_count_as_verified_improvements():
    trial = Trial(same=(0,), left=[grade(-2)], right=[grade(2)], bad=10)
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide(), reason="truth_insufficient")


@pytest.mark.parametrize("last", [label(3), label(3, True, False), dict(label(3), id="other")])
def test_contradictory_or_unmatched_labels_veto_even_with_a_valid_pin(last):
    trial = Trial(4, same=(3,), rows=[label(0), label(1), label(2), last], bad=1)
    deferred(trial.decide())


@pytest.mark.parametrize("stage,attempts", [("stored", 0), ("right", 1), ("left", 2)])
def test_loss_on_tiny_protected_dimension_cannot_be_offset_by_other_gains(stage, attempts):
    trial = Trial(
        left=[grade(-2, 12, 1)], right=[grade(2, 11 if stage == "stored" else 12, 5)],
    )
    trial.judges["right"].crossed = [grade(-2, 13 if stage == "right" else 12, 1)]
    trial.judges["left"].crossed = [grade(2, 11 if stage == "left" else 12, 5)]
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide(), attempts)


def test_stored_comparison_includes_identical_rows_but_crossed_comparisons_do_not():
    trial = Trial(2, same=(1,), left=[grade(), grade(2)], right=[grade(), grade(1)])
    deferred(trial.decide())
    trial = Trial(2, same=(1,), left=[grade(), grade(-2)], right=[grade(), grade(2)])
    trial.judges["right"].crossed = [grade(1), grade(-2)]
    deferred(trial.decide(), 1)
    trial.judges["right"].crossed = [grade(), grade(-2)]
    trial.judges["left"].crossed = [grade(-1), grade(2)]
    deferred(trial.decide(), 2)


@pytest.mark.parametrize("bp", [3333, 3334])
def test_saved_switch_with_offsetting_rows_and_one_net_verified_win(bp):
    # Drift on the unchanged row exactly offsets both stored protected losses.
    # On the two changes each judge gives identical protected totals.
    left = [grade(1, 13, 1), grade(-1, 11, 1), grade(0, 12, 1)]
    right = [grade(-1, 11, 5), grade(1, 13, 5), grade(0, 12, 5)]
    trial = Trial(
        3, same=(1,), left=left, right=right, bp=bp,
        rows=[label(0), label(2, True, True)],
    )
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    trial.judges["right"].crossed = right
    trial.judges["left"].crossed = left
    if bp == 3333:
        assert trial.decide(max_scores=4) == {"action": "SWITCH", "extra_scores": 4}
    else:
        deferred(trial.decide(), reason="truth_insufficient")


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("center,grades,stop", [
    (-1, [2, -2, -2], 1),
    (0, [2, 1, -2], 2),
    (0, [2, 0, -1], 3),
    (0, [2, 0, -2], None),  # The last row can still recover equality.
])
def test_first_impossible_prefix_in_either_direction(role, center, grades, stop):
    sign = 1 if role == "right" else -1
    stored = [grade(sign * center)] * 3
    trial = Trial(3, left=stored, right=stored, bp=10_000)
    trial.judges[role].crossed = [grade(sign * g) for g in grades]
    if stop is None:
        assert trial.decide() == {"action": "SWITCH", "extra_scores": 6}
    else:
        deferred(trial.decide(), stop + (3 if role == "left" else 0))
        assert trial.calls[-1][:2] == (role, IDS[stop - 1])


def test_all_advisory_still_requires_each_crossed_score():
    trial = Trial(
        2, advisory=ALL, left=[grade(2, 14, 5)] * 2, right=[grade(-2, 10, 1)] * 2,
    )
    deferred(trial.decide(max_scores=3))
    assert trial.decide(advisory_dimensions=ALL[::-1]) == {"action": "SWITCH", "extra_scores": 4}
    assert [call[0] for call in trial.calls] == ["right", "right", "left", "left"]


@pytest.mark.parametrize("index", [0, 1])
def test_failed_stored_gate_on_changed_or_unchanged_item(index):
    trial = Trial(2, same=(1,), failed=("left", index), advisory=ALL)
    assert paired.compare_saved(**trial.pair)["action"] == "KEEP"
    deferred(trial.decide())
    trial = Trial(
        2, same=(1,), failed=("left", index), advisory=ALL,
        left=[grade(-2)] * 2, right=[grade(2)] * 2,
    )
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide())
    trial = Trial(2, same=(1,), failed=("right", index), advisory=ALL)
    assert trial.decide(objective_pin=None, verdicts=None, max_scores=False) == {
        "action": "BLOCK", "extra_scores": 0,
    }


class Text(str):
    pass


class Number(int):
    pass


class Names(list):
    pass


class Mapping(dict):
    pass


def policy(**changes):
    return spec() | dict(
        rule_pin=RULE, max_bad_rows=0, min_gain_bp=1, advisory_dimensions=["verbosity"],
    ) | changes


def invalid(**inputs):
    with pytest.raises((ValueError, JudgeError)) as error:
        bind_objective(**inputs)
    assert str(error.value) and "private" not in str(error.value)


def test_commitment_is_canonical_and_covers_policy_dataset_and_full_rubric():
    base = policy()
    pin = bind_objective(**base)
    assert type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin)
    other = policy(context=dict(reversed(base["context"].items())))
    item = other["dataset"].items[1]
    item.metadata["levels"][2] = {"y": 0.5, "x": True}
    item.source = dict(reversed(item.source.items()))
    assert bind_objective(**other) == pin

    def modified(edit):
        inputs = policy()
        edit(inputs["dataset"], inputs["rubric"])
        return bind_objective(**inputs)

    huge = 1 << 16_000
    pins = [
        pin, bind_objective(**policy(min_gain_bp=2)), bind_objective(**policy(rule_pin="b" * 64)),
        bind_objective(**policy(max_bad_rows=huge)), bind_objective(**policy(max_bad_rows=huge + 1)),
        bind_objective(**policy(advisory_dimensions=ALL)),
        bind_objective(**policy(advisory_dimensions=["coverage"])),
        modified(lambda d, r: d.items.reverse()),
        modified(lambda d, r: setattr(d.items[1], "id", "private-Z")),
        modified(lambda d, r: setattr(d.items[1], "input", "private input")),
        modified(lambda d, r: setattr(d.items[1], "reference", None)),
        modified(lambda d, r: d.items[1].source.update(revision=1.0)),
        modified(lambda d, r: d.items[1].metadata.update(levels=[True, None, {"x": True, "y": 0.5}])),
        modified(lambda d, r: r.dimensions.reverse()),
        modified(lambda d, r: r.hard_gates.reverse()),
        modified(lambda d, r: setattr(r.dimensions[2], "description", "new detail")),
        modified(lambda d, r: setattr(r.dimensions[1], "weight", 0.1)),
        modified(lambda d, r: setattr(r.dimensions[0], "scale", (-1, 1))),
        modified(lambda d, r: setattr(r.hard_gates[1], "evaluator", "post")),
        modified(lambda d, r: setattr(r.hard_gates[0], "description", "required")),
    ]
    for key in ("protocol", "target", "judge", "variants"):
        pins.append(bind_objective(**policy(context=base["context"] | {key: "another"})))
    assert len(set(pins)) == len(pins)


@pytest.mark.parametrize("advisory", [
    [], None, "verbosity", ("verbosity",), Names(["verbosity"]), ["*"], [" "],
    ["verbosity", "verbosity"], ["verbosity", "missing"], ["Verbosity"], ["verbosity "],
    [Text("verbosity")], [None], ["safe"], [1],
])
def test_only_a_nonempty_plain_list_of_unique_exact_dimension_names(advisory):
    invalid(**policy(advisory_dimensions=advisory))
    deferred(Trial().decide(advisory_dimensions=advisory))


@pytest.mark.parametrize("field,values", [
    ("rule_pin", [None, "A" * 64, "g" * 64, "a" * 63, RULE + "\n", Text(RULE), RULE.encode()]),
    ("min_gain_bp", [0, -1, 10_001, True, 1.0, Number(1), "1", None]),
    ("max_bad_rows", [-1, False, 0.0, Number(0), "0", None]),
])
def test_invalid_policy_scalars(field, values):
    trial = Trial()
    for value in values:
        invalid(**policy(**{field: value}))
        deferred(trial.decide(**{field: value}))


def test_full_test_context_and_standard_models_required():
    inputs = policy()
    ctx = inputs["context"]
    for context in (
        None, {}, ctx | {"split": "train"}, ctx | {"target": " \n"}, ctx | {"extra": "private"},
        ctx | {"protocol": Text("offline")}, {k: v for k, v in ctx.items() if k != "judge"},
    ):
        invalid(**policy(context=context))
    for field in ("dataset", "rubric"):
        invalid(**policy(**{field: inputs[field].model_dump()}))
    item = inputs["dataset"].items[0]
    for dataset in (
        Dataset(items=[]), Dataset(items=[item, item]),
        Dataset.model_construct(items=(item,)), Dataset.model_construct(items=[item.model_dump()]),
    ):
        invalid(**policy(dataset=dataset))


@pytest.mark.parametrize("field,value", [
    ("id", "\t "), ("id", Text(IDS[0])), ("id", IDS[1]), ("input", ""),
    ("reference", 2), ("metadata", []),
])
def test_mutated_dataset_fields_cannot_bind(field, value):
    inputs = policy()
    setattr(inputs["dataset"].items[0], field, value)
    invalid(**inputs)


@pytest.mark.parametrize("field", ["source", "metadata"])
@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), {1: "private"}, {"x"}, ("private",), b"bytes",
    Number(1), Text("private"), Names(), Mapping(), "\ud800",
])
def test_metadata_and_extras_must_be_lossless_finite_json(field, value):
    inputs = policy()
    getattr(inputs["dataset"].items[1], field)["nested"] = [{"value": value}]
    invalid(**inputs)


def test_shadowed_dataset_field_is_not_a_valid_commitment():
    inputs = policy()
    item = inputs["dataset"].items[0]
    item.model_extra["input"] = item.input
    invalid(**inputs)


@pytest.mark.parametrize("field,value", [
    ("name", " "), ("name", Text("clarity")), ("name", "coverage"), ("description", ""),
    ("weight", 0.0), ("weight", -1), ("weight", float("nan")), ("weight", float("inf")),
    ("weight", True), ("weight", "1"), ("scale", (-2, False)), ("scale", (0.0, 2)),
    ("scale", (1, 1)), ("scale", (2, 1)), ("scale", (1,)), ("scale", [1, 3]),
])
def test_revalidate_every_dimension_before_binding(field, value):
    inputs = policy()
    setattr(inputs["rubric"].dimensions[0], field, value)
    invalid(**inputs)


@pytest.mark.parametrize("field,value", [
    ("name", "\n"), ("name", Text("safe")), ("name", "valid"),
    ("description", ""), ("evaluator", "private"),
])
def test_invalid_gate_cannot_bind(field, value):
    inputs = policy()
    setattr(inputs["rubric"].hard_gates[1], field, value)
    invalid(**inputs)


@pytest.mark.parametrize("field", ["dimensions", "hard_gates"])
def test_rubric_requires_nonempty_lists_of_project_models(field):
    inputs = policy()
    rubric = inputs["rubric"]
    entries = getattr(rubric, field)
    for invalid_entries in ([], tuple(entries), [v.model_dump() for v in entries]):
        setattr(rubric, field, invalid_entries)
        invalid(**inputs)


def test_each_pin_is_required_in_its_original_role_and_exact_type():
    trial = Trial()
    for key in ("left_pin", "right_pin", "rule_pin", "objective_pin", "verdict_pin"):
        pin = trial.options()[key]
        for bad in (None, Text(pin), pin.upper(), pin + "\n", "a" * 64):
            deferred(trial.decide(**{key: bad}))
    deferred(trial.decide(left_pin=trial.pair["right_pin"], right_pin=trial.pair["left_pin"]))
    deferred(trial.decide(left=trial.pair["left"] + " "))


def test_fresh_evidence_does_not_authorize_a_post_evaluation_policy_change():
    trial = Trial(3)
    for changes in (dict(max_bad_rows=1), dict(rule_pin="a" * 64)):
        deferred(trial.decide(**changes, verdict_pin=trial.bind_evidence(**changes)))
    deferred(trial.decide(min_gain_bp=2))
    deferred(trial.decide(advisory_dimensions=ALL))


@pytest.mark.parametrize("change", ["dataset", "rubric", "context"])
def test_rebinding_both_runs_and_verdicts_does_not_refresh_the_policy_pin(change):
    trial = Trial()
    if change == "dataset":
        trial.spec["dataset"].items[0].source["revision"] += 1
    elif change == "rubric":
        trial.spec["rubric"].hard_gates[0].description += "!"
    else:
        trial.spec["context"]["protocol"] += "!"
    for role in ROLES:
        trial.pair[role + "_pin"] = paired.bind_evaluation(
            trial.pair[role], role=role, **trial.spec,
        )
    assert paired.compare_saved(**trial.pair)["action"] == "KEEP"
    deferred(trial.decide(verdict_pin=trial.bind_evidence()))


def test_verdict_pin_cannot_follow_reordered_rows_or_a_rebound_run():
    trial = Trial(2)
    deferred(trial.decide(verdicts=trial.rows[::-1]))
    deferred(trial.decide(verdicts=[label(0), label(1, None, True)]))
    trial.pair["left"] += "\n"
    trial.pair["left_pin"] = paired.bind_evaluation(
        trial.pair["left"], role="left", **trial.spec,
    )
    assert paired.compare_saved(**trial.pair)["action"] == "KEEP"
    deferred(trial.decide())


@pytest.mark.parametrize("rows", [
    None, (label(0),), Names([label(0)]), [Mapping(label(0))], [label(0), label(0)],
    [label(0), {}], [dict(label(0), extra=None)], [dict(id=IDS[0], left_ok=False)],
    [dict(label(0), id=Text(IDS[0]))], [label(0, 0, True)], [label(0, False, 1)],
])
def test_malformed_verdicts_are_never_treated_as_omissions(rows):
    trial = Trial(3)
    deferred(trial.decide(verdicts=rows))


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("fault", ["protocol", "degraded", "guard", "output", "id", "gate", "grade"])
def test_saved_veto_survives_matching_record_and_verdict_hashes(role, fault):
    trial = Trial(2, advisory=ALL)
    data = json.loads(trial.pair[role])
    row = data["item_results"][1]
    if fault == "protocol":
        data["metadata"]["target_model"] = "another"
    elif fault == "degraded":
        data["metadata"]["degraded_capabilities"] = ["private"]
    elif fault == "guard":
        data["within_guarded_boundaries"] = False
    elif fault == "output":
        row["raw_output"] = None
    elif fault == "id":
        row["item_id"] = IDS[0]
    elif fault == "gate":
        del row["judge"]["gate_results"]["safe"]
    elif fault == "grade":
        row["judge"]["scores"]["verbosity"] = True
    payload = json.dumps(data)
    trial.pair[role] = payload
    trial.pair[role + "_pin"] = paired._pin(payload, role, paired._material(**trial.spec))
    original = paired.compare_saved(**trial.pair)
    assert original["action"] == "DEFER"
    deferred(trial.decide(verdict_pin=trial.bind_evidence()), reason=original["reason"])
    deferred(trial.decide(objective_pin=None, max_scores=False), reason=original["reason"])


@pytest.mark.parametrize("budget", [3, -1, False, True, 4.0, Number(4), None])
def test_full_exact_score_budget_is_required_up_front(budget):
    trial = Trial(3, same=(1,), advisory=ALL)
    deferred(trial.decide(max_scores=budget))


@pytest.mark.parametrize("role", ROLES)
def test_both_distinct_callable_judges_are_checked_before_scoring(role):
    trial = Trial(advisory=ALL)
    other = "right" if role == "left" else "left"
    for invalid_judge in (None, object(), trial.judges[other]):
        deferred(trial.decide(**{role + "_judge": invalid_judge}))
    trial.judges[role].score = False
    deferred(trial.decide())


@pytest.mark.parametrize("role,attempts", [("right", 2), ("left", 5)])
@pytest.mark.parametrize("field,value", [
    ("outcome", None), ("outcome", (JudgeResult(scores=grade()), {})),
    ("result", {"scores": grade(), "gate_results": {"valid": True, "safe": True}}),
    ("degraded_capabilities", ()), ("degraded_capabilities", ["private fallback"]),
    ("scores", None), ("scores", Mapping(grade())),
    ("scores", {"clarity": 0, "coverage": 12}),
    ("scores", {Text("clarity"): 0, "coverage": 12, "verbosity": 2}),
    ("scores", grade() | {"other": 1}), ("scores", grade(verbosity=True)),
    ("scores", grade(verbosity=2.0)), ("scores", grade(coverage=Number(12))),
    ("scores", grade(verbosity=0)), ("scores", grade(clarity=3)),
    ("gate_results", None), ("gate_results", {"valid": True}),
    ("gate_results", {"safe": False, "valid": True}),
    ("gate_results", {"safe": True, "valid": 1}),
    ("gate_results", {Text("safe"): True, "valid": True}),
    ("gate_results", {"safe": True, "valid": True, "extra": True}),
    ("gate_results", Mapping(safe=True, valid=True)),
    ("raise", None),
])
def test_all_advisory_still_fails_immediately_on_invalid_callback(role, attempts, field, value):
    def alter(outcome, item, rubric):
        if item.id != IDS[1]:
            return outcome
        if field == "raise":
            raise RuntimeError("private exception " + item.id)
        if field == "outcome":
            return value
        target = outcome.result if field in ("scores", "gate_results") else outcome
        setattr(target, field, value)
        return outcome

    trial = Trial(3, advisory=ALL)
    trial.judges[role].alter = alter
    deferred(trial.decide(max_scores=100), attempts)
    assert trial.calls[-1][:2] == (role, IDS[1])


@pytest.mark.parametrize("role,attempts", [("right", 1), ("left", 3)])
@pytest.mark.parametrize("fault", ["input", "metadata", "extra", "weight", "gate"])
def test_mutation_is_rejected_without_touching_the_pinned_inputs(role, attempts, fault):
    def alter(outcome, item, rubric):
        if fault == "input":
            item.input = "private replacement"
        elif fault == "metadata":
            item.metadata["levels"][0] = True
        elif fault == "extra":
            item.source["revision"] = 1.0
        elif fault == "weight":
            rubric.dimensions[0].weight = 2.0
        elif fault == "gate":
            rubric.hard_gates[0].description = "private replacement"
        return outcome

    trial = Trial(2, advisory=ALL)
    trial.judges[role].alter = alter
    deferred(trial.decide(), attempts)
    assert bind_objective(**trial.spec, **trial.policy) == trial.objective_pin
    assert paired.compare_saved(**trial.pair)["action"] == "KEEP"


def test_fresh_inputs_and_late_gate_veto_after_protected_gains_are_secure():
    seen = []

    def observe(outcome, item, rubric):
        seen.append((item, rubric))
        if len(seen) == 6:
            outcome.result.gate_results["valid"] = False
        return outcome

    trial = Trial(3, left=[grade(-2, 10)] * 3, right=[grade(2, 14)] * 3)
    for judge in trial.judges.values():
        judge.alter = observe
    deferred(trial.decide(), 6)
    assert len({id(item.source) for item, _ in seen}) == 6
    assert len({id(rubric.dimensions[0]) for _, rubric in seen}) == 6
