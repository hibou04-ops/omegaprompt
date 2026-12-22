"""Offline checks with independently pinned labels and real PromptTarget runs."""

import hashlib
import json
import re

import pytest

from omegaprompt.core import paired
from omegaprompt.core.judge_anchor import bind_anchors, compare_anchored
from omegaprompt.core.judge_margin import compare_margin
from omegaprompt.domain.dataset import Dataset, DatasetItem
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeError, JudgeOutcome
from omegaprompt.providers.base import ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


IDS = ("private-z", "private-b", "private-a", "private-m")
OLD, NEW = "private-old", "private-Café"
CHANGE = (OLD, NEW)


def label(index, *accepted):
    return dict(id=IDS[index], accepted=list(accepted), exhaustive=True)


def examples(n=1):
    return Dataset.from_items(
        dict(
            id=key, input=f"private-question-{i}", reference=NEW,
            metadata={"tags": [1, None, {"x": True, "y": 0.5}]},
            source={"name": "private-source", "revision": 1},
        )
        for i, key in enumerate(IDS[:n])
    )


class LocalProvider:
    name = "local"
    model = "table"

    def __init__(self, answers):
        self.answers = answers

    def call(self, request):
        answers = self.answers[request.user_message]
        return ProviderResponse(text=answers[request.system_prompt])


class LocalJudge:
    name = "local-preference"

    def __init__(self, role, own_answers, grades, calls, failed):
        self.role = role
        self.own_answers = own_answers
        self.own_grade, self.other_grade = grades if role == "left" else grades[::-1]
        self.calls = calls
        self.failed = failed
        self.alter = None

    def score(self, *, rubric, item, target_response):
        self.calls.append((self.role, item.id, target_response))
        own = target_response == self.own_answers[item.id]
        result = JudgeResult(
            scores={"quality": self.own_grade if own else self.other_grade},
            gate_results={"valid": self.failed != (self.role, item.id)},
            notes="private notes",
        )
        outcome = JudgeOutcome(result=result, usage={})
        if self.alter is not None:
            return self.alter(outcome, item)
        return outcome


class Trial:
    """Each judge has fixed (old, new) grades. Identical answers get its own grade."""

    def __init__(
        self, anchors, *, pairs=(CHANGE,), left=(1, 5), right=(1, 5), failed=None
    ):
        dataset = examples(len(pairs))
        self.anchors = anchors
        self.pin = bind_anchors(dataset=dataset, anchors=anchors)
        roles = ("left", "right")
        provider = LocalProvider({
            item.input: dict(zip(roles, answers, strict=True))
            for item, answers in zip(dataset, pairs, strict=True)
        })
        rubric = JudgeRubric(
            dimensions=[dict(name="quality", weight=1, description="quality")],
            hard_gates=[dict(name="valid", description="required")],
        )
        variants = PromptVariants(system_prompts=list(roles))
        context = dict(
            split="test", protocol="offline", target=provider.model, judge=LocalJudge.name,
            variants=hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
        )
        self.spec = dict(dataset=dataset, rubric=rubric, context=context)
        self.pair = self.spec.copy()
        self.calls = []
        self.options = dict(min_gain_bp=1, max_scores=2 * len(dataset))
        for i, role in enumerate(roles):
            own = {item.id: provider.answers[item.input][role] for item in dataset}
            judge = LocalJudge(role, own, (left, right)[i], self.calls, failed)
            self.options[role + "_judge"] = judge
            target = PromptTarget(
                target_provider=provider, judge=judge, dataset=dataset,
                rubric=rubric, variants=variants,
            )
            params = dict(target.neutral_params(), system_prompt_variant=i)
            payload = target.evaluate(params, use_cache=False).model_dump_json()
            self.pair[role] = payload
            self.pair[role + "_pin"] = paired.bind_evaluation(payload, role=role, **self.spec)
        self.calls.clear()

    def decide(self, **changes):
        labels = dict(anchors=self.anchors, anchor_pin=self.pin)
        return compare_anchored(**(self.pair | self.options | labels | changes))


def deferred(trial, result, attempts=0, reason=None):
    assert result.keys() == {"action", "extra_scores", "reason"}
    assert result["action"] == "DEFER"
    assert type(result["extra_scores"]) is int
    assert result["extra_scores"] == len(trial.calls) == attempts
    assert type(result["reason"]) is str and 0 < len(result["reason"]) < 100
    assert "private" not in str(result) and "RuntimeError" not in str(result)
    if reason is not None:
        assert result["reason"] == reason


def test_shared_bias_can_pass_both_judges_while_losing_the_only_correct_answer():
    trial = Trial([label(0, OLD)])
    assert compare_margin(**trial.pair, **trial.options, early_stop=True)["action"] == "SWITCH"
    assert len(trial.calls) == 2
    trial.calls.clear()
    deferred(trial, trial.decide(), reason="truth_insufficient")


@pytest.mark.parametrize("bp", [1, 10_000])
def test_exact_win_including_significant_whitespace_and_alternatives(bp):
    answer = " " + NEW + "\n"
    trial = Trial([label(0, "another", answer)], pairs=((NEW, answer),))
    assert trial.decide(min_gain_bp=bp) == {"action": "SWITCH", "extra_scores": 2}
    assert trial.calls == [("right", IDS[0], NEW), ("left", IDS[0], answer)]


@pytest.mark.parametrize(
    "accepted", [(OLD, NEW), ("neither",), (NEW.lower(),), ("private-Cafe\u0301",), (NEW + " ",)]
)
def test_ties_and_inexact_matches_do_not_improve_correctness(accepted):
    trial = Trial([label(0, *accepted)])
    deferred(trial, trial.decide(), reason="truth_insufficient")


@pytest.mark.parametrize("anchors", [[], [label(0, NEW)]])
def test_identical_answers_have_zero_delta_even_when_stored_grades_drift(anchors):
    trial = Trial(anchors, pairs=((NEW, NEW),))
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial, trial.decide(), reason="truth_insufficient")


def test_empty_labels_never_assume_the_reference_is_exhaustive():
    trial = Trial([])
    deferred(trial, trial.decide(min_gain_bp=10_000), reason="truth_unknown")


@pytest.mark.parametrize(
    "bp,reason", [(2500, None), (2501, "truth_unknown"), (7500, "truth_unknown"),
                  (7501, "truth_insufficient")]
)
def test_sharp_partial_bounds_and_full_denominator(bp, reason):
    # Two known wins, one unverified identical pair, one unverified change.
    # The gain can be as low as 1/4 or as high as 3/4.
    pairs = ((OLD, "A"), (OLD, "B"), (OLD, OLD), CHANGE)
    trial = Trial([label(1, "B"), label(0, "A")], pairs=pairs)
    result = trial.decide(min_gain_bp=bp, max_scores=6)
    if reason:
        deferred(trial, result, reason=reason)
    else:
        assert result == {"action": "SWITCH", "extra_scores": 6}
        assert trial.calls == [
            (role, IDS[i], pairs[i][side])
            for role, side in (("right", 0), ("left", 1))
            for i in (0, 1, 3)
        ]


def test_losses_subtract_and_fractional_mean_is_not_rounded_up():
    trial = Trial([label(0, NEW), label(1, OLD), label(2, NEW)], pairs=(CHANGE,) * 3)
    deferred(trial, trial.decide(min_gain_bp=3334), reason="truth_insufficient")
    assert trial.decide(min_gain_bp=3333) == {"action": "SWITCH", "extra_scores": 6}
    assert len(trial.calls) == 6


@pytest.mark.parametrize("action", ["KEEP", "BLOCK", "DEFER"])
def test_saved_non_switch_precedes_invalid_anchors_and_options(action):
    trial = Trial(
        [label(0, NEW)], right=(1, 1) if action == "KEEP" else (1, 5),
        failed=("right", IDS[0]) if action == "BLOCK" else None,
    )
    if action == "DEFER":
        trial.pair["left_pin"] = "private-invalid"
    assert paired.compare_saved(**trial.pair)["action"] == action
    result = trial.decide(anchors=None, anchor_pin=None, min_gain_bp=False, max_scores=0)
    if action == "DEFER":
        deferred(trial, result)
    else:
        assert result == {"action": action, "extra_scores": 0}
        assert not trial.calls


class Text(str):
    pass


class Number(int):
    pass


class MappingSubclass(dict):
    pass


class ListSubclass(list):
    pass


def test_binding_is_canonical_for_objects_and_sensitive_to_list_order():
    dataset = examples(2)
    anchors = [label(0, NEW, NEW + " "), label(1, OLD)]
    pin = bind_anchors(dataset=dataset, anchors=anchors)
    assert re.fullmatch("[0-9a-f]{64}", pin)
    canonical = json.dumps(
        ["omegaprompt.anchors.v1", dataset.model_dump(), anchors],
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    assert pin == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    other = examples(2)
    other.items[0].metadata["tags"][2] = {"y": 0.5, "x": True}
    other.items[0].source = {"revision": 1, "name": "private-source"}
    reordered = [dict(reversed(row.items())) for row in anchors]
    assert bind_anchors(dataset=other, anchors=reordered) == pin
    assert bind_anchors(dataset=dataset, anchors=anchors[::-1]) != pin
    assert bind_anchors(dataset=dataset, anchors=[label(0, NEW + " ", NEW), anchors[1]]) != pin
    assert bind_anchors(dataset=dataset, anchors=anchors[:1]) != pin
    other.items.reverse()
    assert bind_anchors(dataset=other, anchors=anchors) != pin


def test_binding_covers_every_field_even_on_unverified_rows_without_coercion():
    def pin(**changes):
        dataset = examples(2)
        for name, value in changes.items():
            setattr(dataset.items[1], name, value)
        return bind_anchors(dataset=dataset, anchors=[label(0, NEW)])

    assert len({
        pin(), pin(id=IDS[2]), pin(input="different"), pin(reference=None),
        pin(metadata={"tags": [True, None, {"x": True, "y": 0.5}]}),
        pin(source={"name": "private-source", "revision": 1.0}),
        pin(added=None),
    }) == 7


def invalid_binding(dataset, anchors):
    with pytest.raises((ValueError, JudgeError)) as error:
        bind_anchors(dataset=dataset, anchors=anchors)
    assert str(error.value) and "private" not in str(error.value)


@pytest.mark.parametrize("anchors", [
    None, (), ListSubclass([label(0, NEW)]), [MappingSubclass(label(0, NEW))],
    [{}], [dict(id=IDS[0], accepted=[NEW])], [label(0, NEW) | {"extra": False}],
    [{Text("id"): IDS[0], "accepted": [NEW], "exhaustive": True}],
    [label(0, NEW) | {1: "private"}], [label(0, NEW), label(0, OLD)],
    [label(1, NEW)], [label(0, NEW) | {"id": Text(IDS[0])}],
    [label(0, NEW) | {"id": " "}], [label(0, NEW) | {"id": 1}],
    [label(0, NEW) | {"exhaustive": 1}], [label(0, NEW) | {"exhaustive": False}],
    [label(0, NEW) | {"exhaustive": "true"}], [label(0)], [label(0, NEW, NEW)],
    [label(0, NEW, " \t")], [label(0, NEW, 4)], [label(0, Text(NEW))],
    [label(0, "\ud800")], [label(0) | {"accepted": NEW}],
    [label(0) | {"accepted": ListSubclass([NEW])}], [label(0) | {"accepted": (NEW,)}],
])
def test_invalid_labels_cannot_bind_or_reuse_a_valid_pin(anchors):
    trial = Trial([label(0, NEW)])
    invalid_binding(trial.spec["dataset"], anchors)
    deferred(trial, trial.decide(anchors=anchors))


@pytest.mark.parametrize("field,value", [
    ("id", " \n"), ("id", Text(IDS[0])), ("id", 1), ("input", ""),
    ("input", Text("private")), ("input", 3), ("reference", False),
    ("reference", Text(NEW)), ("metadata", []), ("metadata", MappingSubclass()),
])
def test_binding_revalidates_mutated_items(field, value):
    dataset = examples()
    setattr(dataset.items[0], field, value)
    invalid_binding(dataset, [])


def test_binding_requires_a_standard_nonempty_dataset_of_unique_items():
    item = examples().items[0]
    for dataset in (
        None, {"items": [item]}, Dataset(items=[]), Dataset(items=[item, item]),
        Dataset.model_construct(items=(item,)), Dataset.model_construct(items=[vars(item)]),
        Dataset(items=[DatasetItem.model_construct(id=IDS[0])]),
    ):
        invalid_binding(dataset, [])


@pytest.mark.parametrize("field", ["metadata", "source"])
@pytest.mark.parametrize("bad", [
    float("nan"), float("inf"), -float("inf"), b"bytes", ("value",), {"value"},
    {1: "private"}, {Text("key"): "private"}, MappingSubclass(), ListSubclass(),
    Text("private"), Number(2), "\ud800",
])
def test_nested_metadata_and_extras_require_plain_finite_json(field, bad):
    dataset = examples()
    getattr(dataset.items[0], field)["nested"] = [None, {"child": bad}]
    invalid_binding(dataset, [])


@pytest.mark.parametrize("key", ["id", "input", "reference", "metadata", 1])
def test_extra_keys_cannot_shadow_fields_or_be_coerced(key):
    dataset = examples()
    item = dataset.items[0]
    item.model_extra[key] = getattr(item, key) if type(key) is str else "private"
    invalid_binding(dataset, [])


def test_all_pins_are_independently_required_even_for_a_guaranteed_win():
    trial = Trial([label(0, NEW)])
    for change in (
        dict(anchor_pin=None), dict(anchor_pin=Text(trial.pin)), dict(anchor_pin=trial.pin + " "),
        dict(anchors=[label(0, NEW, "unused")]),
        dict(left_pin=trial.pair["right_pin"]), dict(right_pin="private"),
        dict(left=trial.pair["left"] + " "), dict(context=trial.spec["context"] | {"target": "x"}),
    ):
        deferred(trial, trial.decide(**change))


def test_new_evaluation_pins_cannot_authorize_a_stale_dataset_binding():
    trial = Trial([label(0, NEW)])
    trial.spec["dataset"].items[0].source["revision"] += 1
    for role in ("left", "right"):
        trial.pair[role + "_pin"] = paired.bind_evaluation(
            trial.pair[role], role=role, **trial.spec
        )
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial, trial.decide())


@pytest.mark.parametrize("bp", [True, 0, -1, 10_001, 1.0, "1", Number(1), None])
def test_invalid_threshold_never_scores(bp):
    trial = Trial([label(0, NEW)])
    deferred(trial, trial.decide(min_gain_bp=bp))


@pytest.mark.parametrize("role", ["left", "right"])
@pytest.mark.parametrize("fault", ["number", "null", "list", "missing", "order", "duplicate", "score"])
def test_matching_hash_cannot_replace_replay_of_complete_saved_records(role, fault):
    trial = Trial([label(0, NEW), label(1, NEW)], pairs=(CHANGE, CHANGE))
    record = json.loads(trial.pair[role])
    rows = record["item_results"]
    if fault == "missing":
        del rows[1]["raw_output"]
    elif fault == "order":
        rows.reverse()
    elif fault == "duplicate":
        rows[1]["item_id"] = rows[0]["item_id"]
    elif fault == "score":
        record["metadata"]["per_item_scores"][0]["final_score"] = 0.5
    else:
        rows[1]["raw_output"] = {"number": 1, "null": None, "list": [NEW]}[fault]
    payload = json.dumps(record)
    # Deliberately hash invalid bytes to exercise validation beyond pin equality.
    trial.pair[role] = payload
    trial.pair[role + "_pin"] = paired._pin(payload, role, paired._material(**trial.spec))
    deferred(trial, trial.decide())


@pytest.mark.parametrize("budget", [3, True, 4.0, Number(4)])
def test_full_two_way_budget_is_required_even_for_verified_wins(budget):
    trial = Trial([label(0, NEW), label(1, NEW)], pairs=(CHANGE, CHANGE))
    deferred(trial, trial.decide(max_scores=budget))


def test_both_scorers_must_be_available_and_distinct():
    trial = Trial([label(0, NEW)])
    for judge in (None, object(), trial.options["right_judge"]):
        deferred(trial, trial.decide(left_judge=judge))


@pytest.mark.parametrize("options", [
    dict(failed=("left", IDS[0])), dict(right=(1, 2)),
])
def test_stored_gate_failure_or_small_rubric_gain_still_vetoes(options):
    trial = Trial([label(0, NEW)], **options)
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial, trial.decide(min_gain_bp=2501))


@pytest.mark.parametrize("side,attempts", [("right", 1), ("left", 4)])
def test_first_unattainable_margin_stops_either_pass(side, attempts):
    # After a tie on the first change at most 2/3 remains in this direction.
    trial = Trial(
        [label(i, NEW) for i in range(3)], pairs=(CHANGE,) * 3,
        left=(1, 1) if side == "left" else (1, 5),
        right=(5, 5) if side == "right" else (1, 5),
    )
    deferred(trial, trial.decide(min_gain_bp=7500), attempts)
    assert trial.calls[-1][:2] == (side, IDS[0])


@pytest.mark.parametrize("side,attempts", [("right", 2), ("left", 5)])
@pytest.mark.parametrize("fault", ["exception", "missing", "gate", "grade", "degraded", "mutation"])
def test_bad_callbacks_count_the_failed_attempt_without_retry_or_leakage(side, attempts, fault):
    def corrupt(outcome, item):
        if item.id != IDS[1]:
            return outcome
        if fault == "exception":
            raise RuntimeError("private scorer failure " + item.id)
        if fault == "missing":
            return None
        if fault == "gate":
            outcome.result.gate_results["valid"] = False
        elif fault == "grade":
            outcome.result.scores["quality"] = True
        elif fault == "degraded":
            outcome.degraded_capabilities.append("private fallback")
        elif fault == "mutation":
            item.metadata["tags"][0] = True
        return outcome

    trial = Trial([label(i, NEW) for i in range(3)], pairs=(CHANGE,) * 3)
    trial.options[side + "_judge"].alter = corrupt
    deferred(trial, trial.decide(max_scores=50), attempts)
    assert trial.calls[-1][:2] == (side, IDS[1])
    assert type(trial.spec["dataset"].items[1].metadata["tags"][0]) is int
