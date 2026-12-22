"""Independent finite oracles and offline comparisons of saved PromptTarget runs."""

import hashlib
import json
import re
from itertools import product
from types import MappingProxyType

import pytest

from omegaprompt.core import paired
from omegaprompt.core.judge_margin import compare_margin
from omegaprompt.core.judge_verdicts import bind_verdicts, compare_verified, verdict_bounds
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeError, JudgeOutcome
from omegaprompt.providers.base import ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


WIN = (False, True)
LOSS = (True, False)
UNKNOWN = (None, None)
IDS = ("private-z", " private-z ", "private-a", "private-β")
RULE = hashlib.sha256(b"offline criterion v1").hexdigest()
CHANGE = ("private-old", "private-new")
SAME = (CHANGE[0], CHANGE[0])


def label(i, bits=WIN):
    return {"id": IDS[i], "left_ok": bits[0], "right_ok": bits[1]}


def pin(**changes):
    inputs = dict(
        left_pin="a" * 64, right_pin="b" * 64, rule_pin=RULE,
        verdicts=[label(0)], max_bad_rows=0,
    )
    return bind_verdicts(**(inputs | changes))


def test_v1_integrity_record_for_separately_retained_pins():
    record = {
        "left_pin": "a" * 64, "max_bad_rows": "0x2", "right_pin": "b" * 64,
        "rule_pin": RULE, "schema": "omegaprompt.verdicts.v1",
        "verdicts": [{"id": "β", "left_ok": None, "right_ok": True}],
    }
    expected = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
    assert pin(verdicts=record["verdicts"], max_bad_rows=2) == hashlib.sha256(expected).hexdigest()


def test_pin_binds_roles_rule_exact_budget_and_ordered_contents():
    rows = [label(0), label(1, (None, False))]
    digest = pin(verdicts=rows)
    assert re.fullmatch("[a-f0-9]{64}", digest)
    assert pin(verdicts=[dict(reversed(r.items())) for r in rows]) == digest
    assert len({
        digest, pin(), pin(verdicts=[]), pin(verdicts=rows[::-1]),
        pin(verdicts=rows, left_pin="b" * 64, right_pin="a" * 64),
        pin(verdicts=rows, left_pin="c" * 64),
        pin(verdicts=rows, right_pin="c" * 64),
        pin(verdicts=rows, rule_pin="c" * 64),
        pin(verdicts=rows, max_bad_rows=3),
        pin(verdicts=rows, max_bad_rows=4),
        pin(verdicts=[label(0, (None, True)), rows[1]]),
        pin(verdicts=[label(0, (False, False)), rows[1]]),
        pin(verdicts=[label(0), label(1, UNKNOWN)]),
    }) == 13


def test_id_spelling_is_lossless_and_untrusted_budgets_are_not_clamped_in_pins():
    ids = ["q", " q", "q ", "Q", "q\n", "q\u0000", "é", "e\u0301", 'q","id":"x']
    assert len({pin(verdicts=[dict(label(0), id=k)]) for k in ids}) == len(ids)
    huge = 1 << 16_000
    assert pin(max_bad_rows=huge) != pin(max_bad_rows=huge + 1)
    assert verdict_bounds([WIN], max_bad_rows=huge) == (-1, 1)


class Text(str):
    pass


class Number(int):
    pass


class Rows(list):
    pass


class Row(dict):
    pass


class Pair(tuple):
    pass


def invalid_pin(**changes):
    with pytest.raises((ValueError, JudgeError)) as error:
        pin(**changes)
    assert str(error.value) and "private" not in str(error.value)


@pytest.mark.parametrize("field", ["left_pin", "right_pin", "rule_pin"])
@pytest.mark.parametrize("value", [
    None, False, b"a" * 64, "d" * 63, "d" * 65, "C" * 64, "g" * 64,
    "d" * 63 + "\n", "d" * 64 + "\n", Text("d" * 64), "１" * 64,
])
def test_malformed_hashes(field, value):
    invalid_pin(**{field: value})


def test_role_pins_must_differ():
    invalid_pin(right_pin="a" * 64)


@pytest.mark.parametrize("budget", [True, False, None, -1, 0.0, "0", Number(0), []])
def test_budget_validated_even_on_empty_lists(budget):
    invalid_pin(verdicts=[], max_bad_rows=budget)
    with pytest.raises((ValueError, JudgeError)):
        verdict_bounds([], max_bad_rows=budget)


@pytest.mark.parametrize("observations", [
    None, (), (WIN,), Rows([WIN]), [list(WIN)], [Pair(WIN)], [None], [{}],
    [(False,)], [(None, None, True)], [WIN, "01"], [WIN, {0: False, 1: True}],
])
def test_bounds_require_plain_list_of_plain_pairs(observations):
    with pytest.raises((ValueError, JudgeError)):
        verdict_bounds(observations, max_bad_rows=100)


@pytest.mark.parametrize("value", [0, 1, 0.0, "true", Number(1), [], {}, b""])
@pytest.mark.parametrize("side", [0, 1])
def test_only_bool_or_none_can_supply_evidence(value, side):
    bits = (value, True) if side == 0 else (False, value)
    invalid_pin(verdicts=[label(0, bits)])
    with pytest.raises((ValueError, JudgeError)):
        verdict_bounds([WIN, bits], max_bad_rows=2)


@pytest.mark.parametrize("rows,budget,expected", [
    ([], 0, (0, 0)),
    ([WIN, LOSS], 1, (-2, 2)),  # Different corrupt rows attain the two extremes.
    ([WIN, WIN], 1, (0, 2)),  # Both bits of one win can flip.
    ([(False, None), (None, True)], 1, (-1, 2)),  # One shared fault.
    ([(True, None), (None, False)], 1, (-2, 1)),
    ([(True, True), (False, False)], 1, (-1, 1)),
    ([UNKNOWN, (True, True), (None, True), WIN, LOSS], 2, (-4, 5)),
    ([UNKNOWN, (None, False), WIN], 0, (-1, 2)),
    ([WIN, LOSS, UNKNOWN], 10, (-3, 3)),
])
def test_sharp_endpoints(rows, budget, expected):
    result = verdict_bounds(rows, max_bad_rows=budget)
    assert type(result) is tuple and all(type(v) is int for v in result)
    assert result == expected


@pytest.mark.parametrize("n", range(4))
def test_every_small_observation_against_binary_completions(n):
    """Count rows with an actual mismatch, independently of the bound algorithm."""
    possible = list(product((False, True), repeat=2))
    for observed in product(product((False, True, None), repeat=2), repeat=n):
        outcomes = []
        for truth in product(possible, repeat=n):
            errors = sum(
                (a is not None and a != x) or (b is not None and b != y)
                for (a, b), (x, y) in zip(observed, truth, strict=True)
            )
            outcomes.append((errors, sum(y - x for x, y in truth)))
        for budget in range(n + 2):
            allowed = [net for errors, net in outcomes if errors <= budget]
            assert verdict_bounds(list(observed), max_bad_rows=budget) == (
                min(allowed), max(allowed)
            )


class LocalProvider:
    name = "local"
    model = "itinerary"

    def __init__(self, pairs):
        self.pairs = pairs
        self.calls = 0

    def call(self, request):
        self.calls += 1
        pair = self.pairs[int(request.user_message)]
        return ProviderResponse(text=pair[0 if request.system_prompt == "old" else 1])


class LocalJudge:
    name = "local-preference"

    def __init__(self, role, answers, grade, failed, calls):
        self.role = role
        self.answers = answers
        self.grade = grade
        self.cross_grade = 5 if role == "left" else 1
        self.passed = role != failed
        self.calls = calls
        self.alter = None

    def score(self, *, rubric, item, target_response):
        self.calls.append((self.role, item.id, target_response))
        own = target_response == self.answers[int(item.input)]
        result = JudgeResult(
            scores={"q": self.grade if own else self.cross_grade},
            gate_results={"valid": self.passed}, notes="private notes",
        )
        outcome = JudgeOutcome(result=result, usage={})
        if self.alter is not None:
            return self.alter(outcome, item, rubric)
        return outcome


class Trial:
    """Capture real evaluation JSON and pins, then bind external data once."""

    def __init__(
        self, rows, *, pairs=(CHANGE,), ids=IDS, bad=0, grades=(1, 5), failed=None
    ):
        dataset = Dataset.from_items(
            dict(id=ids[i], input=str(i), reference=CHANGE[1], metadata={"tag": [1]})
            for i in range(len(pairs))
        )
        rubric = JudgeRubric(
            dimensions=[dict(name="q", description="quality", weight=1)],
            hard_gates=[dict(name="valid", description="required")],
        )
        variants = PromptVariants(system_prompts=["old", "new"])
        self.provider = LocalProvider(pairs)
        context = dict(
            split="test", target=self.provider.model, judge=LocalJudge.name,
            protocol="offline",
            variants=hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
        )
        self.spec = dict(dataset=dataset, rubric=rubric, context=context)
        self.pair = self.spec.copy()
        self.calls = []
        self.options = dict(min_gain_bp=1, max_scores=2 * len(dataset))
        for i, role in enumerate(("left", "right")):
            judge = LocalJudge(role, [p[i] for p in pairs], grades[i], failed, self.calls)
            self.options[role + "_judge"] = judge
            target = PromptTarget(
                target_provider=self.provider, judge=judge, dataset=dataset,
                rubric=rubric, variants=variants,
            )
            params = dict(target.neutral_params(), system_prompt_variant=i)
            payload = target.evaluate(params, use_cache=False).model_dump_json()
            self.pair[role] = payload
            self.pair[role + "_pin"] = paired.bind_evaluation(payload, role=role, **self.spec)
        self.calls.clear()
        self.evidence = dict(verdicts=rows, rule_pin=RULE, max_bad_rows=bad)
        self.evidence["verdict_pin"] = self.bind()

    def bind(self):
        return bind_verdicts(
            left_pin=self.pair["left_pin"], right_pin=self.pair["right_pin"],
            verdicts=self.evidence["verdicts"], rule_pin=RULE,
            max_bad_rows=self.evidence["max_bad_rows"],
        )

    def decide(self, **changes):
        result = compare_verified(**(self.pair | self.options | self.evidence | changes))
        assert self.provider.calls == 2 * len(self.spec["dataset"])
        assert type(result["extra_scores"]) is int
        assert result["extra_scores"] == len(self.calls)
        return result


def deferred(result, attempts=0, reason=None):
    assert result.keys() == {"action", "extra_scores", "reason"}
    assert result["action"] == "DEFER" and result["extra_scores"] == attempts
    assert type(result["reason"]) is str and 0 < len(result["reason"]) < 100
    assert "private" not in str(result) and "RuntimeError" not in str(result)
    if reason is not None:
        assert result["reason"] == reason


@pytest.mark.parametrize("rows,reason", [
    ([], "truth_unknown"), ([label(0, UNKNOWN)], "truth_unknown"),
    ([label(0, (False, None))], "truth_unknown"),
    ([label(0, (None, True))], "truth_unknown"),
    ([label(0, (None, False))], "truth_insufficient"),
    ([label(0, (True, None))], "truth_insufficient"),
    ([label(0, (True, True))], "truth_insufficient"),
    ([label(0, (False, False))], "truth_insufficient"),
    ([label(0, LOSS)], "truth_insufficient"),
])
def test_unanimous_scorers_and_matching_reference_cannot_supply_evidence(rows, reason):
    trial = Trial(rows)
    assert compare_margin(**trial.pair, **trial.options, early_stop=True)["action"] == "SWITCH"
    assert len(trial.calls) == 2
    trial.calls.clear()
    deferred(trial.decide(), reason=reason)


@pytest.mark.parametrize("rows", [
    [label(3, (None, True)), label(2, (False, None)), label(0)],
    [label(2), label(0)],  # One omitted change.
    [label(3, UNKNOWN), label(0), label(2)],
])
@pytest.mark.parametrize("bp,reason", [
    (2500, None), (2501, "truth_unknown"), (7500, "truth_unknown"),
    (7501, "truth_insufficient"),
])
def test_full_denominator_partial_or_missing_evidence_and_raw_call_order(rows, bp, reason):
    # The bounds are [1, 3] over four items for all three evidence lists.
    pairs = (("café", "cafe\u0301"), SAME, ("X", "X "), CHANGE)
    trial = Trial(rows, pairs=pairs)
    result = trial.decide(min_gain_bp=bp, max_scores=6)
    if reason:
        deferred(result, reason=reason)
    else:
        assert result == {"action": "SWITCH", "extra_scores": 6}
        assert trial.calls == [
            (role, IDS[i], pairs[i][side])
            for role, side in (("right", 0), ("left", 1))
            for i in (0, 2, 3)
        ]


def test_equality_at_full_minimum_and_fractional_gain_without_rounding():
    trial = Trial([label(0)])
    assert trial.decide(min_gain_bp=10_000) == {"action": "SWITCH", "extra_scores": 2}
    trial = Trial([label(0), label(1, LOSS), label(2)], pairs=(CHANGE,) * 3)
    deferred(trial.decide(min_gain_bp=3334), reason="truth_insufficient")
    assert trial.decide(min_gain_bp=3333) == {"action": "SWITCH", "extra_scores": 6}


@pytest.mark.parametrize("bits", [UNKNOWN, (True, True), (False, None), (None, True)])
def test_identical_output_cannot_gain_even_when_saved_grades_drift(bits):
    trial = Trial([label(0, bits)], pairs=(SAME,), bad=100)
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide(), reason="truth_insufficient")


@pytest.mark.parametrize("bits", [WIN, LOSS])
def test_identical_output_contradiction_vetoes_even_with_spare_fault_capacity(bits):
    rows = [label(i) for i in range(3)] + [label(3, bits)]
    trial = Trial(rows, pairs=(CHANGE,) * 3 + (SAME,), bad=1)
    deferred(trial.decide())


@pytest.mark.parametrize("bits", [(True, True), (False, False), (None, False)])
def test_one_bad_row_can_reverse_a_win_and_unchanged_rows_use_no_budget(bits):
    trial = Trial(
        [label(3, bits), label(2), label(1), label(0)],
        pairs=(CHANGE,) * 3 + (SAME,), bad=1,
    )
    deferred(trial.decide(min_gain_bp=2501), reason="truth_unknown")
    assert trial.decide(min_gain_bp=2500) == {"action": "SWITCH", "extra_scores": 6}


def test_shared_budget_for_one_sided_losses_and_untrusted_rows():
    trial = Trial(
        [label(0, LOSS), label(1, LOSS), label(2, (None, False)), label(3, (True, None))],
        pairs=(CHANGE,) * 4, bad=1,
    )
    deferred(trial.decide(), reason="truth_insufficient")
    trial = Trial([label(0)], bad=10)
    deferred(trial.decide(min_gain_bp=10_000), reason="truth_unknown")


def test_shared_fault_cannot_remove_two_separate_one_sided_constraints():
    trial = Trial(
        [label(0, (True, None)), label(1, (None, False))], pairs=(CHANGE, CHANGE), bad=1,
    )
    deferred(trial.decide(min_gain_bp=5001), reason="truth_insufficient")
    deferred(trial.decide(min_gain_bp=5000), reason="truth_unknown")


@pytest.mark.parametrize("action", ["KEEP", "BLOCK", "DEFER"])
def test_original_decision_precedes_every_verification_option(action):
    trial = Trial(
        [label(0)], grades=(5, 1) if action == "KEEP" else (1, 5),
        failed="right" if action == "BLOCK" else None,
    )
    if action == "DEFER":
        trial.pair["left_pin"] = "private-invalid"
    original = paired.compare_saved(**trial.pair)
    assert original["action"] == action
    result = trial.decide(
        verdicts=None, verdict_pin=[], rule_pin=0, max_bad_rows=-1,
        left_judge=None, right_judge=None, min_gain_bp=True, max_scores=False,
    )
    if action == "DEFER":
        deferred(result, reason=original["reason"])
    else:
        assert result == {"action": action, "extra_scores": 0}


@pytest.mark.parametrize("rows", [
    None, (), (label(0),), Rows([label(0)]), [Row(label(0))],
    [MappingProxyType(label(0))], [None], [[]], [{}], [label(0), label(0, LOSS)],
    [label(0), label(0)], [dict(id=IDS[0], left_ok=False)],
    [dict(id=IDS[0], right_ok=True)], [dict(left_ok=False, right_ok=True)],
    [dict(label(0), extra=None)], [label(0) | {1: False}],
    [{Text("id"): IDS[0], "left_ok": False, "right_ok": True}],
    [{"id": IDS[0], "left_ok": False, Text("right_ok"): True}],
    [dict(label(0), id=Text(IDS[0]))], [dict(label(0), id=42)],
    [dict(label(0), id=[])], [dict(label(0), id="")], [dict(label(0), id=" \t\n")],
    [dict(label(0), left_ok=0)], [dict(label(0), right_ok=1)], [label(0), {}],
])
def test_malformed_evidence_cannot_bind_or_reuse_a_pin(rows):
    invalid_pin(verdicts=rows)
    trial = Trial([label(0)])
    deferred(trial.decide(verdicts=rows))


def test_out_of_dataset_id_is_invalid_even_with_unknown_bits_and_matching_pin():
    trial = Trial([label(0), label(1, UNKNOWN)])
    deferred(trial.decide())


@pytest.mark.parametrize("fault", ["blank", "subclass", "duplicate"])
def test_invalid_dataset_ids_even_for_omitted_rows(fault):
    ids = IDS[:2] + ((" \t" if fault == "blank" else IDS[2]),)
    trial = Trial([label(0), label(1)], ids=ids, pairs=(CHANGE,) * 3)
    item = trial.spec["dataset"].items[2]
    if fault == "subclass":
        item.id = Text(item.id)
    if fault == "duplicate":
        item.id = IDS[0]
    else:
        assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide())


def test_reject_changed_binding_and_non_plain_pins():
    trial = Trial([label(0), label(1)], pairs=(CHANGE, CHANGE))
    for key in ("left_pin", "right_pin", "rule_pin", "verdict_pin"):
        good = (trial.pair | trial.evidence)[key]
        for bad in (Text(good), None, "0" * 64, good + " "):
            deferred(trial.decide(**{key: bad}))
    for changes in (
        dict(left_pin=trial.pair["right_pin"], right_pin=trial.pair["left_pin"]),
        dict(verdicts=[label(1), label(0)]),
        dict(verdicts=[label(0), label(1, (False, None))]),
        dict(context=trial.spec["context"] | {"protocol": "changed"}),
        dict(right=trial.pair["right"] + "\n"),
    ):
        deferred(trial.decide(**changes))


def test_rebinding_both_evaluations_cannot_reuse_old_verdict_pin():
    trial = Trial([label(0)])
    for role in ("left", "right"):
        trial.pair[role] += " "
        trial.pair[role + "_pin"] = paired.bind_evaluation(
            trial.pair[role], role=role, **trial.spec
        )
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide())


@pytest.mark.parametrize("role", ["left", "right"])
@pytest.mark.parametrize("fault", [
    "null", "number", "array", "missing_output", "missing_row", "duplicate_key",
    "order", "duplicate_id", "score",
])
def test_corrupt_evaluations_with_matching_hashes_are_never_accepted(role, fault):
    trial = Trial([label(0), label(1)], pairs=(CHANGE, CHANGE))
    record = json.loads(trial.pair[role])
    rows = record["item_results"]
    if fault == "missing_output":
        del rows[1]["raw_output"]
    elif fault == "missing_row":
        rows.pop()
    elif fault == "order":
        rows.reverse()
    elif fault == "duplicate_id":
        rows[1]["item_id"] = rows[0]["item_id"]
    elif fault == "score":
        record["metadata"]["per_item_scores"][0]["soft_score"] = 0.5
    elif fault != "duplicate_key":
        rows[1]["raw_output"] = {"null": None, "number": 1, "array": ["x"]}[fault]
    payload = json.dumps(record)
    if fault == "duplicate_key":
        payload = payload.replace('"raw_output":', '"raw_output":"private-x","raw_output":', 1)
    # Deliberately hash malformed records without the evaluation-time validator.
    trial.pair[role] = payload
    trial.pair[role + "_pin"] = paired._pin(payload, role, paired._material(**trial.spec))
    deferred(trial.decide(verdict_pin=trial.bind()))


@pytest.mark.parametrize("bp", [True, 0, -1, 10_001, 1.0, "1", Number(1), None])
def test_invalid_threshold_never_scores(bp):
    deferred(Trial([label(0)]).decide(min_gain_bp=bp))


@pytest.mark.parametrize("bad", [False, 0.0, -1, Number(0), None, 1])
def test_invalid_or_modified_row_budget_never_scores(bad):
    # Even changing to a valid budget of one would still guarantee a win.
    trial = Trial([label(i) for i in range(3)], pairs=(CHANGE,) * 3)
    deferred(trial.decide(max_bad_rows=bad))


@pytest.mark.parametrize("budget", [3, -1, True, 4.0, Number(4), None])
def test_full_margin_budget_required_even_for_verified_wins(budget):
    trial = Trial([label(0), label(1)], pairs=(CHANGE, CHANGE))
    deferred(trial.decide(max_scores=budget))


def test_distinct_available_scorers_required():
    trial = Trial([label(0)])
    for judge in (None, object(), trial.options["right_judge"]):
        deferred(trial.decide(left_judge=judge))


@pytest.mark.parametrize("options", [dict(failed="left"), dict(grades=(1, 2))])
def test_stored_gate_or_rubric_shortfall_vetoes_before_scoring(options):
    trial = Trial([label(0)], **options)
    assert paired.compare_saved(**trial.pair)["action"] == "SWITCH"
    deferred(trial.decide(min_gain_bp=2501))


def test_optimistic_margin_can_fail_before_the_first_callback():
    # Stored gain is 1/4, but half comes from judge drift on an identical answer.
    trial = Trial([label(0)], pairs=(CHANGE, SAME), grades=(1, 2))
    assert paired.compare_saved(**trial.pair)["gain"] == 0.25
    deferred(trial.decide(min_gain_bp=2500))


@pytest.mark.parametrize("side,grade,attempts", [("right", 5, 1), ("left", 1, 4)])
def test_margin_stops_at_first_unattainable_score(side, grade, attempts):
    trial = Trial([label(i) for i in range(3)], pairs=(CHANGE,) * 3)
    trial.options[side + "_judge"].cross_grade = grade
    deferred(trial.decide(min_gain_bp=7500), attempts)
    assert trial.calls[-1][:2] == (side, IDS[0])


@pytest.mark.parametrize("side,attempts", [("right", 2), ("left", 5)])
@pytest.mark.parametrize("fault", [
    "exception", "missing", "gate", "grade", "degraded", "item", "rubric",
])
def test_invalid_callback_counts_failed_attempt_and_redacts_details(side, attempts, fault):
    def corrupt(outcome, item, rubric):
        if item.id != IDS[1]:
            return outcome
        if fault == "exception":
            raise RuntimeError("private failure for " + item.id)
        if fault == "missing":
            return None
        if fault == "gate":
            outcome.result.gate_results["valid"] = False
        if fault == "grade":
            outcome.result.scores["q"] = True
        if fault == "degraded":
            outcome.degraded_capabilities.append("private fallback")
        if fault == "item":
            item.metadata["tag"][0] = True
        if fault == "rubric":
            rubric.dimensions[0].description = "private change"
        return outcome

    trial = Trial([label(i) for i in range(3)], pairs=(CHANGE,) * 3)
    trial.options[side + "_judge"].alter = corrupt
    deferred(trial.decide(max_scores=100), attempts)
    assert trial.calls[-1][:2] == (side, IDS[1])
    assert type(trial.spec["dataset"].items[1].metadata["tag"][0]) is int
    assert trial.spec["rubric"].dimensions[0].description == "quality"
