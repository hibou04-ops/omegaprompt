"""Independent truth-table checks and offline UP30 comparisons."""

import hashlib
import json
from itertools import product

import pytest

from omegaprompt.core.judge_objective import bind_objective, compare_objective
from omegaprompt.core.judge_recheck import recheck_step
from omegaprompt.core.judge_verdicts import bind_verdicts
from omegaprompt.core.paired import bind_evaluation
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import JudgeResult, JudgeRubric
from omegaprompt.domain.params import PromptVariants
from omegaprompt.judges.base import JudgeOutcome
from omegaprompt.providers.base import ProviderResponse
from omegaprompt.targets.prompt_target import PromptTarget


WIN = (False, True)
LOSS = (True, False)
NEITHER = (False, False)
BOTH = (True, True)
LABELS = (WIN, LOSS, NEITHER, BOTH)


def _expect(rows, checks, state, index=None, *, size, bp):
    before = rows.copy(), checks.copy()
    result = recheck_step(
        observations=rows, checks=checks, total_items=size, min_gain_bp=bp,
    )
    assert (rows, checks) == before
    assert type(result) is dict
    assert result == {"state": state, "next_index": index, "checked": len(checks)}
    assert type(result["state"]) is str and type(result["checked"]) is int
    assert type(result["next_index"]) is type(index)


def _passes(table, size, bp):
    old_hits = sum(old for old, _ in table)
    new_hits = sum(new for _, new in table)
    return (new_hits - old_hits) * 10_000 >= size * bp


@pytest.mark.parametrize("n", range(5))
def test_every_small_table_prefix_and_first_disagreement(n):
    # Enumerate actual bit pairs, including both ties. No interval formulas.
    tables = list(product(LABELS, repeat=n))
    for observed in tables:
        rows = list(observed)
        possible = [
            table for table in tables
            if sum(a != b for a, b in zip(table, observed)) <= 1
        ]
        for bp in (1, 2500, 5000, 7500, 10_000):
            options = dict(size=n + 1, bp=bp)  # one unchanged item
            winners = [t for t in possible if _passes(t, **options)]
            if len(winners) == len(possible):
                _expect(rows, [], "PRIMARY", **options)
                continue
            if not winners:
                _expect(rows, [], "BELOW", **options)
                continue

            above = observed in winners
            # For SUBSET, rule out every losing completion, even many faults.
            # For BELOW, rule out only the winning one-fault alternatives.
            counterexamples = (
                [t for t in tables if not _passes(t, **options)] if above else winners
            )
            remaining = list(range(n))
            checks = []
            while counterexamples:
                choose = max if above else min
                i = choose(remaining, key=lambda j: rows[j][1] - rows[j][0])
                _expect(rows, checks, "ASK", i, **options)
                for answer in LABELS:
                    if answer == rows[i]:
                        continue
                    truth = rows.copy()
                    truth[i] = answer
                    state = "CORRECTED" if _passes(truth, **options) else "BELOW"
                    _expect(rows, checks + [(i, *answer)], state, **options)
                checks.append((i, *rows[i]))
                remaining.remove(i)
                counterexamples = [t for t in counterexamples if t[i] == rows[i]]
            _expect(rows, checks, "SUBSET" if above else "BELOW", **options)


def test_exact_gain_and_unchanged_denominator():
    _expect([WIN] * 3, [], "PRIMARY", size=3, bp=3333)
    _expect([WIN] * 3, [], "ASK", 0, size=3, bp=3334)
    _expect([WIN], [], "ASK", 0, size=10_000, bp=1)
    _expect([WIN], [], "BELOW", size=10_001, bp=1)
    _expect([WIN], [], "BELOW", size=1 << 20_000, bp=1)
    _expect([], [], "BELOW", size=1, bp=1)


def test_subset_must_hold_even_if_both_unchecked_ties_are_losses():
    rows = [BOTH, WIN, NEITHER, WIN]
    checks = [(1, *WIN), (3, *WIN)]
    # One bad tie would still leave one gain. Omitting both guarantees zero.
    _expect(rows, checks, "ASK", 0, size=4, bp=2500)
    _expect(rows, checks + [(0, *BOTH)], "SUBSET", size=4, bp=2500)


def test_a_tie_flip_consumes_the_fault_before_the_subset_stop():
    rows = [NEITHER, WIN, LOSS, BOTH, WIN, WIN]
    checks = [(i, *rows[i]) for i in (1, 4, 5, 0)]
    # Two unchecked rows could cost two points, so the second tie is needed.
    _expect(rows, checks, "ASK", 3, size=8, bp=2500)
    _expect(rows, checks + [(3, *BOTH)], "SUBSET", size=8, bp=2500)
    _expect(rows, checks + [(3, *NEITHER)], "CORRECTED", size=8, bp=2500)
    _expect(rows, checks + [(3, *LOSS)], "BELOW", size=8, bp=2500)


def test_stop_as_soon_as_no_single_unchecked_row_can_rescue():
    rows = [NEITHER, LOSS, WIN, BOTH, LOSS, WIN]
    checks = [(1, *LOSS), (4, *LOSS)]
    _expect(rows, checks, "BELOW", size=8, bp=2500)
    _expect(rows, checks, "ASK", 0, size=8, bp=1250)
    _expect(rows, checks + [(0, *BOTH)], "BELOW", size=8, bp=1250)
    _expect(rows, checks + [(0, *WIN)], "CORRECTED", size=8, bp=1250)


@pytest.mark.parametrize("pair,bp,state", [(WIN, 10_000, "SUBSET"), (NEITHER, 1, "BELOW")])
def test_long_prefix_in_one_invocation(pair, bp, state):
    n = 20_000 if pair == WIN else 10_000
    rows = [pair] * n
    checks = [(i, *pair) for i in range(n)]
    _expect(rows, checks[:-1], "ASK", n - 1, size=n, bp=bp)
    _expect(rows, checks, state, size=n, bp=bp)


class _Number(int):
    pass


class _Rows(list):
    pass


class _Record(tuple):
    pass


class _Trap:
    def fail(self, *args):
        raise AssertionError("untrusted operation")

    __getattribute__ = __iter__ = __len__ = __getitem__ = fail
    __eq__ = __lt__ = __gt__ = __bool__ = __index__ = __repr__ = __call__ = fail


def _reject(**changes):
    values = dict(observations=[WIN, WIN], checks=[], total_items=2, min_gain_bp=1)
    with pytest.raises(ValueError) as error:
        recheck_step(**(values | changes))
    assert str(error.value) == "Invalid recheck input."


def test_exact_inputs_only_without_inspecting_foreign_objects():
    trap = _Trap()
    for value in (True, False, 0, -1, 1.0, "private", None, _Number(2), trap):
        _reject(total_items=value)
        _reject(min_gain_bp=value)
    _reject(total_items=1)
    _reject(total_items=0, observations=[])
    _reject(min_gain_bp=10_001)
    _reject(min_gain_bp=1 << 20_000)
    for value in (None, (), {}, _Rows(), trap):
        _reject(observations=value)
        _reject(checks=value)
    for pair in (None, (), (True,), (*WIN, True), list(WIN), _Record(WIN), trap):
        _reject(observations=[WIN, pair])
    first = (0, *WIN)
    for check in (None, (), WIN, (*first, True), list(first), _Record(first), trap):
        _reject(checks=[check])
    for bit in (None, 0, 1, _Number(1), "private", trap):
        _reject(observations=[(bit, True)])
        _reject(observations=[(False, bit)])
        _reject(checks=[(0, bit, True)])
        _reject(checks=[(0, False, bit)])
    for index in (None, -1, 2, 1 << 20_000, False, True, _Number(0), 0.0, "0", trap):
        _reject(checks=[(index, *WIN)])
    _reject(observations=[WIN, WIN, WIN, (False, trap)], total_items=4)
    _reject(checks=[(0, *LOSS), (1, trap, True)])


@pytest.mark.parametrize("rows,bp,checks", [
    ([], 1, [(0, *WIN)]),
    ([WIN] * 3, 1, [(0, *WIN)]),                       # PRIMARY
    ([LOSS, LOSS], 1, [(0, *LOSS)]),                   # initial BELOW
    ([WIN, WIN], 1, [(1, *WIN)]),                     # tie broken by index
    ([WIN, WIN], 1, [(0, *WIN), (0, *WIN)]),          # duplicate
    ([NEITHER, WIN], 1, [(0, *NEITHER)]),             # wrong direction
    ([NEITHER, LOSS, WIN], 1, [(0, *NEITHER)]),
    ([WIN, WIN, NEITHER], 1, [(0, *WIN), (2, *WIN)]), # skipped request
    ([WIN, WIN, NEITHER], 1, [(0, *WIN), (1, *WIN), (2, *NEITHER)]),
    ([LOSS, WIN, NEITHER], 5000, [(0, *LOSS), (2, *NEITHER)]),
    ([WIN, WIN], 1, [(0, *LOSS), (1, *WIN)]),         # disagreement below
    ([WIN, WIN], 1, [(0, *BOTH), (1, *WIN)]),         # disagreement corrected
    ([NEITHER, NEITHER], 1, [(0, *BOTH), (1, *WIN)]), # different ties
    ([WIN], 1, [(0, *WIN), (0, *WIN)]),
])
def test_reject_nonprefix_and_all_surplus_evidence(rows, bp, checks):
    before = rows.copy(), checks.copy()
    _reject(observations=rows, checks=checks, total_items=max(1, len(rows)), min_gain_bp=bp)
    assert (rows, checks) == before


class _LocalAnswers:
    name = "offline"
    model = "letters"
    answers = {
        "a": ("a", "A"), "s": ("S", "S"), "b": ("B", "b"),
        "c": ("c", "C"), "d": ("d", "D"), "e": ("e", "?"),
    }

    def call(self, request):
        side = ("old", "new").index(request.system_prompt)
        return ProviderResponse(text=self.answers[request.user_message][side])


class _LocalJudge:
    name = "offline-grader"

    def __init__(self, veto=False):
        self.veto = veto
        self.calls = []

    def score(self, *, rubric, item, target_response):
        self.calls.append((item.id, target_response))
        return JudgeOutcome(
            result=JudgeResult(
                scores={"clarity": 3, "style": 3},
                gate_results={"valid": not (self.veto and target_response == "?")},
            ),
            usage={},
        )


def _saved_trial(veto):
    dataset = Dataset.from_items(
        dict(id="item-" + key, input=key, reference=key.upper()) for key in "asbcde"
    )
    rubric = JudgeRubric(
        dimensions=[
            dict(name="clarity", description="clear", weight=1),
            dict(name="style", description="style", weight=1),
        ],
        hard_gates=[dict(name="valid", description="valid format")],
    )
    variants = PromptVariants(system_prompts=["old", "new"])
    context = dict(
        split="test", protocol="offline", target=_LocalAnswers.model, judge=_LocalJudge.name,
        variants=hashlib.sha256(variants.model_dump_json().encode()).hexdigest(),
    )
    spec = dict(dataset=dataset, rubric=rubric, context=context)
    policy = dict(
        rule_pin=hashlib.sha256(b"exact equality to item reference").hexdigest(),
        min_gain_bp=1666, advisory_dimensions=["style"],
    )
    # Commit both policies before either role runs.
    policies = {
        bad: bind_objective(**spec, **policy, max_bad_rows=bad) for bad in (1, 0)
    }
    assert policies[0] != policies[1]
    saved = {}
    for side, role in enumerate(("left", "right")):
        judge = _LocalJudge(veto and role == "left")
        target = PromptTarget(
            dataset=dataset, rubric=rubric, variants=variants,
            target_provider=_LocalAnswers(), judge=judge,
        )
        params = dict(target.neutral_params(), system_prompt_variant=side)
        payload = target.evaluate(params, use_cache=False).model_dump_json()
        saved[role] = payload
        saved[role + "_pin"] = bind_evaluation(payload, role=role, **spec)
        saved[role + "_judge"] = judge
        judge.calls.clear()
    return spec | policy | saved, policies


def _changed(saved):
    left = json.loads(saved["left"])["item_results"]
    right = json.loads(saved["right"])["item_results"]
    changes = []
    for item, old, new in zip(saved["dataset"], left, right, strict=True):
        assert old["item_id"] == new["item_id"] == item.id
        if old["raw_output"] != new["raw_output"]:
            changes.append((item, old["raw_output"], new["raw_output"]))
    return changes


def _bind_table(saved, policies, bad, table):
    pin = bind_verdicts(
        left_pin=saved["left_pin"], right_pin=saved["right_pin"],
        rule_pin=saved["rule_pin"], max_bad_rows=bad, verdicts=table,
    )
    return dict(
        max_bad_rows=bad, objective_pin=policies[bad], verdicts=table, verdict_pin=pin,
    )


def _verify(reference, answer):
    # Deterministic and blind to role, grades and previous labels.
    return answer == reference


@pytest.mark.parametrize("route", ["SUBSET", "CORRECTED"])
@pytest.mark.parametrize("veto", [False, True])
def test_up30_recheck_with_saved_evaluations_and_late_gate(route, veto):
    saved, policies = _saved_trial(veto)
    changed = _changed(saved)
    assert [item.input for item, _, _ in changed] == list("abcde")
    # Independent first-pass labels. In the correction case both bits on c
    # were transcribed incorrectly. The unchanged s still counts in the goal.
    labels = {
        "a": WIN, "b": LOSS, "c": LOSS if route == "CORRECTED" else WIN,
        "d": WIN, "e": NEITHER,
    }
    initial = []
    for item, _, _ in changed:
        old, new = labels[item.input]
        initial.append(dict(id=item.id, left_ok=old, right_ok=new))
    primary = _bind_table(saved, policies, 1, initial)
    budget = 2 * len(changed)
    assert compare_objective(**saved, **primary, max_scores=budget) == {
        "action": "DEFER", "reason": "truth_unknown", "extra_scores": 0,
    }
    observations = [(row["left_ok"], row["right_ok"]) for row in initial]
    checks = []
    while True:
        step = recheck_step(
            observations=observations, checks=checks,
            total_items=len(saved["dataset"]), min_gain_bp=saved["min_gain_bp"],
        )
        if step["state"] != "ASK":
            break
        i = step["next_index"]
        item, old, new = changed[i]
        checks.append((i, _verify(item.reference, old), _verify(item.reference, new)))

    assert step == {"state": route, "next_index": None, "checked": len(checks)}
    if step["state"] == "SUBSET":
        assert checks == [(0, *WIN), (2, *WIN), (3, *WIN)]
        final = [
            dict(id=changed[i][0].id, left_ok=old, right_ok=new)
            for i, old, new in checks
        ]
        assert [row["id"] for row in final] == ["item-a", "item-c", "item-d"]
    else:
        assert checks == [(1, *LOSS), (2, *WIN)]
        # One proven error exhausts the bound. Keep every other label intact.
        i, old, new = checks[-1]
        final = initial.copy()
        final[i] = dict(initial[i], left_ok=old, right_ok=new)
        assert [j for j, row in enumerate(final) if row != initial[j]] == [i]

    certified = _bind_table(saved, policies, 0, final)
    assert certified["verdict_pin"] != primary["verdict_pin"]
    stale = dict(certified, verdict_pin=primary["verdict_pin"])
    assert compare_objective(**saved, **stale, max_scores=budget) == {
        "action": "DEFER", "reason": "invalid_verdict_pin", "extra_scores": 0,
    }
    assert compare_objective(**saved, **certified, max_scores=2 * len(checks)) == {
        "action": "DEFER", "reason": "invalid_score_budget", "extra_scores": 0,
    }
    decision = compare_objective(**saved, **certified, max_scores=budget)
    # Both judges must cross-score even the unchecked last change. Only the
    # left judge can veto the new answer on that row, on the very last call.
    assert saved["right_judge"].calls == [(item.id, old) for item, old, _ in changed]
    assert saved["left_judge"].calls == [(item.id, new) for item, _, new in changed]
    if veto:
        assert decision == {"action": "DEFER", "reason": "invalid_scoring", "extra_scores": 10}
    else:
        assert decision == {"action": "SWITCH", "extra_scores": 10}
