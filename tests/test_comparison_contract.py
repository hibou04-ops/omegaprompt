"""Public comparison decisions, actual score calls and recheck boundaries."""

import json
from collections import OrderedDict
from itertools import product

import pytest

from omegaprompt.core.cross_judge import compare_crossed
from omegaprompt.core.judge_anchor import bind_anchors, compare_anchored
from omegaprompt.core.judge_intersection import (
    bind_intersection, compare_intersection, intersection_bounds,
)
from omegaprompt.core.judge_margin import compare_margin
from omegaprompt.core.judge_objective import compare_objective
from omegaprompt.core.judge_recheck import recheck_step
from omegaprompt.core.judge_verdicts import compare_verified, verdict_bounds
from omegaprompt.core.paired import bind_evaluation, compare_saved
from tests.test_judge_objective import RULE, LocalProvider, Trial, grade, label, spec


WIN, LOSS = (False, True), (True, False)
BOTH, NEITHER = (True, True), (False, False)
UNKNOWN = (None, None)
POLICY = dict(rule_pin=RULE, min_gain_bp=2500, advisory_dimensions=["verbosity"])


def _three_wins(*, failed=None):
    return Trial(
        3, bp=2500, bad=1, failed=failed,
        left=[grade(verbosity=1)] * 3, right=[grade(verbosity=5)] * 3,
    )


def _change_cost(trial, nested):
    # Simulate a contradiction already present at capture, with matching pins.
    record = json.loads(trial.pair["left"])
    record["estimated_cost_units"] = 0.0
    record["metadata"]["estimated_cost_units"] = nested
    payload = json.dumps(record)
    trial.pair["left"] = payload
    trial.pair["left_pin"] = bind_evaluation(payload, role="left", **trial.spec)
    trial.verdict_pin = trial.bind_evidence()


def _intersection(trial, pin, *, second=None, **changes):
    if second is None:
        second = trial.rows.copy()
    args = dict(
        **trial.pair, **POLICY, intersection_pin=pin,
        left_judge=trial.judges["left"], right_judge=trial.judges["right"],
        max_scores=2 * len(trial.spec["dataset"]),
        first=trial.rows, first_pin=trial.verdict_pin,
        second=second, second_pin=trial.bind_evidence(verdicts=second),
    )
    return compare_intersection(**(args | changes))


def test_p1_cost_checks_are_local_to_intersection_and_follow_saved_exits():
    inputs = spec(3)
    pin = bind_intersection(**inputs, **POLICY)
    # Use the offline provider's fixed answer key before generating either arm.
    anchors = [
        dict(id=item.id, accepted=[new], exhaustive=True)
        for item, (_, new) in zip(inputs["dataset"], LocalProvider(3, ()).answers, strict=True)
    ]
    anchor_pin = bind_anchors(dataset=inputs["dataset"], anchors=anchors)
    trial = _three_wins()
    assert compare_saved(**trial.pair)["action"] == "SWITCH"
    assert _intersection(trial, pin) == dict(action="SWITCH", extra_scores=6)
    assert len(trial.calls) == 6
    trial.calls.clear()

    for nested in (5.0, -1.0, False):
        _change_cost(trial, nested)
        assert compare_saved(**trial.pair)["action"] == "SWITCH"
        assert _intersection(trial, pin) == dict(
            action="DEFER", reason="invalid_input", extra_scores=0,
        )
        assert not trial.calls
        scoring = dict(
            **trial.pair, left_judge=trial.judges["left"], right_judge=trial.judges["right"],
            max_scores=6,
        )
        margin = dict(**scoring, min_gain_bp=2500)
        evidence = dict(
            rule_pin=RULE, max_bad_rows=1, verdicts=trial.rows, verdict_pin=trial.verdict_pin,
        )
        for compare, args in (
            (compare_crossed, scoring),
            (compare_margin, margin),
            (compare_anchored, dict(**margin, anchors=anchors, anchor_pin=anchor_pin)),
            (compare_verified, margin | evidence),
            (compare_objective, trial.options()),
        ):
            result = compare(**args)
            assert result["action"] == "SWITCH"
            assert result["extra_scores"] == len(trial.calls) == 6
            trial.calls.clear()

    blocked = _three_wins(failed=("right", 1))
    ordered = OrderedDict(blocked.spec["context"])
    assert _intersection(blocked, pin, context=ordered) == dict(action="BLOCK", extra_scores=0)
    _change_cost(blocked, 5.0)
    assert compare_saved(**blocked.pair)["action"] == "BLOCK"
    assert _intersection(blocked, pin) == dict(action="BLOCK", extra_scores=0)
    stale = blocked.pair["left"] + " "
    saved = compare_saved(**dict(blocked.pair, left=stale))
    assert saved["action"] == "DEFER"
    assert _intersection(blocked, pin, left=stale) == dict(
        action="DEFER", reason=saved["reason"], extra_scores=0,
    )
    assert not blocked.calls


def test_p2_tie_flip_precedes_a_sufficient_checked_subset():
    args = dict(observations=[BOTH, WIN, WIN, NEITHER], total_items=4, min_gain_bp=2500)
    prefix = [(1, *WIN), (2, *WIN)]
    assert recheck_step(**args, checks=prefix) == dict(state="ASK", next_index=0, checked=2)
    for answer, state in ((BOTH, "SUBSET"), (NEITHER, "CORRECTED")):
        # Two wins minus one possible loss meet the target with either tie.
        assert verdict_bounds([answer, WIN, WIN, UNKNOWN], max_bad_rows=0) == (1, 3)
        assert recheck_step(**args, checks=prefix + [(0, *answer)]) == dict(
            state=state, next_index=None, checked=3,
        )


def test_p3_malformed_and_infeasible_tables_raise_value_error_in_intersection_bounds():
    # Two opposite disputes force one win and one loss. Three cannot be reconciled.
    assert intersection_bounds([WIN] * 2, [LOSS] * 2) == (0, 0)
    for disputes in (2, 3):
        first, second = [WIN] * disputes, [LOSS] * disputes
        # Only the public exception type is guaranteed for overlapping failures.
        with pytest.raises(ValueError):
            intersection_bounds(first + ["bad"], second + ["bad"])
    with pytest.raises(ValueError):
        intersection_bounds([WIN] * 3, [LOSS] * 3)

    pin = bind_intersection(**spec(4), **POLICY)
    trial = Trial(4, bp=2500, bad=1)
    for last, reason in ((WIN, "inconsistent"), (UNKNOWN, "invalid_input")):
        rows = [label(i, *LOSS) for i in range(3)] + [label(3, *last)]
        result = _intersection(trial, pin, second=rows)
        assert result == dict(action="DEFER", reason=reason, extra_scores=0)
        assert not trial.calls


def test_p4_objective_checks_pins_and_score_budget_without_reconciling_costs():
    trial = _three_wins()
    original = trial.verdict_pin
    _change_cost(trial, 5.0)
    args = trial.options()
    assert compare_objective(**dict(args, verdict_pin=original)) == dict(
        action="DEFER", reason="invalid_verdict_pin", extra_scores=0,
    )
    assert compare_objective(**dict(args, max_scores=5)) == dict(
        action="DEFER", reason="invalid_score_budget", extra_scores=0,
    )
    assert not trial.calls
    assert compare_objective(**args) == dict(action="SWITCH", extra_scores=6)
    assert len(trial.calls) == 6


def test_p5_subset_treats_both_unchecked_ties_as_possible_losses():
    args = dict(observations=[BOTH, WIN, WIN, NEITHER], total_items=4, min_gain_bp=2500)
    checks = [(1, *WIN), (2, *WIN)]
    assert verdict_bounds(args["observations"], max_bad_rows=1) == (0, 3)
    # Retaining the one-error assumption rules out two losses. A subset cannot.
    outcomes = (BOTH, NEITHER, WIN, LOSS)
    gains = {
        (a, b): 2 + (a[1] - a[0]) + (b[1] - b[0]) for a, b in product(outcomes, repeat=2)
    }
    assert min(g for (a, b), g in gains.items() if a == BOTH or b == NEITHER) == 1
    assert min(gains.values()) == gains[LOSS, LOSS] == 0
    assert verdict_bounds([UNKNOWN, WIN, WIN, UNKNOWN], max_bad_rows=0) == (0, 4)
    assert recheck_step(**args, checks=checks) == dict(state="ASK", next_index=0, checked=2)
    assert recheck_step(**args, checks=checks + [(0, *BOTH)]) == dict(
        state="SUBSET", next_index=None, checked=3,
    )

    trial = Trial(4, rows=[label(1), label(2)], bp=2500, bad=0)
    assert compare_objective(**trial.options()) == dict(
        action="DEFER", reason="truth_unknown", extra_scores=0,
    )
    assert not trial.calls
    certified = [label(0, *BOTH), *trial.rows]
    pin = trial.bind_evidence(verdicts=certified)
    options = dict(trial.options(), verdicts=certified, verdict_pin=pin)
    assert compare_objective(**options) == dict(action="SWITCH", extra_scores=8)
    assert len(trial.calls) == 8
