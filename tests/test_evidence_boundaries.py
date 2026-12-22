"""Exercise evidence boundaries with exact counts and local saved evaluations."""

import json
from collections import OrderedDict

import pytest

from omegaprompt.core.judge_intersection import bind_intersection
from omegaprompt.core.judge_objective import bind_objective
from omegaprompt.core.judge_recheck import recheck_step
from omegaprompt.core.judge_verdicts import verdict_bounds
from omegaprompt.core.paired import bind_evaluation
from tests.test_judge_intersection import Trial


def test_r1_first_disagreement_takes_priority_over_a_sufficient_subset():
    win, loss = (False, True), (True, False)
    both, neither = (True, True), (False, False)
    args = dict(observations=[both, win, win, neither], total_items=4, min_gain_bp=2500)
    prefix = [(1, *win), (2, *win)]
    assert recheck_step(**args, checks=prefix) == dict(state="ASK", next_index=0, checked=2)

    # The last change is unverified. Its worst possible contribution is -1.
    for answer, state, floor in (
        (win, "CORRECTED", 2),
        (both, "SUBSET", 1),
        (loss, "CORRECTED", 0),
    ):
        checks = prefix + [(0, *answer)]
        assert recheck_step(**args, checks=checks) == dict(state=state, next_index=None, checked=3)
        checked_only = [(None, None)] * 4
        for i, old, new in checks:
            checked_only[i] = (old, new)
        assert verdict_bounds(checked_only, max_bad_rows=0)[0] == floor
    # With a loss at index zero, reaching the target depends on the remaining
    # primary tie. CORRECTED alone cannot certify a checked-only submission.
    assert verdict_bounds([loss, win, win, neither], max_bad_rows=0) == (1, 1)


def test_r2_matching_pins_cannot_reconcile_conflicting_costs():
    for role in ("left", "right"):
        trial = Trial()
        record = json.loads(trial.pair[role])
        for total, nested, valid in (
            (0.0, 5.0, False),
            (5.0, 0.0, False),
            (0.0, -1.0, False),
            (0.0, False, False),
            (0.0, 0.0, True),
            (5, 5.0, True),
        ):
            record["estimated_cost_units"] = total
            record["metadata"]["estimated_cost_units"] = nested
            payload = json.dumps(record)
            trial.pair[role] = payload
            trial.pair[role + "_pin"] = bind_evaluation(payload, role=role, **trial.spec)
            for side in ("first", "second"):
                trial.evidence[side + "_pin"] = trial.bind(trial.evidence[side])
            if valid:
                assert trial.decide() == dict(action="SWITCH", extra_scores=6)
            else:
                assert trial.decide() == dict(action="DEFER", reason="invalid_input", extra_scores=0)
                assert trial.calls == []


def test_r3_intersection_requires_plain_context_even_when_objective_accepts_ordered_dict():
    trial = Trial()
    plain = trial.spec["context"]
    ordered = OrderedDict(plain)
    policy = trial.spec | trial.policy
    alternate = dict(policy, context=ordered)
    assert bind_objective(**alternate, max_bad_rows=1) == bind_objective(**policy, max_bad_rows=1)
    with pytest.raises(ValueError, match=r"^Invalid intersection input\.$"):
        bind_intersection(**alternate)
    assert trial.decide(context=ordered) == dict(action="DEFER", reason="invalid_input", extra_scores=0)
    assert trial.calls == []
    assert bind_intersection(**policy) == trial.pin
    assert trial.decide(context=plain) == dict(action="SWITCH", extra_scores=6)
