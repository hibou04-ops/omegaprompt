"""Hard-gate completeness and saved score consistency, without provider calls."""

import json
from unittest.mock import Mock

import pytest
from omegaprompt.core.fitness import CompositeFitness, item_fitness
from omegaprompt.core.replay import replay_scores
from omegaprompt.domain.dataset import Dataset
from omegaprompt.domain.judge import Dimension, HardGate, JudgeResult, JudgeRubric
from omegaprompt.judges import EnsembleJudge, JudgeError, RuleCheck, RuleJudge
from pydantic import ValidationError


def rubric(*modes):
    return JudgeRubric(
        dimensions=[Dimension(name="d", description="grade", weight=1)],
        hard_gates=[
            HardGate(name=mode, description=mode, evaluator=mode) for mode in modes
        ],
    )


def result(grade=5, **gates):
    return JudgeResult(scores={"d": grade}, gate_results=gates)


data = Dataset.from_items([{"id": "x", "input": "a"}])
single = rubric("judge")


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"judge": False},
        {"judge": True},
        {"post": True},
        {"post": True, "judge": True, "x": False},
    ],
)
def test_incomplete_or_unknown_is_neither_failure_nor_success(flags):
    spec = rubric("judge", "post")
    agg = CompositeFitness(spec)
    valid = result(judge=True, post=True)
    assert agg.evaluate([("prev", valid)]) == 1.0
    bad = result(**flags)
    with pytest.raises(JudgeError):
        item_fitness(bad, spec)
    with pytest.raises(JudgeError):
        agg.evaluate([("one", valid), ("two", bad)])
    assert agg.last_per_item == []
    assert agg.pass_rate() == 0.0


def test_no_gates_and_zero_by_two_routes():
    assert item_fitness(result(), rubric()) == 1
    agg = CompositeFitness(single)
    assert (
        agg.evaluate([("low", result(1, judge=True)), ("fail", result(judge=False))])
        == 0
    )
    assert [it.gates_passed for it in agg.last_per_item] == [True, False]
    assert agg.pass_rate() == 0.5


@pytest.mark.parametrize("value", [0, 1, "false", "yes", None, []])
def test_nonboolean_at_parse_rule_and_mutable_boundary(value):
    with pytest.raises(ValidationError):
        result(judge=value)
    changed = result(judge=True)
    changed.gate_results["judge"] = value
    with pytest.raises(JudgeError):
        item_fitness(changed, single)
    check = RuleJudge(checks=[RuleCheck("rule", lambda *_: value)])
    with pytest.raises(JudgeError):
        check.score(rubric=rubric("rule"), item=data.items[0], target_response="x")


def test_ensemble_can_skip_fallback_on_explicit_rule_failure():
    spec = rubric("rule", "judge")
    fallback = Mock()
    check = RuleJudge(checks=[RuleCheck("rule", lambda *_: False)])
    judge = EnsembleJudge(rule_judge=check, fallback=fallback)
    outcome = judge.score(rubric=spec, item=data.items[0], target_response="x")
    assert item_fitness(outcome.result, spec) == 0
    assert CompositeFitness(spec).evaluate([("x", outcome.result)]) == 0
    fallback.score.assert_not_called()
    for malformed in (
        result(1, rule=True),
        result(5, rule=False),
        result(1, judge=False),
    ):
        with pytest.raises(JudgeError):
            item_fitness(malformed, spec)


def saved():
    return {
        "params": {},
        "fitness": 0.0,
        "n_trials": 1,
        "hard_gate_pass_rate": 0.0,
        "item_results": [
            {
                "item_id": "x",
                "params": {},
                "raw_output": "",
                "judge": result(judge=False).model_dump(),
            }
        ],
        "metadata": {
            "hard_gate_pass_rate": 0.0,
            "per_item_scores": [
                {
                    "item_id": "x",
                    "gates_passed": False,
                    "soft_score": 1.0,
                    "final_score": 0.0,
                }
            ],
        },
    }


def test_replay_valid_and_duplicate_json_key():
    payload = json.dumps(saved())
    assert replay_scores(payload, rubric=single, dataset=data)[0].gates_passed is False
    with pytest.raises(JudgeError, match="Duplicate"):
        replay_scores(
            payload.replace('"judge": false', '"judge": true, "judge": false'),
            rubric=single,
            dataset=data,
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(fitness=1.0),
        lambda r: r.pop("hard_gate_pass_rate"),
        lambda r: r.update(n_trials=12),
        lambda r: r["item_results"].clear(),
        lambda r: r["item_results"].append(r["item_results"][0]),
        lambda r: r["item_results"][0].update(item_id="other"),
        lambda r: r["item_results"][0]["judge"].update(gate_results={}),
        lambda r: r["item_results"][0]["judge"].update(gate_results={"judge": True}),
        lambda r: r["item_results"][0]["judge"].update(scores={"d": 6}),
        lambda r: r["metadata"].clear(),
        lambda r: r["metadata"].update(hard_gate_pass_rate=False),
        lambda r: r["metadata"]["per_item_scores"][0].update(gates_passed=0),
        lambda r: r["metadata"]["per_item_scores"][0].update(final_score=True),
        lambda r: r["metadata"]["per_item_scores"][0].update(soft_score=0.0),
    ],
)
def test_inconsistent_saved_scores(change):
    raw = saved()
    change(raw)
    with pytest.raises(JudgeError):
        replay_scores(json.dumps(raw), rubric=single, dataset=data)
