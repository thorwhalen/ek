"""The agent gate compares like with like: the same k, and a bound that may be infinite."""

import math

import pytest

from ek.agents import TaskSpec, agent_regression_gate, per_million, run_suite
from ek.agents.base import Cost, Episode
from ek.agents.harness import _summary


def _report(k, *, tokens=1000, fails=()):
    def agent(task):
        output = "wrong" if task.input in fails else task.gold
        return Episode(task_id=task.task_id, output=output, cost=Cost(input_tokens=tokens))

    tasks = [TaskSpec(task_id=str(i), input=i, gold=i) for i in range(6)]
    price = per_million(1.0, 1.0)
    return run_suite(agent, tasks, check="output", k=k, price=price, persist=False)


@pytest.mark.parametrize("current, baseline", [(2, 4), (4, 2)])
def test_another_k_is_refused(current, baseline):
    with pytest.raises(ValueError, match=r"\bk\b.*re-baseline"):
        agent_regression_gate(_report(current), _summary(_report(baseline)))


def test_the_same_k_is_compared():
    assert agent_regression_gate(_report(2), _summary(_report(2))).passed


def test_a_baseline_that_does_not_say_its_k_is_still_read():
    record = _summary(_report(2))
    del record["k"]
    assert agent_regression_gate(_report(2), record).passed


def _baseline_with_cost_ci(low, high):
    return {**_summary(_report(2)), "cost_per_success": 1e-3, "cost_ci": [low, high]}


def test_an_infinite_cost_bound_is_no_bound():
    dearer = _report(2, tokens=5000)
    assert math.isfinite(dearer.cost["cost_ci"][0])
    assert agent_regression_gate(dearer, _baseline_with_cost_ci(5e-4, None)).passed
    assert not agent_regression_gate(dearer, _baseline_with_cost_ci(5e-4, 2e-3)).passed


def test_a_baseline_without_an_interval_is_held_to_its_point():
    dearer = _report(2, tokens=5000)
    assert not agent_regression_gate(dearer, _baseline_with_cost_ci(None, None)).passed
