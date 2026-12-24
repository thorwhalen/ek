"""Usage records become tallies in which no token is billed twice, or not at all."""

import json
import math
from types import SimpleNamespace

import pytest

from ek.agents import (
    CostPerSuccessMetric,
    TaskSpec,
    agent_regression_gate,
    cost_from_usage,
    cost_report,
    dollars,
    episode_dollars,
    episode_from_messages,
    per_million,
    run_suite,
    save_agent_baseline,
)
from ek.agents.base import Cost, Episode
from ek.harness import regression_gate

PRICE = per_million(1.0, 10.0)


def _as_object(usage):
    return json.loads(json.dumps(usage), object_hook=lambda d: SimpleNamespace(**d))


def _tally(cost):
    return (
        cost.input_tokens,
        cost.cached_input_tokens,
        cost.output_tokens,
        cost.reasoning_tokens,
    )


OPENAI_CHAT = {
    "prompt_tokens": 1000,
    "completion_tokens": 300,
    "total_tokens": 1300,
    "prompt_tokens_details": {"cached_tokens": 800, "audio_tokens": None},
    "completion_tokens_details": {"reasoning_tokens": 200},
}
OPENAI_RESPONSES = {
    "input_tokens": 1000,
    "input_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 100},
    "output_tokens": 300,
    "output_tokens_details": {"reasoning_tokens": 200},
    "total_tokens": 1300,
}
ANTHROPIC = {
    "input_tokens": 50,
    "cache_creation_input_tokens": 150,
    "cache_read_input_tokens": 800,
    "output_tokens": 300,
    "output_tokens_details": {"thinking_tokens": 200},
}
INSPECT = {
    "input_tokens": 50,
    "input_tokens_cache_write": 150,
    "input_tokens_cache_read": 800,
    "output_tokens": 300,
    "reasoning_tokens": 200,
    "total_tokens": 1300,
}


CACHE_BESIDE = {
    "input_tokens": 50,
    "input_tokens_cache_read": 200,
    "output_tokens": 300,
}


@pytest.mark.parametrize("shape", [dict, _as_object])
@pytest.mark.parametrize(
    "usage", [OPENAI_CHAT, OPENAI_RESPONSES, ANTHROPIC, INSPECT], ids=str
)
def test_every_token_is_in_one_kind(usage, shape):
    cost = cost_from_usage(shape(usage))
    assert _tally(cost) == (200, 800, 100, 200)
    assert cost.total_tokens == 1300
    assert dollars(cost, PRICE) == pytest.approx((200 + 80 + 3000) * 1e-6)


@pytest.mark.parametrize(
    "usage, tally",
    [
        ({"prompt_tokens": 100, "completion_tokens": 20}, (100, 0, 20, 0)),
        ({"prompt_tokens": 100, "prompt_tokens_details": None}, (100, 0, 0, 0)),
        ({"prompt_tokens": 100, "cached_tokens": 60}, (40, 60, 0, 0)),
        ({"output_tokens": 30, "reasoning_tokens": 20}, (0, 0, 10, 20)),
        # a gateway that fills in both spellings of the same number
        (
            {
                "prompt_tokens": 1000,
                "prompt_tokens_details": {"cached_tokens": 800},
                "cache_read_input_tokens": 800,
                "cache_creation_input_tokens": 100,
            },
            (200, 800, 0, 0),
        ),
        # reasoning reported beside the output, as the total shows
        (
            {
                "prompt_tokens": 10,
                "completion_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 20},
                "total_tokens": 60,
            },
            (10, 0, 30, 20),
        ),
        ({"output_tokens": 5, "reasoning_tokens": 20}, (0, 0, 5, 20)),
        # the total tells also where the cache is beside the input: 50 + 200 + 300
        ({**CACHE_BESIDE, "reasoning_tokens": 200, "total_tokens": 550}, (50, 200, 100, 200)),
        ({**CACHE_BESIDE, "reasoning_tokens": 100, "total_tokens": 650}, (50, 200, 300, 100)),
        ({**CACHE_BESIDE, "reasoning_tokens": 100, "total_tokens": 450}, (50, 200, 300, 100)),
        # `prompt_tokens` holds what was read from the cache, whatever that is called
        ({"prompt_tokens": 100, "cache_read_input_tokens": 60}, (40, 60, 0, 0)),
        # more was read from the cache than came in: the two cannot overlap
        ({"prompt_tokens": 10, "cached_tokens": 60}, (10, 60, 0, 0)),
        ({}, (0, 0, 0, 0)),
    ],
)
def test_other_shapes(usage, tally):
    assert _tally(cost_from_usage(usage)) == tally


def _episodes():
    return [
        Episode(task_id="a", cost=Cost(input_tokens=1_000_000), success=True),
        Episode(task_id="b", success=True),
    ]


def test_an_episode_without_a_cost_record_is_not_free():
    assert math.isnan(episode_dollars(Episode(task_id="b"), price=PRICE))
    report = cost_report(_episodes(), price=PRICE)
    assert report["total_dollars"] is None and report["cost_per_success"] is None
    assert report["priced"] is False and report["total_tokens"] == 1_000_000


def test_a_metric_over_an_episode_without_a_cost_record_is_not_zero():
    metric = CostPerSuccessMetric(lambda episode, gold: True, price=PRICE)
    scores = [metric(episode, None) for episode in _episodes()]
    assert math.isnan(metric.aggregate(scores))


def _suite(agent, n=3):
    tasks = [TaskSpec(task_id=str(i), input=i, gold=i) for i in range(n)]
    return run_suite(agent, tasks, check="output", k=2, price=PRICE)


def test_a_priced_suite_over_bare_answers_has_no_cost(tmp_path):
    def with_cost(task):
        return Episode(
            task_id=task.task_id, output=task.gold, cost=Cost(input_tokens=1000)
        )

    bare = _suite(lambda task: task.gold)
    assert bare.success_rate == 1.0
    assert bare.cost["cost_per_success"] is None
    assert bare.cost["cost_ci"] == (None, None)
    priced = _suite(with_cost)
    assert priced.cost["cost_per_success"] == pytest.approx(1e-3)
    save_agent_baseline(priced, "priced", rootdir=str(tmp_path))
    gate = agent_regression_gate(bare, "priced", rootdir=str(tmp_path))
    assert not gate.passed and gate.cost_per_success is None
    assert gate.reasons == [
        "cost per success could not be compared: 6 episode(s) carry no Cost "
        "(baseline 0.001); if the baseline had none either, save it again"
    ]
    # a run that was not to be priced is compared on the rest
    tasks = [TaskSpec(task_id=str(i), input=i, gold=i) for i in range(3)]
    unpriced = run_suite(with_cost, tasks, check="output", k=2)
    assert agent_regression_gate(unpriced, "priced", rootdir=str(tmp_path)).passed


def test_one_episode_without_a_cost_does_not_open_the_gate(tmp_path):
    def agent(tokens, *, without=()):
        def run(task):
            cost = None if task.input in without else Cost(input_tokens=tokens)
            return Episode(task_id=task.task_id, output=task.gold, cost=cost)

        return run

    save_agent_baseline(_suite(agent(1000), n=20), "cheap", rootdir=str(tmp_path))
    dearer = _suite(agent(10_000, without=[3]), n=20)
    gate = agent_regression_gate(dearer, "cheap", rootdir=str(tmp_path))
    assert not gate.passed and "2 episode(s) carry no Cost" in gate.reasons[0]


def test_an_unknown_score_is_a_regression_from_a_known_one():
    def report(aggregate, **per_slice):
        return SimpleNamespace(metric="f1", aggregate=aggregate, per_slice=per_slice)

    def gate(current, baseline):
        base = {
            "metric": "f1",
            "aggregate": baseline.aggregate,
            "per_slice": baseline.per_slice,
        }
        return regression_gate(current, base, higher_is_better=True)

    nan = math.nan
    assert set(gate(report(nan, a=nan), report(0.9, a=0.9)).regressions) == {
        "__aggregate__",
        "a",
    }
    assert gate(report(nan, a=0.9), report(nan, a=0.9)).passed
    assert gate(report(0.9), report(nan)).passed


GEMINI = {
    "prompt_token_count": 900,
    "cached_content_token_count": 800,
    "tool_use_prompt_token_count": 100,
    "candidates_token_count": 100,
    "thoughts_token_count": 200,
    "total_token_count": 1300,
    "traffic_type": None,
}
BEDROCK = {
    "inputTokens": 50,
    "cacheReadInputTokens": 800,
    "cacheWriteInputTokens": 150,
    "outputTokens": 300,
    "totalTokens": 1300,
}


@pytest.mark.parametrize("shape", [dict, _as_object])
@pytest.mark.parametrize(
    "usage, tally", [(GEMINI, (200, 800, 100, 200)), (BEDROCK, (200, 800, 300, 0))]
)
def test_gemini_and_bedrock_records_have_their_tokens(usage, tally, shape):
    cost = cost_from_usage(shape(usage))
    assert _tally(cost) == tally and cost.total_tokens == 1300


@pytest.mark.parametrize(
    "usage, tally",
    [
        ({"prompt_token_count": 10, "candidates_token_count": 5}, (10, 0, 5, 0)),
        # fewer thoughts than output, and no total: they are beside it all the same
        ({"candidates_token_count": 30, "thoughts_token_count": 20}, (0, 0, 30, 20)),
        # it stopped before it answered
        ({"prompt_token_count": 10, "candidates_token_count": None}, (10, 0, 0, 0)),
        ({"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}, (10, 0, 5, 0)),
        ({"prompt_token_count": None, "candidates_token_count": None}, (0, 0, 0, 0)),
    ],
)
def test_partial_gemini_and_bedrock_records(usage, tally):
    assert _tally(cost_from_usage(usage)) == tally


class _Slotted:
    __slots__ = ("tokens_in",)

    def __init__(self):
        self.tokens_in = 5


@pytest.mark.parametrize(
    "usage",
    [{"tokens_in": 5}, SimpleNamespace(tokens_in=5, input_tokens=None), _Slotted()],
)
def test_a_record_of_unknown_shape_is_refused(usage):
    with pytest.raises(ValueError, match="fields are: tokens_in$"):
        cost_from_usage(usage)


@pytest.mark.parametrize("usage", [{}, SimpleNamespace(), {"tokens_in": None}, None])
def test_an_empty_record_costs_nothing(usage):
    assert _tally(cost_from_usage(usage)) == (0, 0, 0, 0)


def test_an_episode_whose_usage_is_of_unknown_shape_has_no_cost():
    messages = [{"role": "assistant", "content": "Done."}]
    with pytest.warns(UserWarning, match="no cost.*tokens_in"):
        episode = episode_from_messages(messages, usage={"tokens_in": 5})
    assert episode.output == "Done." and episode.cost is None


class _Computed:
    """Its fields are properties, as those of a protobuf record: ``vars`` lists none."""

    def __init__(self, **fields):
        self._fields = fields

    def __getattr__(self, name):
        try:
            return self.__dict__["_fields"][name]
        except KeyError:
            raise AttributeError(name) from None


class _Slots:
    __slots__ = ("input_tokens", "output_tokens", "never_set")

    def __init__(self):
        self.input_tokens, self.output_tokens = 9, 1


@pytest.mark.parametrize(
    "usage",
    [
        _Computed(prompt_tokens=9, completion_tokens=1),
        _Computed(prompt_token_count=9, candidates_token_count=1),
        _Slots(),
    ],
)
def test_the_fields_of_an_object_are_found_by_reading_them(usage):
    cost = cost_from_usage(usage)
    assert (cost.input_tokens, cost.output_tokens) == (9, 1)


def test_a_record_of_details_only_is_known():
    usage = {"prompt_tokens_details": {"cached_tokens": 5}}
    assert cost_from_usage(usage).cached_input_tokens == 5


@pytest.mark.parametrize("usage", [[{"input_tokens": 5}], '{"input_tokens": 5}'])
def test_a_text_or_a_list_is_not_a_usage_record(usage):
    with pytest.raises(ValueError, match="it is a (list|str)"):
        cost_from_usage(usage)


def test_details_without_a_known_count_are_refused():
    with pytest.raises(ValueError, match="input_tokens_details"):
        cost_from_usage({"input_tokens_details": {"text": 9}})
