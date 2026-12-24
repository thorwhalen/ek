"""One-way adapters: turn whatever your agent already emits into an ``ek`` :class:`Episode`.

The dependency direction is the ``ek -> ocracy`` rule restated, and it is a **hard rule**:
``ek -> inspect_ai / deepeval / ragas`` (via the ``ek[agents]`` extra), **never the reverse**.

Note what that buys: ``ek`` core depends only on the *shape* of what those tools emit, so the
adapters here **duck-type** and import nothing. You need the extra to *run* Inspect or DeepEval;
you do not need it to *score* what they produced -- exactly as ``ek`` evaluates any
``OcrResult``-shaped object without importing an OCR engine.

The workhorse is :func:`trajectory_from_messages`: provider-shaped chat transcripts (OpenAI- and
Anthropic-style ``tool_calls`` / ``tool_use`` blocks) are the universal wire format for a
tool-using agent, and parsing them needs no SDK at all.

Example:
    >>> messages = [
    ...     {"role": "user", "content": "weather in Paris?"},
    ...     {"role": "assistant", "tool_calls": [
    ...         {"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
    ...     {"role": "tool", "content": "18C"},
    ...     {"role": "assistant", "content": "It is 18C in Paris."},
    ... ]
    >>> traj = trajectory_from_messages(messages)
    >>> traj.tools
    ('get_weather',)
    >>> traj.steps[0].args, traj.steps[0].observation
    ({'city': 'Paris'}, '18C')
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Callable, Iterator, Optional

from .base import Cost, Episode, RunProvenance, Step, TaskSpec, Trajectory


def _loads(args: Any) -> dict:
    """Tool arguments arrive as a JSON *string* on the wire; as a dict in-process."""
    if isinstance(args, Mapping):
        return dict(args)
    if isinstance(args, str) and args.strip():
        try:
            parsed = json.loads(args)
            return dict(parsed) if isinstance(parsed, Mapping) else {"_": parsed}
        except json.JSONDecodeError:
            # A malformed tool-call payload is itself an evaluable failure, not a crash.
            return {"_malformed": args}
    return {}


def _read_call(call: Any) -> Optional[tuple]:
    """Read ``(name, args)`` from ONE tool call in any of the shapes the ecosystem emits.

    There are three, and getting this wrong is a *silent* wrong answer (the call is dropped and
    the episode scores as though the agent never called anything):

    - **OpenAI wire / dict**: ``{"function": {"name": …, "arguments": "<json string>"}}`` -- the
      name is *nested* and the arguments are a JSON **string**.
    - **Inspect AI object**: ``ToolCall(function="get_weather", arguments={...})`` -- ``.function``
      IS the name (a plain string), and the arguments are already a dict.
    - **OpenAI SDK object**: ``call.function.name`` / ``call.function.arguments``.
    """
    if isinstance(call, Mapping):
        fn = call.get("function", call)
        if isinstance(fn, Mapping):  # nested: OpenAI wire format
            name = fn.get("name") or ""
            raw = fn.get("arguments", fn.get("args", fn.get("input", {})))
        else:  # flat: {"function": "get_weather", "arguments": {...}}
            name = fn if isinstance(fn, str) else call.get("name", "")
            raw = call.get("arguments", call.get("args", call.get("input", {})))
        return (str(name), _loads(raw)) if name else None

    # Object shapes (Inspect's ToolCall, the OpenAI SDK's objects).
    fn = getattr(call, "function", None)
    if fn is not None and not isinstance(fn, str):  # nested object: call.function.name
        name = getattr(fn, "name", "") or ""
        raw = getattr(fn, "arguments", getattr(fn, "args", {}))
    else:  # flat object: call.function is the name (Inspect)
        name = fn if isinstance(fn, str) else (getattr(call, "name", "") or "")
        raw = getattr(
            call, "arguments", getattr(call, "args", getattr(call, "input", {}))
        )
    return (str(name), _loads(raw)) if name else None


def _tool_use_block(block: Any) -> Optional[tuple]:
    """Read an Anthropic ``tool_use`` content block (dict- or object-shaped)."""
    kind = (
        block.get("type")
        if isinstance(block, Mapping)
        else getattr(block, "type", None)
    )
    if kind != "tool_use":
        return None
    if isinstance(block, Mapping):
        name, raw = block.get("name", ""), block.get("input", {})
    else:
        name, raw = getattr(block, "name", ""), getattr(block, "input", {})
    return (str(name), _loads(raw)) if name else None


def _tool_calls_of(message: Mapping) -> list:
    """Extract ``(name, args)`` pairs from an assistant message, in any provider's shape."""
    calls: list = []
    for call in message.get("tool_calls") or ():
        got = _read_call(call)
        if got:
            calls.append(got)
    # Anthropic: content is a list of blocks, one of which may be a tool_use.
    content = message.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        for block in content:
            got = _tool_use_block(block)
            if got:
                calls.append(got)
    return calls


def _text_of(message: Mapping) -> str:
    """The plain text of a message (flattening content blocks, dict- or object-shaped)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts = []
        for block in content:
            if isinstance(block, Mapping):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif getattr(block, "type", None) == "text":
                parts.append(getattr(block, "text", ""))
        return "".join(parts)
    return ""


def trajectory_from_messages(messages: Sequence[Mapping]) -> Trajectory:
    """Parse a chat transcript into a :class:`~ek.agents.base.Trajectory`.

    Each assistant tool call becomes a :class:`~ek.agents.base.Step`, and the *next* tool/result
    message becomes that step's ``observation``. A tool message carrying an error marks the step
    as errored -- error *recovery* across later steps is itself an evaluable signal.
    """
    steps: list = []
    pending: list = []
    for message in messages:
        role = message.get("role", "")
        if role == "assistant":
            for name, args in _tool_calls_of(message):
                pending.append(Step(tool=name, args=args))
        elif role in ("tool", "function", "user") and pending:
            # Attach results to the outstanding calls, in order.
            observation = _text_of(message) or message.get("content")
            is_error = bool(message.get("is_error"))
            step = pending.pop(0)
            steps.append(
                Step(
                    tool=step.tool,
                    args=step.args,
                    observation=observation,
                    error=str(observation) if is_error else None,
                )
            )
    steps.extend(pending)  # calls that never got a result (the agent stopped)
    return Trajectory(steps=steps)


# What the providers call each kind of token in a usage record.
_INPUT_TOTAL = ("input_tokens", "prompt_tokens", "prompt_token_count", "inputTokens")
_OUTPUT_TOTAL = (
    "output_tokens",
    "completion_tokens",
    "candidates_token_count",
    "outputTokens",
)
_INPUTS_WITH_CACHE = ("prompt_tokens", "prompt_token_count")
_CACHED_IN_INPUT = ("cached_tokens", "cached_content_token_count")
_CACHED_BESIDE_INPUT = (
    "cache_read_input_tokens",
    "cache_read_tokens",
    "input_tokens_cache_read",
    "cacheReadInputTokens",
)
_CACHE_WRITTEN = (
    "cache_creation_input_tokens",
    "input_tokens_cache_write",
    "cacheWriteInputTokens",
)
_REASONING = ("reasoning_tokens", "thoughts_token_count")
_INPUT_OF_TOOLS = "tool_use_prompt_token_count"  # Gemini's own tools
_THINKING = "thinking_tokens"  # in the details of the output
_INPUT_DETAILS = ("input_tokens_details", "prompt_tokens_details")
_OUTPUT_DETAILS = ("output_tokens_details", "completion_tokens_details")
_KNOWN_USAGE_FIELDS = (
    *_INPUT_TOTAL,
    *_OUTPUT_TOTAL,
    *_CACHED_IN_INPUT,
    *_CACHED_BESIDE_INPUT,
    *_CACHE_WRITTEN,
    *_REASONING,
    _INPUT_OF_TOOLS,
    _THINKING,
)


def _filled_fields(record: Any) -> list:
    """The names of the fields of a record, a mapping or an object, that hold a value.

    A text or a sequence has no fields: its type is named if it is not empty.
    """
    if isinstance(record, (str, bytes, list, tuple)):
        return [f"none, it is a {type(record).__name__}"] if record else []
    if isinstance(record, Mapping):
        fields = record
    elif hasattr(record, "__dict__"):
        # a pydantic model keeps the fields it does not declare in `model_extra`
        fields = {**vars(record), **(getattr(record, "model_extra", None) or {})}
    else:
        names = [name for name in dir(record) if not name.startswith("_")]
        fields = {name: getattr(record, name, None) for name in names}
        fields = {name: v for name, v in fields.items() if not callable(v)}
    return [name for name, value in fields.items() if value is not None]


def cost_from_usage(usage: Any, *, latency_s: Optional[float] = None) -> Cost:
    """Build a :class:`~ek.agents.base.Cost` from a provider ``usage`` object or dict.

    Understands the OpenAI (``prompt_tokens`` / ``completion_tokens``, or ``input_tokens``
    / ``output_tokens``, with nested ``*_details``), Anthropic (``input_tokens`` /
    ``output_tokens`` / ``cache_read_input_tokens`` / ``cache_creation_input_tokens``),
    Inspect (``input_tokens_cache_read`` / ``input_tokens_cache_write``), Gemini
    (``prompt_token_count`` / ``candidates_token_count``) and Bedrock (``inputTokens`` /
    ``outputTokens``) spellings. A record that has fields, but none of the known ones,
    raises a ``ValueError`` that names them; an empty record costs nothing.

    A :class:`~ek.agents.base.Cost` prices each kind of token on its own, so every token is
    put in one kind only: cached and reasoning tokens that the provider counts in its input
    and output totals are taken out of them. Tokens written to a cache count as input
    tokens; what a provider charges for them above its input rate is not included.

    Example:
        >>> c = cost_from_usage({"prompt_tokens": 100, "completion_tokens": 20})
        >>> c.input_tokens, c.output_tokens
        (100, 20)
        >>> c = cost_from_usage({
        ...     "prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80},
        ...     "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 15},
        ... })
        >>> c.input_tokens, c.cached_input_tokens, c.output_tokens, c.reasoning_tokens
        (20, 80, 5, 15)
    """
    def read(record, *names):
        """The first of ``names`` that ``record`` has a value for, or ``None``."""
        for name in names:
            if isinstance(record, Mapping):
                got = record.get(name)
            else:
                got = getattr(record, name, None)
            if got is not None:
                return got
        return None

    def count(record, *names):
        return int(read(record, *names) or 0)

    input_details = read(usage, *_INPUT_DETAILS)
    output_details = read(usage, *_OUTPUT_DETAILS)

    # Asked by reading: an object may compute its fields, and not list them
    is_known = any(
        read(record, *_KNOWN_USAGE_FIELDS) is not None
        for record in (usage, input_details, output_details)
    )
    if not is_known and (fields := _filled_fields(usage)):
        raise ValueError(
            "No known count of input or output tokens in this usage record, whose "
            f"fields are: {', '.join(map(str, fields))}"
        )

    # Gemini counts the results of its own tools, input to the model, beside the prompt
    input_total = count(usage, *_INPUT_TOTAL) + count(usage, _INPUT_OF_TOOLS)
    output_total = count(usage, *_OUTPUT_TOTAL)
    total = count(usage, "total_tokens")

    # Input: OpenAI's totals include the cached tokens (and so does whoever answers with
    # `prompt_tokens`), as do Gemini's; Anthropic's, Inspect's and Bedrock's leave them out.
    cached = count(input_details, "cached_tokens") or count(
        usage, *_CACHED_IN_INPUT
    )
    is_in_input = bool(cached) or read(usage, *_INPUTS_WITH_CACHE) is not None
    cached = cached or count(usage, *_CACHED_BESIDE_INPUT)
    if not is_in_input:
        input_tokens = input_total + count(usage, *_CACHE_WRITTEN)
    else:
        input_tokens = input_total - cached if cached <= input_total else input_total

    # Output: every provider bills reasoning as output, and counts it in the output, but
    # for the few that report it beside the output, which their total then shows. Gemini's
    # thoughts always are.
    reasoning = count(output_details, "reasoning_tokens", _THINKING) or count(
        usage, *_REASONING
    )
    counted = input_tokens + cached + output_total
    is_beside_output = (
        read(usage, "thoughts_token_count") is not None
        or reasoning > output_total
        or (
            total != counted
            and total - reasoning in (counted, input_total + output_total)
        )
    )
    return Cost(
        input_tokens=input_tokens,
        output_tokens=output_total if is_beside_output else output_total - reasoning,
        cached_input_tokens=cached,
        reasoning_tokens=reasoning,
        latency_s=latency_s,
    )


def episode_from_messages(
    messages: Sequence[Mapping],
    *,
    task_id: str = "",
    usage: Any = None,
    output: Any = None,
    final_state: Any = None,
    latency_s: Optional[float] = None,
) -> Episode:
    """Build a full :class:`~ek.agents.base.Episode` from a transcript (+ optional usage/state).

    ``output`` defaults to the last assistant text -- the agent's final answer. A ``usage``
    that :func:`cost_from_usage` cannot read gives a warning and an episode without a cost
    (nor ``latency_s``, which is part of it).
    """
    trajectory = trajectory_from_messages(messages)
    if output is None:
        assistant_texts = [
            _text_of(m) for m in messages if m.get("role") == "assistant"
        ]
        output = next((t for t in reversed(assistant_texts) if t), None)
    cost = None
    if usage is not None:
        try:
            cost = cost_from_usage(usage, latency_s=latency_s)
        except ValueError as error:  # the run is done, and may be paid: keep the rest
            warnings.warn(f"This episode has no cost. {error}", stacklevel=2)
    return Episode(
        task_id=task_id,
        trajectory=trajectory,
        output=output,
        final_state=final_state,
        cost=cost,
    )


def from_inspect_sample(sample: Any, *, task_id: str = "") -> Episode:
    """Adapt an Inspect AI ``EvalSample``-shaped object into an :class:`Episode` (duck-typed).

    Reads ``.messages``, ``.output`` and ``.id`` -- no ``inspect_ai`` import required, so scoring
    an Inspect log never drags the harness into ``ek``'s dependency closure.
    """
    messages = getattr(sample, "messages", None) or []
    raw = [m if isinstance(m, Mapping) else _message_dict(m) for m in messages]
    output = getattr(sample, "output", None)
    completion = getattr(output, "completion", None) if output is not None else None
    usage = getattr(output, "usage", None) if output is not None else None
    return episode_from_messages(
        raw,
        task_id=task_id or str(getattr(sample, "id", "") or ""),
        usage=usage,
        output=completion,
    )


#: Inspect's letter grades (CORRECT / INCORRECT / PARTIAL / NOANSWER) and common word grades
#: as numbers -- the mapping ``inspect_ai.scorer.value_to_float`` uses, restated so reading a
#: log needs no ``inspect_ai`` import.
INSPECT_SCORE_VALUES = {
    "C": 1.0,
    "I": 0.0,
    "P": 0.5,
    "N": 0.0,
    "yes": 1.0,
    "no": 0.0,
    "true": 1.0,
    "false": 0.0,
}

#: A sample counts as a success when its score reaches this (1.0 = fully correct; a PARTIAL
#: "P" grade is 0.5, so it is a failure unless the threshold is lowered).
DEFAULT_SUCCESS_THRESHOLD = 1.0


def inspect_score_value(value: Any) -> Optional[float]:
    """An Inspect ``Score.value`` as a float, or ``None`` when it is not a scalar grade.

    Example:
        >>> inspect_score_value("C"), inspect_score_value("P"), inspect_score_value(0.25)
        (1.0, 0.5, 0.25)
        >>> inspect_score_value({"accuracy": 1.0}) is None   # a multi-value score: no scalar
        True
    """
    if isinstance(value, (bool, int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if text in INSPECT_SCORE_VALUES:
            return INSPECT_SCORE_VALUES[text]
        if text.lower() in INSPECT_SCORE_VALUES:
            return INSPECT_SCORE_VALUES[text.lower()]
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    # NaN/inf is "no grade", not a failure (nan >= threshold would silently read as False).
    return number if math.isfinite(number) else None


def _str_or_empty(value: Any) -> str:
    return "" if value is None else str(value)


def episodes_from_inspect_log(
    log: Any,
    *,
    scorer: Optional[str] = None,
    success_threshold: float = DEFAULT_SUCCESS_THRESHOLD,
    task_prefix: str = "",
) -> Iterator[Episode]:
    """Yield one graded :class:`Episode` per sample *per epoch* of an Inspect ``EvalLog``.

    ``task_prefix`` (e.g. the Inspect task name) is prepended as ``"<prefix>/<sample id>"`` --
    needed when pooling several logs, whose sample ids (often ``1, 2, 3``) would otherwise
    collide and be counted as extra trials of one task. A ``scorer`` that no sample has raises
    ``ValueError`` (a typo would otherwise leave every episode silently ungraded).

    Duck-typed like :func:`from_inspect_sample` (no ``inspect_ai`` import): reads
    ``log.samples`` and ``log.eval``. Each sample's score -- the ``scorer`` named, else the
    first -- is read with :func:`inspect_score_value` and the episode is graded
    ``success = value >= success_threshold``; a sample with no scalar score stays ungraded
    (``success=None``) rather than being silently counted as a failure.

    Inspect's ``epochs`` are ek's *trials*: an eval run with ``epochs=k`` yields k episodes per
    ``task_id`` (the sample id), which is exactly what :func:`~ek.agents.reliability` needs for
    ``pass^k``. The run's model and task version are recorded as :class:`RunProvenance`.

    Example (a log-shaped stand-in; a real ``EvalLog`` has the same attributes):
        >>> from types import SimpleNamespace as NS
        >>> sample = NS(id="q1", epoch=1, messages=[], output=NS(completion="4", usage=None),
        ...             scores={"match": NS(value="C")})
        >>> log = NS(samples=[sample], eval=NS(model="mockllm/model", task_version=0))
        >>> [(e.task_id, e.success, e.meta["epoch"]) for e in episodes_from_inspect_log(log)]
        [('q1', True, 1)]
    """
    info = getattr(log, "eval", None)
    run = RunProvenance(
        model=_str_or_empty(getattr(info, "model", None)),
        suite_version=_str_or_empty(getattr(info, "task_version", None)),
    )
    samples = list(getattr(log, "samples", None) or ())
    if scorer is not None and samples:
        known = {name for s in samples for name in (getattr(s, "scores", None) or {})}
        if scorer not in known:
            raise ValueError(
                f"episodes_from_inspect_log: no sample has a score named {scorer!r} "
                f"(scorers in this log: {sorted(known)}) -- every episode would be ungraded."
            )
    for sample in samples:
        scores = getattr(sample, "scores", None) or {}
        name = scorer if scorer is not None else next(iter(scores), None)
        score = scores.get(name) if name is not None else None
        value = inspect_score_value(getattr(score, "value", score))
        episode = from_inspect_sample(sample)
        if task_prefix:
            episode = replace(episode, task_id=f"{task_prefix}/{episode.task_id}")
        yield replace(
            episode,
            success=None if value is None else value >= success_threshold,
            run=run,
            meta={
                **episode.meta,
                "epoch": getattr(sample, "epoch", None),
                "score": value,
                "scorer": name,
            },
        )


def _message_dict(message: Any) -> dict:
    """Best-effort dict view of a message object (Inspect/DeepEval carry dataclass-ish shapes)."""
    return {
        "role": getattr(message, "role", ""),
        "content": getattr(message, "content", ""),
        "tool_calls": getattr(message, "tool_calls", None),
    }


def from_deepeval_test_case(case: Any, *, task_id: str = "") -> Episode:
    """Adapt a DeepEval ``LLMTestCase``-shaped object into an :class:`Episode` (duck-typed).

    Reads ``.actual_output`` and ``.tools_called``. Note DeepEval phones home by default
    (Confident-AI telemetry) -- disable it before use if that matters to you; ``ek`` never
    enables it.
    """
    tools = getattr(case, "tools_called", None) or []
    steps = [
        Step(
            tool=getattr(t, "name", t if isinstance(t, str) else ""),
            args=dict(getattr(t, "input_parameters", None) or {}),
        )
        for t in tools
    ]
    return Episode(
        task_id=task_id,
        trajectory=Trajectory(steps=steps),
        output=getattr(case, "actual_output", None),
    )


def as_agent(fn: Callable) -> Callable:
    """Wrap a plain ``input -> answer`` function into the harness's ``TaskSpec -> Episode`` shape.

    Progressive disclosure: the trivial agent should not have to learn the Episode type.

    Example:
        >>> from ek.agents.base import TaskSpec
        >>> agent = as_agent(str.upper)
        >>> agent(TaskSpec("t1", input="hi")).output
        'HI'
    """

    def run(task: TaskSpec) -> Episode:
        return Episode(task_id=task.task_id, output=fn(task.input))

    run.__name__ = getattr(fn, "__name__", "agent")
    return run
