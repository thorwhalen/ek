"""The two top-level facades: :func:`score` (offline) and :func:`estimate_quality` (online).

Both operate on the same Layer-A object and follow progressive disclosure -- the
simple call Just Works, every strategy is replaceable by keyword:

- :func:`score` -- reference-based: compare one prediction to one gold reference,
  the metric chosen by output type (string -> CER, record -> field-F1) unless you
  name or pass one.
- :func:`evaluate` -- reference-based at corpus scale: aggregate many comparisons
  *correctly* (global error-rate accumulation, micro-F1), with optional per-slice
  cuts. This is what the OCR benchmark and the regression harness build on.
- :func:`estimate_quality` -- reference-free: gather signals -> calibrate ->
  validate -> decide, returning a :class:`~ek.base.QualityReport`. The heavy signal
  families (ROVER, conformal gates) are injected; this facade composes whatever you
  give it and ships sensible no-op defaults.

Example:
    >>> score("hello wrld", "hello world").metric
    'cer'
    >>> round(score("hello wrld", "hello world", metric="wer").value, 3)
    0.5
    >>> r = evaluate([("ct", "cat"), ("dg", "dog")], metric="cer")
    >>> r.n, round(r.aggregate, 3)
    (2, 0.333)
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Iterable, Optional, Union

from .base import (
    AnnotatedExtraction,
    Decision,
    FieldEstimate,
    GraphGrammar,
    Metric,
    QualityReport,
    Report,
    Score,
    Severity,
)
from .canonicalize import resolve_canonicalizer
from .metrics.fields import FieldMetric
from .metrics.graphs import TypedGraph, TypedGraphMetric
from .metrics.strings import StringMetric
from .registry import get


def _is_text_like(x: Any) -> bool:
    return isinstance(x, str) or hasattr(x, "text")


def _default_metric_name(pred: Any, gold: Any) -> str:
    if isinstance(pred, TypedGraph) and isinstance(gold, TypedGraph):
        return "graph"
    if _is_text_like(pred) and _is_text_like(gold):
        return "cer"
    if isinstance(pred, Mapping) and isinstance(gold, Mapping):
        return "fields"
    raise TypeError(
        f"No default metric for {type(pred).__name__} vs {type(gold).__name__}; "
        "pass metric=<name|callable> explicitly (e.g. metric='wer')."
    )


def _resolve_metric(
    metric: Union[None, str, Metric], pred: Any, gold: Any, canonicalizer, weights=None
) -> Metric:
    """Coerce ``metric`` to a callable, injecting canonicalizer/weights into built-ins."""
    if metric is not None and not isinstance(metric, str):
        return metric  # already a callable Metric
    name = metric or _default_metric_name(pred, gold)
    if name in ("cer", "wer"):
        return StringMetric(mode=name, canonicalizer=canonicalizer)
    if name == "fields":
        return FieldMetric(canonicalizer=canonicalizer)
    if name in ("graph", "typed_graph"):
        return TypedGraphMetric(weights=weights, canonicalizer=canonicalizer)
    return get("metrics", name)  # registered custom metric


def _metric_label(m: Any) -> str:
    return getattr(m, "name", getattr(m, "mode", getattr(m, "__name__", "")))


def _aggregate(metric: Any, scores: list) -> Optional[float]:
    if not scores:
        return None
    if hasattr(metric, "aggregate"):
        return metric.aggregate(scores)
    return sum(float(s) for s in scores) / len(scores)


def score(
    pred: Any,
    gold: Any,
    *,
    grammar: Optional[GraphGrammar] = None,
    metric: Union[None, str, Metric] = None,
    normalize: Any = None,
    weights: Any = None,
) -> Score:
    """Score one prediction against one gold reference (reference-based).

    Args:
        pred: The predicted output (string, record dict, or anything with ``.text``).
        gold: The gold reference, same shape as ``pred``.
        grammar: Optional Layer-A :class:`~ek.base.GraphGrammar` (carries cost weights).
        metric: A registered metric name (``"cer"``, ``"wer"``, ``"fields"``, ...), a
            callable :class:`~ek.base.Metric`, or ``None`` to dispatch by type.
        normalize: Optional canonicalizer (name, callable, step list, or
            :class:`~ek.canonicalize.Canonicalizer`) applied before comparison.
        weights: A :data:`~ek.base.CostWeight` for cost-weighted metrics (the
            typed-graph distance); overrides the schema's importance weights.

    Returns:
        A :class:`~ek.base.Score`.
    """
    canon = resolve_canonicalizer(normalize)
    m = _resolve_metric(metric, pred, gold, canon, weights)
    return m(pred, gold, grammar=grammar)


def evaluate(
    cases: Iterable,
    *,
    metric: Union[None, str, Metric] = None,
    grammar: Optional[GraphGrammar] = None,
    normalize: Any = None,
    weights: Any = None,
) -> Report:
    """Aggregate many comparisons into a :class:`~ek.base.Report` (corpus level).

    Args:
        cases: Iterable of ``(pred, gold)`` or ``(pred, gold, slice_label)`` tuples.
        metric: As in :func:`score` (resolved once from the first case's types).
        grammar: Optional Layer-A grammar passed to every comparison.
        normalize: Optional canonicalizer applied before every comparison.

    Returns:
        A Report whose ``aggregate`` is computed by the metric's own aggregator
        (e.g. globally accumulated CER/WER, micro-F1) -- never a naive mean.
    """
    canon = resolve_canonicalizer(normalize)
    cases = list(cases)
    if not cases:  # named as a run with cases would be, so that a gate compares them
        if metric is None:
            return Report(metric="", n=0)
        m = _resolve_metric(metric, None, None, canon, weights)
        return Report(metric=_metric_label(m), n=0)
    p0, g0 = cases[0][0], cases[0][1]
    m = _resolve_metric(metric, p0, g0, canon, weights)

    scores: list = []
    by_slice: dict = {}
    for case in cases:
        pred, gold = case[0], case[1]
        s = m(pred, gold, grammar=grammar)
        scores.append(s)
        if len(case) > 2 and case[2] is not None:
            by_slice.setdefault(case[2], []).append(s)

    return Report(
        metric=_metric_label(m),
        aggregate=_aggregate(m, scores),
        n=len(scores),
        scores=scores,
        per_slice={label: _aggregate(m, ss) for label, ss in by_slice.items()},
    )


def _accepts_group(fn: Any) -> bool:
    """Whether a calibrator/policy accepts a keyword-only ``group`` (Mondrian-aware)."""
    try:
        return "group" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _calibrate(calibrator, raw: Optional[float], group: Any):
    """Apply a calibrator (passing ``group`` to a Mondrian one), reporting if it ran.

    Capability is detected by signature inspection rather than catching ``TypeError``,
    so a genuine ``TypeError`` raised *inside* the calibrator is not silently masked.
    """
    if calibrator is None or raw is None:
        return raw, False
    if group is not None and _accepts_group(calibrator):
        return calibrator(raw, group=group), True
    return calibrator(raw), True


def _decide(policy, confidence: Optional[float], group: Any):
    """Apply a decision policy (passing ``group`` to a Mondrian one) -> a Decision."""
    if policy is None or confidence is None:
        return None
    if group is not None and _accepts_group(policy):
        return policy(confidence, group=group)
    return policy(confidence)


def _flag_if_check_failed(decision: Optional[Decision], findings: Iterable):
    """Turn ACCEPT into FLAG when a check failed: confidence never outranks a hard check."""
    if decision is Decision.ACCEPT and any(
        f.severity is Severity.FLAG for f in findings
    ):
        return Decision.FLAG
    return decision


def _run_signals(
    signals: Iterable,
    target: Any,
    raw_signals: dict,
    failures: list,
    *,
    spec: Any = None,
    reserved: Iterable[str] = (),
) -> None:
    """Call each injected signal; merge its output, *recording* any failure.

    A signal is called on ``target`` as given: a bare value, or the
    :class:`~ek.base.FieldEstimate`. One that says ``wants_value = True``, as ek's own
    do, always receives the value, and one that says ``wants_spec = True`` also the
    field's :class:`~ek.base.FieldSpec`, as ``spec=``.

    The score of a signal that wants the value is never replaced by another signal, nor
    replaces one: the later of two is recorded as ``<name>_2`` (``reserved`` holds names
    the caller fills in itself). Between other signals the last of a name counts. A
    signal replaces a score of its name that ``raw_signals`` came with (so that running
    again adds nothing), and warns when the two differ.

    A failing signal must not abort the pipeline (the others still run), but it is
    not swallowed silently: its name and error are appended to ``failures`` (surfaced
    in the report's provenance) and a warning is emitted.
    """
    value = target.value if isinstance(target, FieldEstimate) else target
    given = dict(raw_signals)
    taken = set(reserved)  # by any signal of this run, or by the caller
    kept: set = set()  # by a signal that wants the value
    for i, sig in enumerate(signals):
        name = _signal_name(sig, default=f"signal_{i}")
        wants_value = _asks(sig, "wants_value")
        try:
            arg = value if wants_value else target
            out = sig(arg, spec=spec) if _asks(sig, "wants_spec") else sig(arg)
            out = dict(out) if isinstance(out, Mapping) else {name: float(out)}
            avoid = taken if wants_value else kept
            out = {
                _unused_name(key, avoid | (out.keys() - {key})): score
                for key, score in out.items()
            }
        except Exception as exc:  # keep the pipeline alive, but leave a trace
            failures.append({"signal": name, "error": repr(exc)})
            warnings.warn(
                f"estimate_quality: signal {name!r} failed: {exc!r}", stacklevel=2
            )
            continue
        raw_signals.update(out)
        taken.update(out)
        if wants_value:
            kept.update(out)
        came_with = given.get(name)
        if name in out and came_with is not None and came_with == came_with:  # no nan
            if came_with != out[name]:
                warnings.warn(
                    f"estimate_quality: signal {name!r} gave {out[name]} and replaces "
                    f"the {came_with} the estimate came with. Give one of them another "
                    "name to keep both.",
                    stacklevel=2,
                )


def _own_attribute(signal: Any, attribute: str) -> Any:
    """``attribute`` as set for the ``__call__`` that ``signal`` has, else ``None``.

    A subclass that writes its own ``__call__`` does not inherit what its base class
    says of the call it replaced, and a proxy does not pass it on.
    """
    if attribute in getattr(signal, "__dict__", {}):
        return signal.__dict__[attribute]
    for cls in type(signal).__mro__:
        if attribute in vars(cls):
            return getattr(signal, attribute)
        if "__call__" in vars(cls):
            return None
    return None


def _asks(signal: Any, flag: str) -> bool:
    """Whether ``signal`` sets ``flag`` (``wants_value``, ``wants_spec``)."""
    return _own_attribute(signal, flag) is True


#: The names of ek's own signals.
_EK_SIGNAL_NAMES = ("verifier", "logprob", "intrinsic", "agreement", "uqlm_consistency")


def _signal_name(signal: Any, *, default: str) -> Any:
    """The name a signal's score is recorded under.

    A custom signal derived from one of ek's own (its ``__call__`` replaced, or behind a
    proxy) is not named after it.
    """
    name = getattr(signal, "name", getattr(signal, "__name__", default))
    derived = getattr(signal, "wants_value", False) is True
    if derived and not _asks(signal, "wants_value") and name in _EK_SIGNAL_NAMES:
        return _own_attribute(signal, "name") or default
    return name


def _unused_name(name: str, taken: set) -> str:
    """``name``, or ``name_2``, ``name_3``, ... when it is already taken."""
    candidate, n = name, 1
    while candidate in taken:
        n += 1
        candidate = f"{name}_{n}"
    return candidate


def _run_validators(
    validators: Iterable, value: Any, spec: Any, findings: list, failures: list
) -> None:
    """Run each validator on ``value``, recording (not swallowing) any that errors.

    A throwing validator (e.g. a bad regex) is isolated like a failing signal -- the
    others still run, and the failure is surfaced in provenance + a warning -- so one
    misbehaving check cannot take down the whole estimate.
    """
    for i, v in enumerate(validators):
        name = getattr(v, "__name__", f"validator_{i}")
        try:
            findings.extend(v(value, spec=spec))
        except Exception as exc:
            failures.append({"validator": name, "error": repr(exc)})
            warnings.warn(
                f"estimate_quality: validator {name!r} failed: {exc!r}", stacklevel=2
            )


def _base_confidence(estimate: Any, raw_signals: dict) -> Optional[float]:
    """A field's pre-calibration confidence: its own, else the mean of raw signals."""
    base = getattr(estimate, "confidence", None)
    if base is None and raw_signals:
        base = sum(raw_signals.values()) / len(raw_signals)
    return base


def _resolve_calibrator(calibrator):
    """Normalize ``calibrator``: a ``Mapping[str, Calibrator]`` becomes a
    :class:`~ek.qe.calibrate.SignalFamilyCalibrator` (per-signal-family mode)."""
    if isinstance(calibrator, Mapping) and not callable(calibrator):
        from .qe.calibrate import SignalFamilyCalibrator

        return SignalFamilyCalibrator(calibrators=dict(calibrator))
    return calibrator


def _is_family_calibrator(calibrator) -> bool:
    from .qe.calibrate import SignalFamilyCalibrator

    return isinstance(calibrator, SignalFamilyCalibrator)


def _calibrated_confidence(
    calibrator, estimate: Any, raw_signals: dict, group: Any, *, gating: bool = False
):
    """``(calibrated, did_calibrate, per_family)`` for one field.

    With a single calibrator, the field's own confidence (else the mean of its raw
    signals) is calibrated, as before, and ``per_family`` is ``None``. With a
    :class:`~ek.qe.calibrate.SignalFamilyCalibrator`, each raw signal is calibrated by
    its own family's calibrator (a field's own ``confidence`` is one more family,
    named ``"confidence"``) and the results are fused by its ``fuse``.

    ``gating`` means a policy will read the result without ``assume_calibrated``:
    a value fused from two or more families with no learned ``fusion`` calibrator
    is then refused, because a mean of calibrated probabilities is not itself
    calibrated (Hard Rule 1).
    """
    if not _is_family_calibrator(calibrator):
        calibrated, did = _calibrate(
            calibrator, _base_confidence(estimate, raw_signals), group
        )
        return calibrated, did, None
    families = dict(raw_signals)
    own = getattr(estimate, "confidence", None)
    if own is not None:
        families["confidence"] = own
    if not families:
        return None, False, None
    per_family = calibrator.calibrate_signals(families, group=group)
    if gating and len(per_family) > 1 and calibrator.fusion is None:
        raise ValueError(
            "estimate_quality: refusing to gate a confidence fused from "
            f"{sorted(per_family)} with no fusion calibrator -- a combination of "
            "calibrated probabilities is not itself calibrated (Hard Rule 1). Fit the "
            "SignalFamilyCalibrator on labelled rows (it learns one), set its "
            "`fusion`, or pass assume_calibrated=True."
        )
    # An unfused combination of 2+ families is not a calibrated probability, so
    # provenance must not say "calibrated" about it.
    fused_calibrated = len(per_family) == 1 or calibrator.fusion is not None
    return calibrator.fuse(per_family), fused_calibrated, per_family


def _agreement_score(hypotheses: list, **rover_kwargs) -> float:
    """Mean ROVER agreement over a list of hypotheses (the AgreementSignal score)."""
    from .qe.rover import AgreementSignal

    return AgreementSignal(**rover_kwargs)(hypotheses)


def _flat_validators(validators) -> list:
    """All validators as a flat list (flattening a per-field Mapping if given)."""
    if isinstance(validators, Mapping):
        return [v for vs in validators.values() for v in vs]
    return list(validators)


def _field_validators(validators, path) -> list:
    """Validators to run on one field: global (``"*"``) plus those scoped to its
    node type or field name, when ``validators`` is a per-field :class:`Mapping`."""
    if not isinstance(validators, Mapping):
        return list(validators)
    out = list(validators.get("*", ()))
    out += list(validators.get(path.node_type, ()))
    if path.field is not None:
        out += list(validators.get(path.field, ()))
    return out


def estimate_quality(
    extraction: Any,
    *,
    sources: Iterable = (),
    signals: Iterable = (),
    calibrator=None,
    validators: Iterable = (),
    policy=None,
    agreement: bool = True,
    assume_calibrated: bool = False,
) -> QualityReport:
    """Estimate the quality of an extraction with no gold reference.

    Composes the strict ``signal -> calibrate -> validate -> decide`` pipeline
    (``misc/docs/ek_03``) over a single value, a :class:`~ek.base.FieldEstimate`, or a
    whole :class:`~ek.base.AnnotatedExtraction` (scored per field, with per-field
    specs feeding the validators and the node type as the Mondrian group key). The
    simple call ``estimate_quality(value)`` Just Works; every stage is injectable.

    Args:
        extraction: A raw value, a :class:`~ek.base.FieldEstimate`, or an
            :class:`~ek.base.AnnotatedExtraction`.
        sources: Additional hypotheses of the *same* content (strings or
            ``OcrResult``-shaped objects) to fuse with ROVER -- their mean agreement
            becomes a ``raw_signals["agreement"]`` entry (the flagship online signal).
        signals: Explicit :class:`~ek.base.Signal` callables ``target -> float |
            Mapping`` producing further raw signals, recorded under the signal's
            ``name``. The target is the bare value, or the
            :class:`~ek.base.FieldEstimate` when there is one; a signal with an
            attribute ``wants_value = True``, as ek's own have, always receives the
            value.
        calibrator: A :class:`~ek.base.Calibrator` mapping raw score -> probability,
            applied to the field's confidence (else the mean of its raw signals).
            When the signals are *heterogeneous* (e.g. an LLM-judge score next to a
            logprob), pass a ``Mapping[str, Calibrator]`` keyed by signal name (a
            ``"*"`` entry is the fallback) or a
            :class:`~ek.qe.calibrate.SignalFamilyCalibrator`: each signal family is
            then calibrated on its own and the calibrated probabilities are fused by
            its ``combine`` rule (mean by default) followed by its learned
            ``fusion`` calibrator. A field's own ``confidence`` is the
            ``"confidence"`` family. The per-family values are reported in
            ``provenance["calibrated_signals"]``.
            **Calibration is non-optional before gating** (Hard Rule 1): passing a
            ``policy`` with no calibrator and ``assume_calibrated`` false **raises** --
            a raw, uncalibrated score must never reach a DecisionPolicy.
        validators: :class:`~ek.base.Validator` callables yielding findings. A flat
            iterable runs on every field (use spec-driven validators like
            :func:`~ek.qe.verifiers.schema_validator`). For per-field scoping pass a
            ``Mapping`` keyed by field name or node type (``"*"`` runs on all).
        policy: A :class:`~ek.base.DecisionPolicy` producing accept/flag/block from
            the *calibrated* confidence. A failed check (a FLAG finding) turns accept
            into flag, however high the confidence.
        agreement: Auto-run ROVER over ``sources`` when any are given (default true).
        assume_calibrated: Treat the incoming confidence as already calibrated
            (silences the uncalibrated-gating warning). With a per-family
            calibrator it also waives the check that a value fused from two or more
            families went through a learned ``fusion`` calibrator.
    """
    if policy is not None and calibrator is None and not assume_calibrated:
        raise ValueError(
            "estimate_quality: refusing to gate uncalibrated signals (Hard Rule 1 -- "
            "a raw score must be calibrated before a DecisionPolicy reads it). Fit and "
            "pass a Calibrator, or pass assume_calibrated=True if the input confidence "
            "is already calibrated."
        )

    calibrator = _resolve_calibrator(calibrator)
    sources = list(sources)
    signals = list(signals)
    # A bare callable in `sources` is almost certainly a Signal passed to the wrong
    # slot; a legitimate hypothesis is a str or OcrResult-shaped object (which may
    # itself be callable), so exempt those.
    if any(
        callable(s) and not (isinstance(s, str) or hasattr(s, "text")) for s in sources
    ):
        raise TypeError(
            "estimate_quality: `sources` are alternative hypotheses "
            "(strings/OcrResult-shaped objects) to fuse with ROVER, not signal "
            "callables. Pass Signal callables via `signals=` instead."
        )

    if isinstance(extraction, AnnotatedExtraction):
        return _estimate_annotated(
            extraction,
            sources=sources,
            signals=signals,
            calibrator=calibrator,
            validators=validators,
            policy=policy,
            agreement=agreement,
            assume_calibrated=assume_calibrated,
        )

    value = extraction.value if isinstance(extraction, FieldEstimate) else extraction
    raw_signals = dict(getattr(extraction, "raw_signals", {}) or {})
    failures: list = []
    fuse_sources = bool(agreement and sources)
    _run_signals(
        signals,
        extraction,
        raw_signals,
        failures,
        reserved=("agreement",) if fuse_sources else (),
    )
    if fuse_sources:
        # The value plus the alternative hypotheses are the engines ROVER fuses.
        raw_signals["agreement"] = _agreement_score([value, *sources])

    findings = list(getattr(extraction, "findings", ()) or ())
    _run_validators(_flat_validators(validators), value, None, findings, failures)

    calibrated, did_calibrate, per_family = _calibrated_confidence(
        calibrator,
        extraction,
        raw_signals,
        None,
        gating=policy is not None and not assume_calibrated,
    )
    decision = _flag_if_check_failed(_decide(policy, calibrated, None), findings)

    provenance = {"n_signals": len(raw_signals), "calibrated": did_calibrate}
    if per_family is not None:
        provenance["calibrated_signals"] = per_family
    if failures:
        provenance["failures"] = failures
    return QualityReport(
        calibrated_confidence=calibrated,
        decision=decision,
        findings=tuple(findings),
        raw_signals=raw_signals,
        provenance=provenance,
    )


# Decision severity ordering for summarizing a whole extraction (worst wins).
_DECISION_RANK = {Decision.ACCEPT: 0, Decision.FLAG: 1, Decision.BLOCK: 2}


def _estimate_annotated(
    extraction: AnnotatedExtraction,
    *,
    sources: list,
    signals: list,
    calibrator,
    validators: Iterable,
    policy,
    agreement: bool,
    assume_calibrated: bool = False,
) -> QualityReport:
    """Score each field of an :class:`~ek.base.AnnotatedExtraction` and summarize."""
    grammar = extraction.grammar
    per_field: dict = {}
    all_findings: list = []
    confidences: list = []
    failures: list = []
    any_calibrated = False
    calibrated_signals: dict = {}
    worst: Optional[Decision] = None

    # At the extraction level there is no single primary text, so the provided
    # sources are themselves the alternative hypotheses to fuse (needs >= 2).
    extraction_agreement = (
        _agreement_score(list(sources)) if (agreement and len(sources) >= 2) else None
    )

    for path, fe in extraction.estimates.items():
        spec = _field_spec(grammar, path)
        raw_signals = dict(fe.raw_signals or {})
        _run_signals(
            signals,
            fe,
            raw_signals,
            failures,
            spec=spec,
            reserved=() if extraction_agreement is None else ("agreement",),
        )
        if extraction_agreement is not None:
            raw_signals.setdefault("agreement", extraction_agreement)

        findings = list(fe.findings or ())
        _run_validators(
            _field_validators(validators, path), fe.value, spec, findings, failures
        )

        group = path.node_type
        calibrated, did_calibrate, per_family = _calibrated_confidence(
            calibrator,
            fe,
            raw_signals,
            group,
            gating=policy is not None and not assume_calibrated,
        )
        if per_family is not None:
            calibrated_signals[path] = per_family
        any_calibrated = any_calibrated or did_calibrate
        decision = _flag_if_check_failed(
            _decide(policy, calibrated, group), findings
        )

        # Build a fresh FieldEstimate rather than mutate the input, so re-running
        # estimate_quality on the same extraction is idempotent (no accumulation).
        per_field[path] = replace(
            fe,
            raw_signals=raw_signals,
            confidence=calibrated,
            findings=tuple(findings),
            decision=decision,
        )

        all_findings.extend(findings)
        if calibrated is not None:
            confidences.append(calibrated)
        if decision is not None and (
            worst is None or _DECISION_RANK[decision] > _DECISION_RANK[worst]
        ):
            worst = decision

    provenance = {"n_fields": len(per_field), "calibrated": any_calibrated}
    if calibrated_signals:
        provenance["calibrated_signals"] = calibrated_signals
    if failures:
        provenance["failures"] = failures
    return QualityReport(
        calibrated_confidence=min(confidences) if confidences else None,
        decision=worst,
        findings=tuple(all_findings),
        raw_signals={"agreement": extraction_agreement}
        if extraction_agreement is not None
        else {},
        provenance=provenance,
        per_field=per_field,
    )


def _field_spec(grammar: GraphGrammar, path):
    """The :class:`~ek.base.FieldSpec` a NodePath addresses, or ``None``."""
    if path.field is None:
        return None
    nt = grammar.node_types.get(path.node_type)
    if nt is None:
        return None
    return nt.fields.get(path.field)
