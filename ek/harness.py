"""The offline evaluation harness: run a predictor over gold, gate regressions.

Reference-based benchmarking (Need #1) is only useful if it is *repeatable* and
*regression-safe*: a "better" system must not silently get worse on some slice. The
harness adds that discipline on top of :func:`ek.score`/:func:`ek.evaluate`:

- :func:`evaluate_store` -- run any ``input -> prediction`` predictor over a gold
  store (a dict or a ``ek`` gold store), scored per slice (grouped by each record's
  slice label), with results persisted. (The OCR benchmark in :mod:`ek.ocr` is the
  OCR-specific specialization of this.)
- :func:`save_baseline` / :func:`regression_gate` -- freeze a baseline and fail when
  a later run regresses beyond a tolerance, **per slice**, not just on the aggregate.
  This is the golden-set CI gate.
- :func:`cohen_kappa` / :func:`percent_agreement` / :func:`krippendorff_alpha` --
  inter-annotator agreement (IAA), to know the ceiling of your gold standard before
  trusting any model score (all pure-Python, no optional dependency).

See ``misc/docs/ek_02`` for the harness design (canonicalizer versioning, slicing,
IAA conventions, golden-set CI).
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .facade import evaluate
from .stores import json_store

# Last-resort fallback only: metrics whose Score.value is an ERROR/distance.
# The authoritative source is each Score's detail['higher_is_better'].
_LOWER_IS_BETTER = {"cer", "wer", "graph", "typed_graph"}


def _higher_is_better(metric: str) -> bool:
    return metric not in _LOWER_IS_BETTER


def _direction_from_report(report: Any, metric: str) -> bool:
    """Resolve higher-is-better from the report's own Scores (authoritative; every
    metric stamps ``detail['higher_is_better']``), falling back to the metric-name set
    only when no Score carries the flag -- so custom/unlisted metrics gate correctly."""
    for s in getattr(report, "scores", None) or ():
        flag = (getattr(s, "detail", None) or {}).get("higher_is_better")
        if flag is not None:
            return bool(flag)
    return _higher_is_better(metric)


# ---------------------------------------------------------------------------
# Run a predictor over a gold store
# ---------------------------------------------------------------------------


def evaluate_store(
    predict: Callable[[Any], Any],
    gold: Mapping,
    *,
    metric: Optional[str] = None,
    grammar: Any = None,
    normalize: Any = None,
    weights: Any = None,
    input_key: str = "input",
    reference_key: str = "reference",
    slice_key: str = "slice",
    persist: bool = False,
    run_id: Optional[str] = None,
    rootdir: Optional[str] = None,
):
    """Run ``predict`` over a gold store and score it per slice.

    Args:
        predict: ``input -> prediction`` callable (the system under test).
        gold: Mapping ``key -> {input, reference, [slice], ...}`` (a dict or a
            ``ek`` gold store).
        metric: Metric name/callable (defaults to type-dispatch on the first case).
        grammar/normalize/weights: forwarded to scoring.
        input_key/reference_key/slice_key: field names within each gold record.
        persist/run_id/rootdir: persist the run to the ``results``/``runs`` stores.

    Returns:
        A :class:`~ek.base.Report`; ``detail['per_item']`` maps each key to its
        prediction, reference, slice, and score.
    """
    items = list(gold.items()) if isinstance(gold, Mapping) else list(gold)
    cases = []
    per_item: dict = {}
    for key, rec in items:
        prediction = predict(rec[input_key])
        reference = rec[reference_key]
        slice_label = rec.get(slice_key)
        cases.append((prediction, reference, slice_label))
        per_item[key] = {
            "prediction": prediction,
            "reference": reference,
            "slice": slice_label,
        }

    report = evaluate(
        cases, metric=metric, grammar=grammar, normalize=normalize, weights=weights
    )
    for key, sc in zip(per_item, report.scores):
        per_item[key]["score"] = sc.value
    report.detail["per_item"] = per_item

    if persist:
        if run_id is None:
            from datetime import datetime, timezone

            run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S")
        summary = {
            "metric": report.metric,
            "aggregate": report.aggregate,
            "n": report.n,
            "per_slice": report.per_slice,
        }
        json_store("results", rootdir=rootdir)[run_id] = {
            **summary,
            "per_item": per_item,
        }
        json_store("runs", rootdir=rootdir)[run_id] = summary
    return report


# ---------------------------------------------------------------------------
# Baselines + regression gate
# ---------------------------------------------------------------------------


def _slice_key(label: Any) -> str:
    """The text a slice label has in a stored baseline (JSON keys are text).

    >>> _slice_key("easy"), _slice_key(2024), _slice_key(True)
    ('easy', '2024', 'true')
    """
    if isinstance(label, str):
        return str.__str__(label)  # a str Enum counts as its value, as in JSON
    if type(label).__module__ == "numpy" and type(label).__name__ in ("bool", "bool_"):
        label = bool(label)  # numpy's own is no bool, and prints as "True"
    if label is None or isinstance(label, (bool, int, float)):
        return json.dumps(label)
    return str(label)


def _by_slice_key(per_slice: Mapping) -> dict:
    """``{slice key: (label, score)}``; two labels that share a key are refused."""
    out: dict = {}
    for label, value in per_slice.items():
        key = _slice_key(label)
        if key in out:
            raise ValueError(
                f"slice labels {out[key][0]!r} and {label!r} are both stored as "
                f"{key!r}, so a baseline cannot tell them apart; rename one."
            )
        out[key] = (label, value)
    return out


def save_baseline(report, name: str, *, rootdir: Optional[str] = None) -> dict:
    """Freeze a report's aggregate + per-slice scores as a named baseline.

    Slice labels are stored as text (``2024`` as ``"2024"``); :func:`regression_gate`
    compares them that way.
    """
    record = {
        "metric": report.metric,
        "aggregate": report.aggregate,
        "per_slice": {
            key: value for key, (_, value) in _by_slice_key(report.per_slice).items()
        },
        "n": report.n,
    }
    json_store("baselines", rootdir=rootdir)[name] = record
    return record


def load_baseline(name: str, *, rootdir: Optional[str] = None) -> Optional[dict]:
    """Load a named baseline (or ``None`` if it does not exist)."""
    store = json_store("baselines", rootdir=rootdir)
    return store[name] if name in store else None


@dataclass
class GateResult:
    """Outcome of a :func:`regression_gate` check."""

    passed: bool
    metric: str
    higher_is_better: bool
    tolerance: float
    aggregate_current: Optional[float] = None
    aggregate_baseline: Optional[float] = None
    regressions: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed


def _is_regression(
    current: float, baseline: float, *, higher_is_better: bool, tol: float
) -> bool:
    if baseline is None:
        return False
    if current is None or math.isnan(current):
        # an unknown score is not known to be as good as before
        return not math.isnan(baseline)
    return (
        (baseline - current) > tol if higher_is_better else (current - baseline) > tol
    )


def regression_gate(
    report,
    baseline: Any,
    *,
    tolerance: float = 0.0,
    higher_is_better: Optional[bool] = None,
    rootdir: Optional[str] = None,
) -> GateResult:
    """Fail if ``report`` regresses beyond ``tolerance`` vs a baseline, per slice.

    Args:
        report: The current :class:`~ek.base.Report`.
        baseline: A baseline name (loaded from the ``baselines`` store) or a baseline
            dict from :func:`save_baseline`.
        tolerance: Allowed drift before a change counts as a regression.
        higher_is_better: Override metric-direction inference (CER/WER/graph are
            lower-is-better; F1/similarity are higher-is-better).
        rootdir: data root (when ``baseline`` is a name).

    Returns:
        A :class:`GateResult` (falsy if any regression was found). Where the baseline has
        a number, a current score that is ``nan`` or absent counts as a regression: a slice
        the new run did not measure is listed with ``"current": None``. To gate on fewer
        slices on purpose, save a baseline of those slices.
    """
    base = (
        load_baseline(baseline, rootdir=rootdir)
        if isinstance(baseline, str)
        else baseline
    )
    metric = report.metric
    hib = (
        _direction_from_report(report, metric)
        if higher_is_better is None
        else higher_is_better
    )
    if base is None:
        # No baseline yet: nothing to regress against -> pass (first run).
        return GateResult(
            passed=True,
            metric=metric,
            higher_is_better=hib,
            tolerance=tolerance,
            aggregate_current=report.aggregate,
        )

    base_metric = base.get("metric") if isinstance(base, dict) else None
    # A run without cases has no name when its metric goes by the type of the cases.
    no_run = not (metric or report.n or report.per_slice) and report.aggregate is None
    if base_metric and base_metric != metric and not no_run:
        raise ValueError(
            f"baseline metric {base_metric!r} != report metric {metric!r}; refusing "
            "to compare incomparable scores (re-baseline against the new metric)."
        )

    regressions: dict = {}
    if _is_regression(
        report.aggregate, base.get("aggregate"), higher_is_better=hib, tol=tolerance
    ):
        regressions["__aggregate__"] = {
            "current": report.aggregate,
            "baseline": base.get("aggregate"),
        }
    current_slices = _by_slice_key(report.per_slice)
    for key, (base_label, base_score) in _by_slice_key(
        base.get("per_slice") or {}
    ).items():
        label, cur = current_slices.get(key, (base_label, None))
        if _is_regression(cur, base_score, higher_is_better=hib, tol=tolerance):
            regressions[label] = {"current": cur, "baseline": base_score}

    return GateResult(
        passed=not regressions,
        metric=metric,
        higher_is_better=hib,
        tolerance=tolerance,
        aggregate_current=report.aggregate,
        aggregate_baseline=base.get("aggregate"),
        regressions=regressions,
    )


# ---------------------------------------------------------------------------
# Inter-annotator agreement (gold-standard ceiling)
# ---------------------------------------------------------------------------


def percent_agreement(rater_a: Sequence, rater_b: Sequence) -> float:
    """Raw fraction of items two raters labelled identically."""
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must label the same number of items")
    if not rater_a:
        return 1.0
    return sum(1 for x, y in zip(rater_a, rater_b) if x == y) / len(rater_a)


def cohen_kappa(rater_a: Sequence, rater_b: Sequence) -> float:
    """Cohen's kappa for two raters on nominal labels (chance-corrected agreement).

    Use only for exactly two raters, nominal labels, complete data; prefer
    :func:`krippendorff_alpha` for the general case (missing data, any measurement
    level).
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must label the same number of items")
    n = len(rater_a)
    if n == 0:
        return 1.0
    labels = set(rater_a) | set(rater_b)
    p_observed = sum(1 for x, y in zip(rater_a, rater_b) if x == y) / n
    p_expected = sum(
        (rater_a.count(label) / n) * (rater_b.count(label) / n) for label in labels
    )
    if p_expected == 1.0:
        return 1.0
    return (p_observed - p_expected) / (1.0 - p_expected)


def _is_missing(x: Any) -> bool:
    """Whether a cell is unlabelled: ``None`` or a ``NaN`` of any numeric type.

    The rule of ``lacing.quality`` (which ek adapts), so the two never disagree about
    which cells count: a NaN is the only value unequal to itself, which also catches
    numpy's ``float32`` and ``float16`` NaN (not ``float`` instances).

    >>> _is_missing(None), _is_missing(float("nan")), _is_missing(0), _is_missing("a")
    (True, True, False, False)
    """
    return x is None or (isinstance(x, numbers.Number) and x != x)


def krippendorff_alpha(
    reliability_data: Sequence[Sequence], *, level: str = "nominal"
) -> float:
    """Krippendorff's alpha -- the general inter-annotator agreement coefficient.

    An adapter over :func:`lacing.quality.krippendorff_alpha`, the fleet's one
    implementation (lacing#115): any number of raters, any measurement ``level``
    (``"nominal"``, ``"ordinal"``, ``"interval"``, ``"ratio"``), and missing data (use
    ``None`` or ``float('nan')`` for an unlabelled cell). ``reliability_data`` is one row
    per rater, one column per item; rows may differ in length (a short row has no rating
    for the missing columns). Alpha is ``1.0`` for perfect agreement, ``0.0`` at chance,
    and negative for systematic disagreement.

    ek's own edge convention: where no item has two ratings (no raters, one rater,
    everything unlabelled) there is nothing to disagree about and the result is ``1.0``,
    where lacing raises ``ValueError``.

    Example:
        >>> data = [[1, 1, 1, 1], [1, 1, 1, 1]]   # two raters, perfect agreement
        >>> krippendorff_alpha(data)
        1.0
    """
    from lacing.quality import krippendorff_alpha as lacing_alpha

    raters = [list(row) for row in reliability_data]
    n_units = max((len(r) for r in raters), default=0)
    raters = [
        r + [None] * (n_units - len(r)) for r in raters
    ]  # lacing wants rectangles
    pairable = any(
        sum(not _is_missing(r[u]) for r in raters) >= 2 for u in range(n_units)
    )
    if not pairable:
        return 1.0
    return lacing_alpha(raters, distance=level)
