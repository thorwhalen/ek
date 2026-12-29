"""The offline gate looks at every slice of its baseline, and knows metric variants apart."""

import enum

import pytest

from ek.base import Report
from ek.facade import evaluate
from ek.harness import regression_gate, save_baseline
from ek.metrics.spans import MatchScheme, SpanF1Metric
from ek.metrics.tables import GritsMetric, TedsMetric


def _report(per_slice, *, aggregate=0.1, metric="cer"):
    return Report(metric=metric, aggregate=aggregate, n=1, per_slice=per_slice)


def _gate(current, baseline, tmp_path, *, stored=True, **kwargs):
    record = save_baseline(baseline, "v1", rootdir=str(tmp_path))
    return regression_gate(
        current, "v1" if stored else record, rootdir=str(tmp_path), **kwargs
    )


class _Year(enum.IntEnum):
    LAST = 2023


class _Kind(str, enum.Enum):
    SCAN = "scan"


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("label", [2024, 1.5, True, _Year.LAST, _Kind.SCAN, (1, "a")])
def test_a_slice_label_that_is_not_text_is_gated(label, stored, tmp_path):
    gate = _gate(_report({label: 0.9}), _report({label: 0.1}), tmp_path, stored=stored)
    assert not gate
    assert gate.regressions == {label: {"current": 0.9, "baseline": 0.1}}
    assert _gate(_report({label: 0.1}), _report({label: 0.1}), tmp_path, stored=stored)


def test_a_baseline_given_as_a_dict_may_keep_its_own_labels():
    baseline = {"metric": "cer", "aggregate": 0.1, "per_slice": {2024: 0.1}}
    assert not regression_gate(_report({2024: 0.9}), baseline)
    assert not regression_gate(_report({"2024": 0.9}), baseline)


def test_a_slice_the_new_run_did_not_measure_is_a_regression(tmp_path):
    gate = _gate(_report({"easy": 0.1}), _report({"easy": 0.1, "hard": 0.2}), tmp_path)
    assert not gate
    assert gate.regressions == {"hard": {"current": None, "baseline": 0.2}}


def test_a_new_slice_is_not_a_regression(tmp_path):
    assert _gate(_report({"easy": 0.1, "new": 0.9}), _report({"easy": 0.1}), tmp_path)


@pytest.mark.parametrize("unknown", [None, float("nan")])
def test_a_slice_without_a_baseline_score_is_not_required(unknown, tmp_path):
    assert _gate(_report({}), _report({"empty": unknown}), tmp_path)


@pytest.mark.parametrize(
    "metric, name",
    [
        ("cer", "cer"),
        ("grits", "grits_con"),
        ("span_f1.strict", "span_f1[strict]"),
        (GritsMetric(structure_only=True), "grits_top"),
        (None, "cer"),
    ],
)
def test_an_empty_run_does_not_pass(metric, name, tmp_path):
    empty = evaluate([], metric=metric)
    gate = _gate(empty, _report({}, metric=name), tmp_path)
    assert not gate
    assert gate.regressions == {"__aggregate__": {"current": None, "baseline": 0.1}}


@pytest.mark.parametrize(
    "scores", [{"aggregate": 0.9}, {"per_slice": {"a": 0.9}}, {"n": 3}]
)
def test_a_report_without_a_metric_name_is_not_compared(scores, tmp_path):
    with pytest.raises(ValueError, match="baseline metric 'cer'"):
        _gate(Report(metric="", **scores), _report({"a": 0.1}), tmp_path)


def test_a_numpy_label_is_the_plain_one(tmp_path):
    np = pytest.importorskip("numpy")
    baseline = _report({np.True_: 0.1, np.int64(2024): 0.1})
    assert _gate(_report({True: 0.1, 2024: 0.1}), baseline, tmp_path)


def test_two_labels_with_the_same_stored_text_are_refused(tmp_path):
    with pytest.raises(ValueError, match="2024"):
        save_baseline(_report({2024: 0.1, "2024": 0.9}), "v1", rootdir=str(tmp_path))


VARIANTS = [
    (SpanF1Metric(MatchScheme.STRICT), SpanF1Metric(MatchScheme.PARTIAL)),
    (
        SpanF1Metric(MatchScheme.SEQEVAL_STRICT),
        SpanF1Metric(MatchScheme.SEQEVAL_STRICT, tagging_scheme="IOBES"),
    ),
    (TedsMetric(), TedsMetric(structure_only=True)),
    (GritsMetric(), GritsMetric(structure_only=True)),
]


@pytest.mark.parametrize("one, other", VARIANTS)
def test_two_variants_of_a_metric_have_two_names(one, other):
    assert one.name != other.name


def test_the_report_of_a_variant_is_not_gated_against_another(tmp_path):
    table = [["a", "b"]]
    content = evaluate([(table, table)], metric="grits_con")
    topology = evaluate([(table, table)], metric="grits_top")
    assert (content.metric, topology.metric) == ("grits_con", "grits_top")
    assert content.scores[0].metric == content.metric
    with pytest.raises(ValueError, match="grits_con"):
        _gate(topology, content, tmp_path)
    assert _gate(content, content, tmp_path)


def test_a_score_keeps_the_name_of_its_variant():
    pytest.importorskip("nervaluate")
    metric = SpanF1Metric(MatchScheme.PARTIAL)
    assert metric([], []).metric == metric.name == "span_f1[partial]"
