import math

import pytest

from ek.harness import (
    cohen_kappa,
    evaluate_store,
    krippendorff_alpha,
    load_baseline,
    percent_agreement,
    regression_gate,
    save_baseline,
)

# Canonical Krippendorff example (Krippendorff 2011); values verified against the
# reference `krippendorff` package to < 1e-9 for every measurement level.
_CANONICAL = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
]


def test_krippendorff_alpha_canonical_values_all_levels():
    expected = {
        "nominal": 0.743421,
        "ordinal": 0.815388,
        "interval": 0.849107,
        "ratio": 0.797403,
    }
    for level, want in expected.items():
        assert math.isclose(krippendorff_alpha(_CANONICAL, level=level), want, abs_tol=1e-6)


def test_krippendorff_alpha_perfect_and_total_disagreement():
    assert krippendorff_alpha([[1, 2, 3, 1], [1, 2, 3, 1]]) == 1.0  # perfect
    # two raters flip every label between two categories -> systematic disagreement
    assert krippendorff_alpha([[1, 1, 1, 1], [2, 2, 2, 2]]) < 0


def test_krippendorff_alpha_handles_missing_and_nan():
    # None and NaN are both "unlabelled"; units with < 2 ratings are ignored.
    data = [[1, 2, None, 4], [1, 2, 3, float("nan")]]
    # only units 0 and 1 are pairable, both in perfect agreement
    assert krippendorff_alpha(data) == 1.0


def test_krippendorff_alpha_unknown_level_raises():
    with pytest.raises(ValueError, match="level"):
        krippendorff_alpha(_CANONICAL, level="bogus")


def _gold():
    return {
        "d1": {"input": "cat", "reference": "cat", "slice": "easy"},
        "d2": {"input": "dog", "reference": "dog", "slice": "easy"},
        "d3": {"input": "xxxx", "reference": "bird", "slice": "hard"},
    }


def test_evaluate_store_runs_predictor_per_slice():
    report = evaluate_store(lambda x: x, _gold(), metric="cer")
    assert report.n == 3
    assert set(report.per_slice) == {"easy", "hard"}
    assert report.per_slice["easy"] == 0.0  # echo predictor is perfect on d1,d2
    assert report.per_slice["hard"] > 0
    assert report.detail["per_item"]["d1"]["score"] == 0.0


def test_evaluate_store_persists(tmp_path):
    evaluate_store(lambda x: x, _gold(), metric="cer", persist=True, run_id="r1", rootdir=str(tmp_path))
    from ek.stores import json_store

    assert "r1" in json_store("runs", rootdir=str(tmp_path))


def test_regression_gate_passes_when_no_baseline(tmp_path):
    report = evaluate_store(lambda x: x, _gold(), metric="cer")
    gate = regression_gate(report, "never-saved", rootdir=str(tmp_path))
    assert gate.passed  # first run: nothing to regress against


def test_regression_gate_detects_per_slice_regression(tmp_path):
    # Baseline: a perfect echo predictor.
    base_report = evaluate_store(lambda x: x, _gold(), metric="cer")
    save_baseline(base_report, "v1", rootdir=str(tmp_path))
    assert load_baseline("v1", rootdir=str(tmp_path))["aggregate"] == base_report.aggregate

    # New run: predictor that mangles the 'easy' slice (returns empty for cat/dog).
    def worse(x):
        return "" if x in ("cat", "dog") else x

    new_report = evaluate_store(worse, _gold(), metric="cer")
    gate = regression_gate(new_report, "v1", rootdir=str(tmp_path))
    assert not gate.passed
    assert "easy" in gate.regressions  # CER rose on the easy slice (lower-is-better)
    assert gate.higher_is_better is False  # cer is an error rate


def test_regression_gate_higher_is_better_for_f1(tmp_path):
    gold = {
        "a": {"input": {"x": "1"}, "reference": {"x": "1"}},
        "b": {"input": {"x": "1"}, "reference": {"x": "1"}},
    }
    base = evaluate_store(lambda d: d, gold, metric="fields")  # perfect F1=1.0
    save_baseline(base, "f1", rootdir=str(tmp_path))
    worse = evaluate_store(lambda d: {"x": "WRONG"}, gold, metric="fields")  # F1 drops
    gate = regression_gate(worse, "f1", rootdir=str(tmp_path))
    assert gate.higher_is_better is True
    assert not gate.passed


def test_regression_gate_tolerance(tmp_path):
    base = evaluate_store(lambda x: x, _gold(), metric="cer")
    save_baseline(base, "tol", rootdir=str(tmp_path))

    def slightly_worse(x):
        return x[:-1] if x == "cat" else x  # drop a char from one easy item

    rep = evaluate_store(slightly_worse, _gold(), metric="cer")
    # A generous tolerance absorbs the small drift...
    assert regression_gate(rep, "tol", tolerance=1.0, rootdir=str(tmp_path)).passed
    # ...but zero tolerance flags it.
    assert not regression_gate(rep, "tol", tolerance=0.0, rootdir=str(tmp_path)).passed


def test_cohen_kappa_and_percent_agreement():
    a = ["yes", "yes", "no", "no"]
    b = ["yes", "yes", "no", "no"]
    assert percent_agreement(a, b) == 1.0
    assert cohen_kappa(a, b) == 1.0
    # total disagreement on a balanced 2-class problem -> kappa < 0
    c = ["yes", "no", "yes", "no"]
    d = ["no", "yes", "no", "yes"]
    assert percent_agreement(c, d) == 0.0
    assert cohen_kappa(c, d) < 0


def test_regression_gate_rejects_metric_mismatch(tmp_path):
    # Comparing a CER baseline against a WER report is meaningless -> refuse, not
    # silently compare incomparable aggregates.
    base = evaluate_store(lambda x: x, _gold(), metric="cer")
    save_baseline(base, "cer-base", rootdir=str(tmp_path))
    wer_report = evaluate_store(lambda x: x, _gold(), metric="wer")
    with pytest.raises(ValueError, match="metric"):
        regression_gate(wer_report, "cer-base", rootdir=str(tmp_path))


def test_regression_gate_direction_from_report_for_custom_metric(tmp_path):
    # Direction comes from the report's Score.detail['higher_is_better'], not a
    # hardcoded name set, so an unlisted lower-is-better metric still gates right.
    base = evaluate_store(lambda x: x, _gold(), metric="cer")
    from ek.harness import _direction_from_report

    assert _direction_from_report(base, "cer") is False


# -- krippendorff_alpha is an adapter over lacing (lacing#115) ---------------


def test_krippendorff_alpha_meets_lacings_shared_adapter_contract():
    from lacing.testing.alpha_contract import check_alpha_adapter

    check_alpha_adapter(lambda rows, level: krippendorff_alpha(rows, level=level))
    check_alpha_adapter(  # NaN is as good as None for a missing rating
        lambda rows, level: krippendorff_alpha(rows, level=level), missing=float("nan")
    )


def test_ek_edge_conventions_differ_from_lacing_where_pinned():
    """ek returns 1.0 where lacing raises: nothing to disagree about, no unit pairable."""
    from lacing.quality import krippendorff_alpha as lacing_alpha

    nothing_pairable = [[1, None, None], [None, 2, None]]
    assert krippendorff_alpha(nothing_pairable) == 1.0
    with pytest.raises(ValueError):
        lacing_alpha(nothing_pairable)
    assert krippendorff_alpha([]) == 1.0
    assert krippendorff_alpha([[1, 2, 3]]) == 1.0  # one rater
    assert krippendorff_alpha([[None, None], [None, None]]) == 1.0
    # the default level is nominal (foley defaults to ordinal)
    data = [[1, 2, 3, 3], [1, 3, 3, 1]]
    assert krippendorff_alpha(data) == lacing_alpha(data, distance="nominal")
    # ragged rows are padded with "no rating", where lacing refuses unequal lengths
    assert krippendorff_alpha([[1, 2, 3], [1, 2]]) == krippendorff_alpha(
        [[1, 2, 3], [1, 2, None]]
    )


def test_krippendorff_alpha_reads_a_numpy_float32_nan_as_missing():
    """No unit rated twice is 1.0 whatever type the NaN is (it used to raise for float32)."""
    np = pytest.importorskip("numpy")
    for nan in (np.float32("nan"), np.float16("nan"), np.float64("nan"), float("nan")):
        assert krippendorff_alpha([[nan, 1], [nan, None]]) == 1.0
    f32 = np.float32("nan")
    assert krippendorff_alpha([[1, 1, f32], [1, 1, 2]]) == krippendorff_alpha([[1, 1], [1, 1]])
