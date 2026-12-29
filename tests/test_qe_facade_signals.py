"""The shipped signals and record checks, run where they belong: inside estimate_quality()."""

import math

import pytest

from ek.base import (
    AnnotatedExtraction,
    Decision,
    FieldEstimate,
    FieldSpec,
    GraphGrammar,
    NodePath,
    NodeType,
)
from ek.facade import estimate_quality
from ek.qe.decide import CostSensitiveGate
from ek.qe.rover import AgreementSignal
from ek.qe.signals import IntrinsicConfidenceSignal, LogprobSignal
from ek.qe.verifiers import VerifierSignal, checksum_validator, schema_validator
from ek.validate import cross_field_validator, ordering_validator, validation_pipeline

VALID_CARD, INVALID_CARD = "79927398713", "79927398710"
LOGPS = [math.log(0.9), math.log(0.5)]
IDENTITY = lambda p: p  # noqa: E731  (an already-fit calibrator)


class _Ocr:
    """An OcrResult-shaped value."""

    def __init__(self, *confidences):
        self.text = "a b"
        self.blocks = [type("B", (), {"confidence": c})() for c in confidences]


def _extraction(value, *, name="card", **spec):
    grammar = GraphGrammar(
        node_types={"rec": NodeType("rec", fields={name: FieldSpec(name, **spec)})}
    )
    path = NodePath("r1", "rec", name)
    return path, AnnotatedExtraction(
        grammar=grammar, estimates={path: FieldEstimate(value=value, confidence=0.99)}
    )


SIGNAL_CASES = [
    (VerifierSignal([checksum_validator("luhn")]), VALID_CARD, "verifier", 1.0),
    (VerifierSignal([checksum_validator("luhn")]), INVALID_CARD, "verifier", 0.0),
    (LogprobSignal(aggregator="min"), LOGPS, "logprob", 0.5),
    (IntrinsicConfidenceSignal(), _Ocr(0.9, 0.3), "intrinsic", 0.3),
    (AgreementSignal(), ["the cat", "the cat"], "agreement", 1.0),
]


@pytest.mark.parametrize("signal, value, name, expected", SIGNAL_CASES)
def test_a_shipped_signal_scores_the_value_in_every_input_shape(
    signal, value, name, expected
):
    path, extraction = _extraction(value)
    bare = estimate_quality(value, signals=[signal])
    wrapped = estimate_quality(FieldEstimate(value=value), signals=[signal])
    annotated = estimate_quality(extraction, signals=[signal]).per_field[path]
    for raw in (bare.raw_signals, wrapped.raw_signals, annotated.raw_signals):
        assert raw == {name: pytest.approx(expected)}


def test_per_family_calibrator_finds_a_shipped_signal_by_its_name():
    fe = FieldEstimate(value=VALID_CARD)
    report = estimate_quality(
        fe,
        signals=[VerifierSignal([checksum_validator("luhn")])],
        calibrator={"verifier": lambda raw: 0.9 * raw},
    )
    assert report.calibrated_confidence == pytest.approx(0.9)


def test_the_verifier_signal_checks_against_the_fields_spec():
    path, extraction = _extraction("9999", name="amount", type="number", domain=(0, 10))
    report = estimate_quality(extraction, signals=[VerifierSignal([schema_validator])])
    assert report.per_field[path].raw_signals == {"verifier": 0.0}


def test_two_signals_of_one_name_both_keep_their_score():
    signals = [LogprobSignal(aggregator="min"), LogprobSignal(aggregator="mean")]
    report = estimate_quality(LOGPS, signals=signals)
    assert report.raw_signals == {
        "logprob": pytest.approx(0.5),
        "logprob_2": pytest.approx(0.7),
    }


def test_an_agreement_signal_does_not_displace_the_agreement_of_the_sources():
    def agreement(_value):
        return 0.25

    report = estimate_quality("the cat", sources=["the cat"], signals=[agreement])
    assert report.raw_signals == {"agreement": 1.0, "agreement_2": 0.25}


def test_running_again_replaces_a_signal_instead_of_adding_one():
    signals = [VerifierSignal([checksum_validator("luhn")])]
    path, extraction = _extraction(VALID_CARD)
    once = estimate_quality(extraction, signals=signals)
    again = estimate_quality(
        AnnotatedExtraction(extraction.grammar, once.per_field), signals=signals
    )
    assert again.per_field[path].raw_signals == {"verifier": 1.0}


def test_a_signal_can_ask_for_the_whole_estimate():
    class Upstream:
        name, cost_tier, wants_estimate = "upstream", 2, True

        def __call__(self, estimate):
            return estimate.confidence / 2

    report = estimate_quality(FieldEstimate("x", confidence=0.8), signals=[Upstream()])
    assert report.raw_signals == {"upstream": 0.4}


@pytest.mark.parametrize("signal", [LogprobSignal(), IntrinsicConfidenceSignal()])
def test_a_signal_over_numbers_refuses_text(signal):
    # The digits of "42" are not evidence about "42".
    with pytest.raises(TypeError, match="not text"):
        signal("42")
    with pytest.warns(UserWarning, match="not text"):
        report = estimate_quality(FieldEstimate(value="42"), signals=[signal])
    assert report.raw_signals == {}
    assert report.provenance["failures"][0]["signal"] == signal.name


@pytest.mark.parametrize("as_estimate", [False, True])
def test_a_failed_check_flags_a_single_value(as_estimate):
    def decide(value):
        target = FieldEstimate(value=value, confidence=0.99) if as_estimate else value
        return estimate_quality(
            target,
            signals=[] if as_estimate else [lambda _v: 0.99],
            calibrator=IDENTITY,
            validators=[checksum_validator("luhn")],
            policy=CostSensitiveGate(rho=2.0),
        ).decision

    assert decide(VALID_CARD) is Decision.ACCEPT
    assert decide(INVALID_CARD) is Decision.FLAG


def test_a_failed_check_leaves_a_block_alone():
    report = estimate_quality(
        FieldEstimate(value=INVALID_CARD, confidence=0.01),
        calibrator=IDENTITY,
        validators=[checksum_validator("luhn")],
        policy=CostSensitiveGate(rho=2.0, block_threshold=0.1),
    )
    assert report.decision is Decision.BLOCK


RECORD_CHECKS = [
    ordering_validator(["start", "end"]),
    cross_field_validator(lambda r: r["start"] <= r["end"], message="start after end"),
]


@pytest.mark.parametrize("check", RECORD_CHECKS)
def test_a_record_check_works_as_a_layer_and_in_the_facade(check):
    good, bad = {"start": 1, "end": 2}, {"start": 2, "end": 1}
    pipeline = validation_pipeline(check)
    assert pipeline(good).clean and pipeline(bad).flagged
    for record, n_findings in ((good, 0), (bad, 1)):
        report = estimate_quality(record, validators=[check])
        assert len(report.findings) == n_findings
        assert "failures" not in report.provenance
