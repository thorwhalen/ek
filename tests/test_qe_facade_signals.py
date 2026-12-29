"""The shipped signals and record checks, run where they belong: inside estimate_quality()."""

import functools
import math
from collections.abc import Mapping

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

    agreement.wants_value = True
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


def test_a_custom_signal_receives_the_estimate_unless_it_asks_for_the_value():
    def half(estimate):
        return estimate.confidence / 2

    def length(value):
        return len(value) / 10

    length.wants_value = True
    fe = FieldEstimate("abc", confidence=0.8)
    report = estimate_quality(fe, signals=[half, length])
    assert report.raw_signals == {"half": 0.4, "length": 0.3}


def test_a_spec_the_caller_bound_is_not_replaced():
    strict = FieldSpec("amount", "number", domain=(0, 10))
    signal = functools.partial(VerifierSignal([schema_validator]), spec=strict)
    signal.name, signal.wants_value = "strict", True
    path, extraction = _extraction("99", name="amount", type="number", domain=(0, 100))
    report = estimate_quality(extraction, signals=[signal])
    assert report.per_field[path].raw_signals == {"strict": 0.0}


def test_a_subclass_names_its_own_signal():
    class Weakest(LogprobSignal):
        name = "weakest"

    report = estimate_quality(LOGPS, signals=[Weakest(aggregator="min")])
    assert report.raw_signals == {"weakest": pytest.approx(0.5)}


class _OwnCall(VerifierSignal):
    def __call__(self, estimate):
        return 0.0 if estimate.value == "79927398710" else 1.0


class _Proxy:
    def __init__(self, signal):
        self.signal = signal

    def __getattr__(self, attribute):
        return getattr(self.signal, attribute)

    def __call__(self, estimate):
        return 0.0 if estimate.value == "79927398710" else 1.0


@pytest.mark.parametrize("signal", [_OwnCall([]), _Proxy(VerifierSignal([]))])
def test_a_signal_with_its_own_call_does_not_inherit_the_flags(signal):
    report = estimate_quality(FieldEstimate("79927398710"), signals=[signal, signal])
    assert report.raw_signals == {"signal_0": 0.0, "signal_1": 0.0}


class _Named(VerifierSignal):
    name = "mine"


class _NamedOwnCall(_Named):
    __call__ = _OwnCall.__call__


@pytest.mark.parametrize("signal", [_NamedOwnCall([]), _Proxy(_Named([]))])
def test_a_name_that_is_not_eks_is_inherited(signal):
    report = estimate_quality(FieldEstimate("79927398710"), signals=[signal])
    assert report.raw_signals == {"mine": 0.0}


def test_every_score_of_a_mapping_is_kept():
    def several(estimate):
        return {"verifier": 0.7, "verifier_2": 0.3}

    signals = [VerifierSignal([checksum_validator("luhn")]), several]
    report = estimate_quality(FieldEstimate("79927398710"), signals=signals)
    assert report.raw_signals == {"verifier": 0.0, "verifier_2": 0.3, "verifier_3": 0.7}


def _verifier_function(estimate):
    return 1.0


_verifier_function.name = "verifier"


@pytest.mark.parametrize("other", [_verifier_function, lambda e: {"verifier": 1.0}])
@pytest.mark.parametrize("custom_first", [True, False])
def test_a_custom_score_does_not_hide_that_of_a_shipped_signal(other, custom_first):
    signals = [VerifierSignal([checksum_validator("luhn")]), other]
    signals = signals[::-1] if custom_first else signals
    report = estimate_quality(FieldEstimate("79927398710"), signals=signals)
    assert sorted(report.raw_signals) == ["verifier", "verifier_2"]
    assert sorted(report.raw_signals.values()) == [0.0, 1.0]


def test_a_mapping_that_cannot_be_read_is_a_recorded_failure():
    class Broken(Mapping):
        def __len__(self):
            return 1

        def __iter__(self):
            return iter("a")

        def __getitem__(self, key):
            raise RuntimeError("no score")

    with pytest.warns(UserWarning, match="no score"):
        report = estimate_quality("x", signals=[lambda value: Broken()])
    assert report.provenance["failures"]


def test_a_token_of_probability_zero_is_evidence():
    report = estimate_quality(FieldEstimate([-math.inf]), signals=[LogprobSignal()])
    assert report.raw_signals["logprob"] < 1e-6


def test_custom_signals_of_one_name_keep_the_last_as_before():
    signals = [lambda estimate: 0.9, lambda estimate: 0.3]
    report = estimate_quality(FieldEstimate("x"), signals=signals)
    assert report.raw_signals == {"<lambda>": 0.3}


def test_the_wrapped_judges_ask_for_the_value():
    from ek.agents.wrappers import RagasSignal, UqlmConsistencySignal

    assert RagasSignal.wants_value and UqlmConsistencySignal.wants_value


def test_replacing_a_score_the_estimate_came_with_is_said():
    fe = FieldEstimate(VALID_CARD, raw_signals={"verifier": 0.0})
    signals = [VerifierSignal([checksum_validator("luhn")])]
    with pytest.warns(UserWarning, match="replaces the 0.0"):
        report = estimate_quality(fe, signals=signals)
    assert report.raw_signals == {"verifier": 1.0}
    assert "failures" not in report.provenance


def test_a_fields_own_agreement_does_not_hide_that_of_the_sources():
    path, extraction = _extraction(["x y", "x y"])
    report = estimate_quality(
        extraction, sources=["a b", "c d"], signals=[AgreementSignal()]
    )
    raw = report.per_field[path].raw_signals
    assert raw["agreement_2"] == 1.0 and raw["agreement"] == 0.5


NO_EVIDENCE = [
    (signal, value)
    for signal in (LogprobSignal(), IntrinsicConfidenceSignal())
    for value in ("42", b"42", bytearray(b"42"), ["42", "17"], [120, 45], [], {})
    + ([math.inf], [math.nan], [None, None])
] + [(AgreementSignal(), value) for value in ("7", "", {"a": 1}, ["x"], [])]
NO_EVIDENCE.append((VerifierSignal([checksum_validator("luhn")]), None))


@pytest.mark.parametrize("signal, value", NO_EVIDENCE)
def test_a_signal_does_not_score_what_is_no_evidence_for_it(signal, value):
    # The digits of "42" say nothing about "42".
    with pytest.raises((TypeError, ValueError)):
        signal(value)
    with pytest.warns(UserWarning, match=type(signal).__name__):
        report = estimate_quality(FieldEstimate(value=value), signals=[signal])
    assert report.raw_signals == {}
    assert report.provenance["failures"][0]["signal"] == signal.name


def test_probabilities_are_not_taken_for_log_probabilities():
    with pytest.raises(ValueError, match=r"\[-inf, 0\]"):
        LogprobSignal()([0.9, 0.2])
    assert LogprobSignal()([1e-9, -0.0]) == 1.0  # rounding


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
