"""WER counts words, whatever whitespace stands between them."""

import pytest

from ek.metrics import strings


def _detail(gold, pred, mode="wer"):
    return strings.StringMetric(mode)(pred, gold).detail


@pytest.mark.parametrize("backend", ["jiwer", "rapidfuzz", "python"])
@pytest.mark.parametrize(
    "gold, pred, edits",
    [
        ("a b\nc d", "a b c d", 0),
        ("a b c d", "a\tb\r\nc  d\n", 0),
        ("a b\nc d", "a b\nx d", 1),
        ("a\nb", "", 2),
        ("a\u00a0b", "a b", 0),
    ],
)
def test_the_kind_of_whitespace_is_no_edit(monkeypatch, backend, gold, pred, edits):
    if backend == "jiwer":
        pytest.importorskip("jiwer")
    if backend == "rapidfuzz":
        distance = pytest.importorskip("rapidfuzz.distance").Levenshtein
        monkeypatch.setattr(strings, "_RFLev", distance, raising=False)
    monkeypatch.setattr(strings, "_BACKEND", backend)
    detail = _detail(gold, pred)
    assert detail["edits"] == edits and detail["ref_len"] == len(gold.split())


def test_the_breakdown_adds_up_to_the_length():
    pytest.importorskip("jiwer")
    detail = _detail("the cat\nsat down", "the cat sat\nup")
    assert (detail["hits"], detail["substitutions"]) == (3, 1)
    assert detail["hits"] + detail["substitutions"] + detail["deletions"] == 4


def test_a_line_break_is_still_a_character():
    assert _detail("a\nb", "a b", mode="cer")["edits"] == 1
