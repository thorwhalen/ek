"""An engine's list of text lines is not a table; a grid of plain cells still is."""

import pytest

from ek import has_table_structure, table_from_ocr

BOX = [[0, 0], [9, 0], [9, 5], [0, 5]]


class _Result:
    markdown = meta = None

    def __init__(self, raw):
        self.raw = raw


class _Array:
    """Stands for a numpy array: sized, and not a Sequence."""

    def __len__(self):
        return 4


@pytest.mark.parametrize(
    "raw",
    [
        [(BOX, "Total", 0.98), (BOX, "12.50", 0.91)],
        [[BOX, "Total", 0.98]],
        [[BOX, ("Total", 0.98)]],
        [(_Array(), "Total", 0.98)],
        [({"x": 0}, "Total")],
        {"cells": [(BOX, "Total", 0.98)]},
        {"tables": [(BOX, "Total", 0.98)]},
    ],
)
def test_text_line_records_are_not_a_table(raw):
    assert not has_table_structure(_Result(raw))


@pytest.mark.parametrize(
    "raw, texts",
    [
        ([["a", None, "b"], [1, 2.5, "c"]], [["a", "b"], ["1", "2.5", "c"]]),
        ([[], ["a"]], [[], ["a"]]),
        ({"tables": [[["a"]], [["b"]]]}, [["a"]]),
        ({"tables": [[["a"]], [[["x", "y"]], ["z"]]]}, [["a"]]),
        ({"tables": [[[["x", "y"]], ["z"]], [["a"]]]}, [["a"]]),
        ([["a", "b"], ["1", []]], [["a", "b"], ["1", "[]"]]),
    ],
)
def test_a_grid_of_plain_cells_is_still_a_table(raw, texts):
    table = table_from_ocr(_Result(raw))
    assert [[cell.text for cell in row] for row in table.rows] == texts
