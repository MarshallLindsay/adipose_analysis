import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from gui.tile_errors import (
    load_tile_errors,
    new_tile_errors,
    record_tile_error,
    save_tile_errors,
    tile_errors_path,
)
from gui.window import MainWindow


def _chunk(index=3, row=1, column=4, division="stride"):
    return {
        "index": index,
        "row": row,
        "column": column,
        "division": division,
        "roi": {"x": -194416, "y": 18357, "width": 1440, "height": 1080},
    }


def test_record_tile_error_names_the_tile_and_the_failure():
    document = new_tile_errors("/slides/0806_CD14.czi")

    entry = record_tile_error(document, _chunk(), RuntimeError("broken subblock"))

    assert entry == {
        "chunk_index": 3,
        "row": 1,
        "column": 4,
        "division": "stride",
        "roi": {"x": -194416, "y": 18357, "width": 1440, "height": 1080},
        "error": "RuntimeError: broken subblock",
    }
    assert document["errors"] == [entry]


def test_record_tile_error_replaces_the_same_tile_and_keeps_other_tiles():
    document = new_tile_errors("/slide.czi")
    record_tile_error(document, _chunk(), RuntimeError("first"))
    record_tile_error(document, _chunk(index=5, row=2, column=1), ValueError("other"))

    record_tile_error(document, _chunk(), RuntimeError("again"))

    assert [item["chunk_index"] for item in document["errors"]] == [3, 5]
    assert document["errors"][0]["error"] == "RuntimeError: again"
    assert document["errors"][1]["error"] == "ValueError: other"


def test_tile_errors_round_trip_through_json(tmp_path):
    source = os.path.join(tmp_path, "0806_CD14.czi")
    path = tile_errors_path(tmp_path)
    document = new_tile_errors(source)
    record_tile_error(document, _chunk(), RuntimeError("broken subblock"))
    save_tile_errors(path, document)

    loaded = load_tile_errors(path, source)
    assert loaded["source"] == os.path.abspath(source)
    assert loaded["errors"] == document["errors"]
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["errors"][0]["column"] == 4


def test_load_tile_errors_is_empty_when_the_file_is_missing(tmp_path):
    source = os.path.join(tmp_path, "slide.czi")
    document = load_tile_errors(tile_errors_path(tmp_path), source)
    assert document == {"source": os.path.abspath(source), "errors": []}


def test_load_tile_errors_rejects_a_file_that_is_not_a_tile_error_document(tmp_path):
    path = tile_errors_path(tmp_path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"source": "slide.czi"}, handle)

    with pytest.raises(ValueError):
        load_tile_errors(path, os.path.join(tmp_path, "slide.czi"))


def _tissue():
    image = np.zeros((4, 4), dtype=np.uint8)
    image[0, 0] = 1
    return image


def _line_chunks(columns):
    return [
        {
            "index": column,
            "row": 0,
            "column": column,
            "division": "stride",
            "roi": {"x": column * 10, "y": 0, "width": 10, "height": 10},
        }
        for column in range(columns)
    ]


def _window(tmp_path, read, columns=4):
    QApplication.instance() or QApplication([])
    window = MainWindow(results_dir=str(tmp_path))
    source = os.path.join(tmp_path, "slide.czi")
    window._output_dir = str(tmp_path)
    window._chunks = _line_chunks(columns)
    window._tile_errors = new_tile_errors(source)
    window._clicks = {"source": source, "clicks": []}
    window._czidoc = object()
    window._pixel_type = None
    window._region_points = [
        {"image_x": 0, "image_y": 0},
        {"image_x": columns * 10, "image_y": 0},
        {"image_x": columns * 5, "image_y": 10},
    ]
    window._read_chunk = read
    return window


def test_navigation_keeps_a_block_when_one_cell_is_corrupt(tmp_path):
    def read(index):
        if index == 1:
            raise RuntimeError("corrupt tile")
        return _tissue()

    window = _window(tmp_path, read)
    assert window._advance(-1, 1) is True

    assert window._chunk_index == 0
    assert window._error_count.text() == "Errors: 1"
    document = load_tile_errors(tile_errors_path(tmp_path), os.path.join(tmp_path, "slide.czi"))
    assert document["errors"][0]["chunk_index"] == 1
    assert document["errors"][0]["row"] == 0
    assert document["errors"][0]["column"] == 1
    assert document["errors"][0]["error"] == "RuntimeError: corrupt tile"

    assert window._advance(0, -1) is False
    assert window._chunk_index == 0
    assert window._error_count.text() == "Errors: 1"
    assert len(load_tile_errors(tile_errors_path(tmp_path), "slide.czi")["errors"]) == 1


def test_a_block_whose_cells_all_fail_is_skipped(tmp_path):
    def read(index):
        if index < 3:
            raise RuntimeError("corrupt tile")
        return _tissue()

    window = _window(tmp_path, read)
    assert window._advance(-1, 1) is True

    assert window._chunk_index == 3
    document = load_tile_errors(tile_errors_path(tmp_path), "slide.czi")
    assert [item["chunk_index"] for item in document["errors"]] == [0, 1, 2]
    assert document["errors"][0]["error"] == "RuntimeError: corrupt tile"


def test_a_saved_block_that_fails_to_load_is_skipped_in_both_directions(tmp_path):
    def read(index):
        if 3 <= index <= 5:
            raise RuntimeError("corrupt tile")
        if index >= 6:
            return np.zeros((4, 4), dtype=np.uint8)
        return _tissue()

    window = _window(tmp_path, read, columns=9)
    assert window._show_saved_tile(4) is True
    assert window._chunk_index == 0
    document = load_tile_errors(tile_errors_path(tmp_path), "slide.czi")
    assert [item["chunk_index"] for item in document["errors"]] == [3, 4, 5]
    assert window._error_count.text() == "Errors: 3"


def test_a_block_that_cannot_be_shown_is_skipped(tmp_path):
    window = _window(tmp_path, lambda _index: _tissue())

    def show(members, _pasted):
        anchor = min(int(chunk["index"]) for chunk in members)
        if anchor == 0:
            raise ValueError("cannot display")
        window._chunk_index = anchor

    window._show_block = show
    assert window._advance(-1, 1) is True
    assert window._chunk_index == 3
    assert window._error_count.text() == "Errors: 1"
    document = load_tile_errors(tile_errors_path(tmp_path), "slide.czi")
    assert document["errors"][0]["error"] == "ValueError: cannot display"
