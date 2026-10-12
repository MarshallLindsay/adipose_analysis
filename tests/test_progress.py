import json
import os

import pytest

from gui.clicks import record_click
from gui.progress import (
    forward_progress,
    load_progress,
    new_progress,
    progress_path,
    reconcile_progress,
    resume_chunk_index,
    save_progress,
)


def _chunk(index, row=0, column=None, division="stride"):
    if column is None:
        column = index
    return {
        "index": index,
        "row": row,
        "column": column,
        "division": division,
        "roi": {"x": index, "y": row, "width": 10, "height": 10},
    }


def _chunks():
    return [_chunk(index) for index in range(5)]


def _click(index):
    return record_click(_chunk(index), 1, 2)


def test_progress_round_trip_through_json(tmp_path):
    source = os.path.join(tmp_path, "0806_CD14.czi")
    path = progress_path(tmp_path)
    document = new_progress(source, _chunk(3, row=1, column=4))
    save_progress(path, document)

    loaded = load_progress(path, source)
    assert loaded["source"] == os.path.abspath(source)
    assert loaded["chunk_index"] == 3
    assert loaded["row"] == 1
    assert loaded["column"] == 4
    assert loaded["division"] == "stride"
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["chunk_index"] == 3


def test_load_progress_is_missing_when_the_file_is_absent(tmp_path):
    source = os.path.join(tmp_path, "slide.czi")
    assert load_progress(progress_path(tmp_path), source) is None


def test_load_progress_rejects_a_file_that_is_not_progress(tmp_path):
    path = progress_path(tmp_path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"chunk_index": 1}, handle)

    with pytest.raises(ValueError):
        load_progress(path, os.path.join(tmp_path, "slide.czi"))


def test_resume_uses_a_click_further_along_than_the_saved_tile():
    progress = new_progress("/slide.czi", _chunk(1))
    clicks = {"clicks": [_click(1), _click(4)]}

    assert resume_chunk_index(_chunks(), clicks, progress) == 4


def test_resume_keeps_saved_progress_when_every_click_is_earlier():
    progress = new_progress("/slide.czi", _chunk(4))
    clicks = {"clicks": [_click(1), _click(2)]}

    assert resume_chunk_index(_chunks(), clicks, progress) == 4


def test_resume_uses_the_furthest_click_when_progress_was_not_saved():
    clicks = {"clicks": [_click(1), _click(4), _click(2)]}

    assert resume_chunk_index(_chunks(), clicks, None) == 4


def test_a_click_further_than_saved_progress_advances_it():
    progress = new_progress("/slide.czi", _chunk(1))
    updated = forward_progress(
        _chunks(),
        {"clicks": [_click(1)]},
        progress,
        _chunk(4),
        "/slide.czi",
    )

    assert updated["chunk_index"] == 4
    assert resume_chunk_index(_chunks(), {"clicks": [_click(1), _click(4)]}, updated) == 4


def test_a_click_before_the_current_progress_does_not_move_it():
    saved = new_progress("/slide.czi", _chunk(4))
    assert forward_progress(_chunks(), {"clicks": []}, saved, _chunk(1), "/slide.czi") is None

    furthest = {"clicks": [_click(4)]}
    assert forward_progress(_chunks(), furthest, None, _chunk(2), "/slide.czi") is None


def test_resume_skips_a_click_whose_tile_is_not_in_the_plan():
    other = _click(4)
    other["division"] = "tile"
    clicks = {"clicks": [_click(2), other]}

    assert resume_chunk_index(_chunks(), clicks, None) == 2


def test_resume_returns_none_when_the_file_has_no_place_to_start():
    assert resume_chunk_index(_chunks(), {"clicks": []}, None) is None


def test_the_first_click_is_stored_when_the_file_has_no_progress():
    updated = forward_progress(_chunks(), {"clicks": []}, None, _chunk(2), "/slide.czi")

    assert updated["chunk_index"] == 2
    assert updated["division"] == "stride"


def test_resume_falls_back_to_the_latest_click_when_the_saved_tile_is_gone():
    progress = new_progress("/slide.czi", _chunk(9, row=3, column=3))
    clicks = {"clicks": [_click(2)]}

    assert resume_chunk_index(_chunks(), clicks, progress) == 2


def test_resume_finds_a_saved_tile_whose_index_moved():
    progress = new_progress("/slide.czi", _chunk(4, row=2, column=3))
    chunks = [_chunk(0, row=2, column=3), _chunk(1)]

    assert resume_chunk_index(chunks, {"clicks": []}, progress) == 0


def test_clearing_the_furthest_tile_moves_progress_back_to_the_remaining_click():
    chunks = _chunks()
    progress = new_progress("/slide.czi", chunks[4])
    clicks = {"clicks": [_click(1)]}

    updated = reconcile_progress(chunks, clicks, progress, "/slide.czi", cleared_indexes=4)

    assert updated["chunk_index"] == 1
    assert resume_chunk_index(chunks, clicks, updated) == 1


def test_clearing_an_earlier_tile_keeps_a_later_saved_place():
    chunks = _chunks()
    progress = new_progress("/slide.czi", chunks[4])
    clicks = {"clicks": [_click(1)]}

    assert reconcile_progress(chunks, clicks, progress, "/slide.czi", cleared_indexes=1) is progress


def test_clearing_the_file_drops_the_saved_place():
    chunks = _chunks()
    progress = new_progress("/slide.czi", chunks[4])

    assert reconcile_progress(chunks, {"clicks": []}, progress, "/slide.czi", None) is None


def test_clearing_the_last_point_on_the_leading_tile_drops_progress_when_nothing_remains():
    chunks = _chunks()
    progress = new_progress("/slide.czi", chunks[2])

    assert reconcile_progress(chunks, {"clicks": []}, progress, "/slide.czi", 2) is None


def test_clearing_a_block_keeps_a_saved_place_outside_that_block():
    chunks = _chunks()
    progress = new_progress("/slide.czi", chunks[4])
    clicks = {"clicks": [_click(1)]}

    assert reconcile_progress(chunks, clicks, progress, "/slide.czi", {0, 1, 2}) is progress


def test_clearing_a_block_moves_progress_when_the_saved_place_is_inside_it():
    chunks = _chunks()
    progress = new_progress("/slide.czi", chunks[2])
    clicks = {"clicks": [_click(4)]}

    updated = reconcile_progress(chunks, clicks, progress, "/slide.czi", {0, 1, 2})

    assert updated["chunk_index"] == 4
    assert resume_chunk_index(chunks, clicks, updated) == 4
