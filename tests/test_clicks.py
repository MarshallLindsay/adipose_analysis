import json
import os

import pytest

from gui.clicks import (
    clear_chunk_clicks,
    clear_file_clicks,
    clicks_for_chunk,
    clicks_path,
    index_of_click_at,
    load_clicks,
    new_clicks,
    record_click,
    save_clicks,
)


def _chunk(x=-194416, y=18357, width=1440, height=1080, division="stride"):
    return {
        "index": 3,
        "row": 0,
        "column": 3,
        "division": division,
        "roi": {"x": x, "y": y, "width": width, "height": height},
    }


def test_record_click_places_the_pixel_on_the_layer0_canvas():
    record = record_click(_chunk(), 120.2, 40.8)

    assert record == {
        "chunk_index": 3,
        "row": 0,
        "column": 3,
        "division": "stride",
        "roi": {"x": -194416, "y": 18357, "width": 1440, "height": 1080},
        "chunk_x": 120,
        "chunk_y": 40,
        "image_x": -194296,
        "image_y": 18397,
    }


def test_record_click_accepts_the_first_and_last_pixel():
    chunk = _chunk()
    assert record_click(chunk, 0, 0)["chunk_x"] == 0
    assert record_click(chunk, 1439.9, 1079.9)["chunk_y"] == 1079


def test_record_click_rejects_points_outside_the_image():
    chunk = _chunk()
    assert record_click(chunk, -0.1, 10) is None
    assert record_click(chunk, 10, -1) is None
    assert record_click(chunk, 1440, 10) is None
    assert record_click(chunk, 10, 1080) is None
    assert record_click(chunk, float("nan"), 10) is None


def test_clicks_round_trip_through_json(tmp_path):
    source = os.path.join(tmp_path, "0806_CD14.czi")
    path = clicks_path(tmp_path)
    document = new_clicks(source)
    document["clicks"].append(record_click(_chunk(), 120, 40))
    save_clicks(path, document)

    loaded = load_clicks(path, source)
    assert loaded["source"] == os.path.abspath(source)
    assert loaded["clicks"] == document["clicks"]
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["clicks"][0]["image_x"] == -194296


def test_load_clicks_is_empty_when_the_file_is_missing(tmp_path):
    source = os.path.join(tmp_path, "slide.czi")
    document = load_clicks(clicks_path(tmp_path), source)
    assert document == {"source": os.path.abspath(source), "clicks": []}


def test_load_clicks_rejects_a_file_that_is_not_a_click_document(tmp_path):
    path = clicks_path(tmp_path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"source": "slide.czi"}, handle)

    with pytest.raises(ValueError):
        load_clicks(path, os.path.join(tmp_path, "slide.czi"))


def test_clear_chunk_clicks_keeps_other_chunks_and_divisions():
    other_chunk = record_click(_chunk(), 5, 6)
    other_chunk["chunk_index"] = 4
    tile_click = record_click(_chunk(division="tile"), 3, 4)
    second_on_tile = record_click(_chunk(), 7, 8)
    document = {
        "source": "/slide.czi",
        "clicks": [
            record_click(_chunk(), 1, 2),
            tile_click,
            other_chunk,
            second_on_tile,
        ],
    }

    removed = clear_chunk_clicks(document, 3, "stride")

    assert removed == 2
    assert document["clicks"] == [tile_click, other_chunk]
    assert document["source"] == "/slide.czi"


def test_clear_chunk_clicks_leaves_a_document_with_no_match_unchanged():
    click = record_click(_chunk(division="tile"), 3, 4)
    document = {"source": "/slide.czi", "clicks": [click]}

    assert clear_chunk_clicks(document, 3, "stride") == 0
    assert document["clicks"] == [click]


def test_clear_file_clicks_drops_every_point_and_keeps_the_source():
    document = {
        "source": "/slide.czi",
        "clicks": [
            record_click(_chunk(), 1, 2),
            record_click(_chunk(division="tile"), 3, 4),
        ],
    }

    assert clear_file_clicks(document) == 2
    assert document == {"source": "/slide.czi", "clicks": []}


def test_cleared_clicks_round_trip_through_json(tmp_path):
    source = os.path.join(tmp_path, "0806_CD14.czi")
    path = clicks_path(tmp_path)
    document = new_clicks(source)
    document["clicks"].append(record_click(_chunk(), 1, 2))
    document["clicks"].append(record_click(_chunk(), 3, 4))
    clear_file_clicks(document)
    save_clicks(path, document)

    loaded = load_clicks(path, source)
    assert loaded["clicks"] == []
    assert loaded["source"] == os.path.abspath(source)


def test_clicks_for_chunk_keeps_only_the_matching_division():
    other_chunk = record_click(_chunk(), 5, 6)
    other_chunk["chunk_index"] = 4
    document = {
        "source": "/slide.czi",
        "clicks": [
            record_click(_chunk(), 1, 2),
            record_click(_chunk(division="tile"), 3, 4),
            other_chunk,
        ],
    }

    matched = clicks_for_chunk(document, 3, "stride")
    assert [click["chunk_x"] for click in matched] == [1]


def _document(*records):
    return {"source": "/slide.czi", "clicks": list(records)}


def test_index_of_click_at_finds_the_dot_under_the_point():
    document = _document(record_click(_chunk(), 10, 20))

    assert index_of_click_at(document, 3, "stride", 10.5, 20.5, radius=8) == 0
    assert index_of_click_at(document, 3, "stride", 18.5, 20.5, radius=8) == 0
    assert index_of_click_at(document, 3, "stride", 18.6, 20.5, radius=8) is None


def test_index_of_click_at_prefers_the_last_placed_overlapping_dot():
    earlier = record_click(_chunk(), 10, 10)
    later = record_click(_chunk(), 14, 10)
    document = _document(earlier, later)

    # The point sits on the earlier dot and inside the later one.
    assert index_of_click_at(document, 3, "stride", 10.5, 10.5, radius=8) == 1
    # Outside the later dot, the earlier one is still removable.
    assert index_of_click_at(document, 3, "stride", 10.5, 18.5, radius=8) == 0


def test_index_of_click_at_removes_the_later_dot_when_pixels_coincide():
    document = _document(record_click(_chunk(), 10, 10), record_click(_chunk(), 10, 10))

    assert index_of_click_at(document, 3, "stride", 10.5, 10.5, radius=8) == 1


def test_index_of_click_at_ignores_other_chunks_and_divisions():
    other_chunk = record_click(_chunk(), 10, 10)
    other_chunk["chunk_index"] = 4
    document = _document(
        record_click(_chunk(), 10, 10),
        record_click(_chunk(division="tile"), 10, 10),
        other_chunk,
    )

    assert index_of_click_at(document, 3, "stride", 10.5, 10.5, radius=8) == 0


def test_index_of_click_at_rejects_a_point_that_is_not_a_coordinate():
    document = _document(record_click(_chunk(), 10, 10))

    assert index_of_click_at(document, 3, "stride", float("nan"), 10.5, radius=8) is None
