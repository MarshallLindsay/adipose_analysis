import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from gui.blocks import block_containing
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
from gui.tile_errors import new_tile_errors
from gui.window import CLICK_RADIUS, REMOVE_SCREEN_RADIUS, ChunkView, MainWindow
from utils import get_czi_layer0_bounds, plan_czi_chunks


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


def test_a_fitted_view_reports_screen_distance_in_image_pixels():
    _app()
    view = ChunkView()
    view.resize(100, 100)
    view.show()
    QApplication.processEvents()
    view.show_array(np.zeros((400, 400, 3), dtype=np.uint8))

    scale = abs(view.transform().m11())
    assert scale < 1
    assert view.image_length(REMOVE_SCREEN_RADIUS) == pytest.approx(REMOVE_SCREEN_RADIUS / scale)
    assert view.image_length(REMOVE_SCREEN_RADIUS) > CLICK_RADIUS


def test_a_right_click_near_a_dot_removes_the_nearest_one(tmp_path):
    window, chunks = _ready_window(tmp_path)
    origin = next(chunk for chunk in chunks if chunk["row"] == 0 and chunk["column"] == 0)
    members = block_containing(chunks, origin["index"])
    window._show_block(members, {chunk["index"]: _tile() for chunk in members})
    window._on_image_click(10.2, 10.2)
    window._on_image_click(40.2, 10.2)

    window._on_image_remove(16.2, 10.2)

    assert [click["chunk_x"] for click in window._clicks["clicks"]] == [40]
    assert window._index_of_dot_near(200.2, 10.2, radius=20) is None


def test_a_right_click_across_a_tile_edge_can_still_reach_the_dot(tmp_path):
    window, chunks = _ready_window(tmp_path)
    origin = next(chunk for chunk in chunks if chunk["row"] == 0 and chunk["column"] == 0)
    members = block_containing(chunks, origin["index"])
    window.resize(500, 400)
    window.show()
    QApplication.processEvents()
    window._show_block(members, {chunk["index"]: _tile() for chunk in members})
    window._on_image_click(99.2, 10.2)
    assert window._dot_remove_radius() > 13

    window._on_image_remove(112.2, 10.2)

    assert window._clicks["clicks"] == []


def test_zooming_the_block_out_widens_the_removal_target(tmp_path):
    window, chunks = _ready_window(tmp_path, size=400)
    origin = next(chunk for chunk in chunks if chunk["row"] == 0 and chunk["column"] == 0)
    members = block_containing(chunks, origin["index"])
    window.resize(420, 320)
    window.show()
    QApplication.processEvents()
    window._show_block(members, {chunk["index"]: _tile() for chunk in members})
    window._on_image_click(10.2, 10.2)
    radius = window._dot_remove_radius()
    assert radius > CLICK_RADIUS

    window._on_image_remove(10.5 + CLICK_RADIUS + 4, 10.5)

    assert window._clicks["clicks"] == []
    window._on_image_click(10.2, 10.2)
    window._on_image_remove(10.5 + radius + 5, 10.5)
    assert len(window._clicks["clicks"]) == 1


def _app():
    return QApplication.instance() or QApplication([])


def _tile():
    return np.zeros((8, 8, 3), dtype=np.uint8)


def _ready_window(tmp_path, size=100):
    _app()
    metadata, chunks = _grid(5, 5, size)
    source = os.path.join(tmp_path, "slide.czi")
    window = MainWindow(results_dir=str(tmp_path))
    window._output_dir = str(tmp_path)
    window._source = source
    window._chunks = chunks
    window._clicks = new_clicks(source)
    window._tile_errors = new_tile_errors(source)
    window._pixel_type = "Gray8"
    window._czidoc = object()
    window._bounds = get_czi_layer0_bounds(metadata)
    window._overview_zoom = 1
    window._overview_size = (50, 50)
    window._overview_image = np.zeros((50, 50, 3), dtype=np.uint8)
    window._region_points = [
        {"image_x": 0, "image_y": 0},
        {"image_x": size * 5, "image_y": 0},
        {"image_x": size * 5, "image_y": size * 5},
        {"image_x": 0, "image_y": size * 5},
    ]
    window._plane = {}
    return window, chunks


def _grid(rows, columns, size):
    metadata = {
        "geometry": {
            "dimensions": {
                "X": {"start": 0, "end": columns * size},
                "Y": {"start": 0, "end": rows * size},
            }
        },
        "subblocks": {
            "layer0": {
                "tile_size": {"width": size, "height": size},
                "nominal_stride_px": {"x": size, "y": size},
            },
            "levels": [{"zoom": 1}],
        },
    }
    return metadata, plan_czi_chunks(metadata, division="stride")
