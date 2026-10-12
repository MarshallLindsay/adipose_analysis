"""Neighborhood geometry and the tile minimap."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsRectItem,
)

from gui.blocks import (
    block_anchor,
    block_containing,
    block_key,
    block_neighborhood,
)
from gui.clicks import new_clicks
from gui.minimap import chunk_at_point, neighbor_chunks, overview_crop
from gui.progress import new_progress
from gui.tile_errors import new_tile_errors
from gui.window import (
    CLICK_OVERVIEW_RADIUS,
    CLICK_RADIUS,
    DOT_COLOR,
    MINIMAP_EDGE,
    REGION_EDGE,
    MainWindow,
)
from utils import get_czi_layer0_bounds, layer0_point_to_overview, overview_point_to_layer0, plan_czi_chunks


def _grid(rows, columns, size=100):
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


def _at(chunks, row, column):
    return next(chunk for chunk in chunks if chunk["row"] == row and chunk["column"] == column)


def _app():
    return QApplication.instance() or QApplication([])


def test_neighbor_chunks_clip_at_the_corner_and_fill_the_middle():
    _metadata, chunks = _grid(5, 5)
    corner = neighbor_chunks(chunks, 0, 0)
    middle = neighbor_chunks(chunks, 2, 2)

    assert sorted((chunk["row"], chunk["column"]) for chunk in corner) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert len(middle) == 9
    assert {(chunk["row"], chunk["column"]) for chunk in middle} == {
        (row, column) for row in range(1, 4) for column in range(1, 4)
    }


def test_a_crop_click_on_a_shared_edge_selects_the_tile_that_starts_there():
    metadata, chunks = _grid(5, 5)
    bounds = get_czi_layer0_bounds(metadata)
    overview_size = (50, 50)
    neighbors = neighbor_chunks(chunks, 2, 2)
    crop = overview_crop(bounds, overview_size, neighbors)

    assert crop == (10, 10, 30, 30)
    assert overview_crop(bounds, overview_size, neighbor_chunks(chunks, 0, 0)) == (0, 0, 20, 20)
    assert chunk_at_point(chunks, 300, 250)["column"] == 3
    assert chunk_at_point(chunks, 299.9, 250)["column"] == 2
    assert chunk_at_point(chunks, float("nan"), 0) is None

    on_edge = _chunk_for_layer0(neighbors, bounds, overview_size, crop, 300, 250)
    inside = _chunk_for_layer0(neighbors, bounds, overview_size, crop, 299.9, 250)
    assert (on_edge["row"], on_edge["column"]) == (2, 3)
    assert (inside["row"], inside["column"]) == (2, 2)


def test_minimap_shows_a_click_and_jumps_to_the_selected_block(tmp_path, monkeypatch):
    window, chunks, bounds, overview_size = _ready_window(tmp_path)
    center = _at(chunks, 2, 2)
    right = _at(chunks, 2, 3)
    window._clicks["clicks"].append(
        {
            "chunk_index": right["index"],
            "row": right["row"],
            "column": right["column"],
            "division": right["division"],
            "image_x": 350,
            "image_y": 250,
            "chunk_x": 50,
            "chunk_y": 50,
        }
    )
    window._progress = new_progress(window._source, center)
    reads = []

    def read_chunk(index):
        reads.append(index)
        return _tile()

    window._read_chunk = read_chunk
    members = block_containing(chunks, center["index"])
    window._show_block(members, {chunk["index"]: _tile() for chunk in members})

    block_row, block_column = block_key(center)
    neighbors = block_neighborhood(chunks, block_row, block_column)
    crop = overview_crop(bounds, overview_size, neighbors)
    assert not window._minimap.isHidden()
    assert window._minimap_crop == crop
    expected_x, expected_y = _local(bounds, overview_size, crop, 350.5, 250.5)
    _assert_cross(_lines(window._minimap), expected_x, expected_y)
    _assert_current_tiles(
        window._minimap,
        [_local_rect(bounds, overview_size, crop, chunk["roi"]) for chunk in members],
        len(neighbors),
    )

    inside_x, inside_y = _local(bounds, overview_size, crop, 50, 50)
    window._on_minimap_click(inside_x, inside_y)
    assert window._chunk_index == block_anchor(members)["index"]
    assert reads == []

    click_x, click_y = _local(bounds, overview_size, crop, 350, 250)
    window._on_minimap_click(click_x, click_y)

    target = block_containing(chunks, right["index"])
    assert window._chunk_index == block_anchor(target)["index"]
    assert reads == [chunk["index"] for chunk in target]
    assert window._progress["chunk_index"] == center["index"]

    def fake_read(_czidoc, _roi, _plane, zoom=1.0):
        return np.zeros((50, 50, 3), dtype=np.uint8)

    monkeypatch.setattr("gui.window.read_czi_region", fake_read)
    window._return_to_overview()
    assert window._mode == "overview"
    assert window._minimap.isHidden()


def test_changing_clicks_redraws_minimap_crosses_without_reading_a_chunk(tmp_path):
    window, chunks, bounds, overview_size = _ready_window(tmp_path)
    center = _at(chunks, 2, 2)
    window._read_chunk = lambda index: pytest.fail("the chunk image should stay loaded")
    members = block_containing(chunks, center["index"])
    window._show_block(members, {chunk["index"]: _tile() for chunk in members})
    assert _lines(window._minimap) == []

    window._on_image_click(201.2, 203.4)

    click = window._clicks["clicks"][0]
    assert (click["row"], click["column"], click["chunk_x"], click["chunk_y"]) == (2, 2, 1, 3)
    dots = [item for item in window._view.scene().items() if isinstance(item, QGraphicsEllipseItem)]
    assert len(dots) == 1
    assert dots[0].rect().width() == CLICK_RADIUS * 2
    assert dots[0].rect().height() == CLICK_RADIUS * 2
    crop = window._minimap_crop
    expected_x, expected_y = _local(bounds, overview_size, crop, 201.5, 203.5)
    _assert_cross(_lines(window._minimap), expected_x, expected_y)

    window._clear_tile_points()
    assert _lines(window._minimap) == []


def test_a_failed_minimap_jump_stays_on_the_current_block(tmp_path):
    window, chunks, bounds, overview_size = _ready_window(tmp_path)
    center = _at(chunks, 2, 2)
    right = _at(chunks, 2, 3)
    members = block_containing(chunks, center["index"])
    window._show_block(members, {chunk["index"]: _tile() for chunk in members})
    anchor = window._chunk_index

    def read_chunk(_index):
        raise RuntimeError("missing")

    window._read_chunk = read_chunk
    crop = window._minimap_crop
    click_x, click_y = _local(bounds, overview_size, crop, 350, 250)
    window._on_minimap_click(click_x, click_y)

    target = block_containing(chunks, right["index"])
    assert window._chunk_index == anchor
    assert window.statusBar().currentMessage() == "Could not open that tile"
    errors = window._tile_errors["errors"]
    assert [item["chunk_index"] for item in errors] == [chunk["index"] for chunk in target]
    assert errors[0]["error"] == "RuntimeError: missing"


def _ready_window(tmp_path):
    _app()
    metadata, chunks = _grid(5, 5)
    bounds = get_czi_layer0_bounds(metadata)
    overview_size = (50, 50)
    source = os.path.join(tmp_path, "slide.czi")
    window = MainWindow(results_dir=str(tmp_path))
    window._output_dir = str(tmp_path)
    window._source = source
    window._chunks = chunks
    window._clicks = new_clicks(source)
    window._tile_errors = new_tile_errors(source)
    window._progress = None
    window._pixel_type = "Gray8"
    window._czidoc = object()
    window._bounds = bounds
    window._overview_zoom = 1
    window._overview_size = overview_size
    window._overview_image = np.zeros((50, 50, 3), dtype=np.uint8)
    window._region_points = [
        {"image_x": 0, "image_y": 0},
        {"image_x": 500, "image_y": 0},
        {"image_x": 500, "image_y": 500},
        {"image_x": 0, "image_y": 500},
    ]
    window._plane = {}
    return window, chunks, bounds, overview_size


def _tile():
    return np.full((8, 8, 3), 30, dtype=np.uint8)


def _chunk_for_layer0(chunks, bounds, overview_size, crop, image_x, image_y):
    local_x, local_y = _local(bounds, overview_size, crop, image_x, image_y)
    mapped_x, mapped_y = overview_point_to_layer0(
        crop[0] + local_x,
        crop[1] + local_y,
        bounds,
        overview_size[0],
        overview_size[1],
    )
    return chunk_at_point(chunks, mapped_x, mapped_y)


def _local(bounds, overview_size, crop, image_x, image_y):
    overview_x, overview_y = layer0_point_to_overview(
        image_x, image_y, bounds, overview_size[0], overview_size[1]
    )
    return overview_x - crop[0], overview_y - crop[1]


def _local_rect(bounds, overview_size, crop, roi):
    x0, y0 = _local(bounds, overview_size, crop, roi["x"], roi["y"])
    x1, y1 = _local(
        bounds,
        overview_size,
        crop,
        roi["x"] + roi["width"],
        roi["y"] + roi["height"],
    )
    return min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)


def _lines(view):
    return [item for item in view.scene().items() if isinstance(item, QGraphicsLineItem)]


def _assert_cross(lines, center_x, center_y):
    assert len(lines) == 2
    slopes = set()
    radius = CLICK_OVERVIEW_RADIUS
    for item in lines:
        assert item.pen().color().name() == DOT_COLOR.name()
        line = item.line()
        assert (line.x1() + line.x2()) / 2 == pytest.approx(center_x)
        assert (line.y1() + line.y2()) / 2 == pytest.approx(center_y)
        dx = line.x2() - line.x1()
        dy = line.y2() - line.y1()
        assert abs(dx) == pytest.approx(radius * 2)
        assert abs(dy) == pytest.approx(radius * 2)
        slopes.add(1 if dx * dy > 0 else -1)
    assert slopes == {1, -1}


def _assert_current_tiles(view, expected, neighbor_count):
    current = [
        item
        for item in view.scene().items()
        if isinstance(item, QGraphicsRectItem) and item.pen().color().name() == REGION_EDGE.name()
    ]
    others = [
        item
        for item in view.scene().items()
        if isinstance(item, QGraphicsRectItem) and item.pen().color().name() == MINIMAP_EDGE.name()
    ]
    assert len(current) == len(expected)
    assert len(others) == neighbor_count
    actual = sorted(
        (item.rect().x(), item.rect().y(), item.rect().width(), item.rect().height()) for item in current
    )
    wanted = sorted(tuple(rect) for rect in expected)
    assert actual == pytest.approx(wanted)
    assert current[0].pen().widthF() > others[0].pen().widthF()
