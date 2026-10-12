"""Overview zoom, layer-0 mapping, and the saved region polygon."""

import json
import os

import numpy as np
import pytest
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsPolygonItem,
)

from gui.clicks import new_clicks
from gui.progress import new_progress
from gui.region import (
    index_of_point_near,
    load_region,
    new_region,
    region_path,
    roi_intersects_polygon,
    save_region,
)
from gui.window import CLICK_OVERVIEW_RADIUS, DOT_COLOR, MainWindow
from utils import (
    choose_overview_zoom,
    get_czi_layer0_bounds,
    layer0_point_to_overview,
    overview_point_to_layer0,
    plan_czi_chunks,
)


RECORDED_ZOOMS = [1, 1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64, 1 / 128]


def _canvas(width, height, zooms, x_start=-167042, y_start=45348):
    return {
        "geometry": {
            "dimensions": {
                "X": {"start": x_start, "end": x_start + width},
                "Y": {"start": y_start, "end": y_start + height},
            }
        },
        "subblocks": {"levels": [{"zoom": zoom} for zoom in zooms]},
    }


def _point(x, y):
    return {"image_x": x, "image_y": y}


def _roi(x, y, width, height):
    return {"x": x, "y": y, "width": width, "height": height}


def _polygon(*pairs):
    return [_point(x, y) for x, y in pairs]


def test_choose_overview_zoom_uses_one_thirty_second_for_the_recorded_slide():
    metadata = _canvas(69271, 47609, RECORDED_ZOOMS)
    assert choose_overview_zoom(metadata) == 1 / 32


def test_choose_overview_zoom_uses_the_smallest_when_every_level_is_still_large():
    metadata = _canvas(100000, 80000, [1 / 2, 1 / 4])
    assert choose_overview_zoom(metadata) == 1 / 4


def test_choose_overview_zoom_skips_layer0_and_non_pyramid_zooms():
    metadata = _canvas(15000, 1000, [1, 0.2, 1 / 4, 1 / 8])
    assert choose_overview_zoom(metadata) == 1 / 8


def test_choose_overview_zoom_rejects_a_file_with_no_pyramid():
    with pytest.raises(ValueError):
        choose_overview_zoom(_canvas(100, 80, [1]))


def test_overview_pixels_map_to_layer0_and_back():
    bounds = {"x_start": -100, "x_end": 300, "y_start": 50, "y_end": 250}
    image_x, image_y = overview_point_to_layer0(20, 10, bounds, 40, 20)
    assert (image_x, image_y) == pytest.approx((100, 150))
    assert overview_point_to_layer0(0, 0, bounds, 40, 20) == pytest.approx((-100, 50))
    assert layer0_point_to_overview(image_x, image_y, bounds, 40, 20) == pytest.approx((20, 10))


def test_roi_intersection_cases():
    tile = _roi(0, 0, 10, 10)
    assert not roi_intersects_polygon(tile, _polygon((100, 100), (110, 100), (110, 110)))
    assert roi_intersects_polygon(tile, _polygon((1, 1), (1, 2), (2, 1)))
    assert roi_intersects_polygon(_roi(0, 0, 2, 2), _polygon((-1, -1), (12, -1), (12, 12), (-1, 12)))
    assert roi_intersects_polygon(tile, _polygon((-1, 5), (11, 5), (11, 6), (-1, 6)))
    assert roi_intersects_polygon(tile, _polygon((-1, -1), (1, -1), (-1, 1)))
    assert roi_intersects_polygon(tile, _polygon((10, 5), (12, 0), (12, 10)))
    assert not roi_intersects_polygon(tile, _polygon((0, 0), (5, 0)))


def test_index_of_point_near_returns_the_last_hit():
    points = [(0, 0), (1, 0), (1.2, 0)]
    assert index_of_point_near(points, 1.1, 0, 0.5) == 2
    assert index_of_point_near(points, 10, 10, 1) is None
    assert index_of_point_near(points, 0, 0, -1) is None


def test_region_round_trip(tmp_path):
    source = os.path.join(tmp_path, "slide.czi")
    document = new_region(source, 1 / 64)
    document["points"] = [_point(-160000.5, 45348.25)]
    path = region_path(tmp_path)
    save_region(path, document)

    loaded = load_region(path, source)
    assert loaded["source"] == os.path.abspath(source)
    assert loaded["zoom"] == pytest.approx(1 / 64)
    assert loaded["approved"] is True
    assert loaded["points"] == [_point(-160000.5, 45348.25)]
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["points"][0]["image_x"] == pytest.approx(-160000.5)


def test_missing_region_file_returns_none(tmp_path):
    assert load_region(region_path(tmp_path), os.path.join(tmp_path, "slide.czi")) is None


def test_a_bad_region_file_raises(tmp_path):
    path = region_path(tmp_path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"zoom": 1 / 64}, handle)
    with pytest.raises(ValueError):
        load_region(path, os.path.join(tmp_path, "slide.czi"))


def _app():
    return QApplication.instance() or QApplication([])


def _stride_metadata():
    return {
        "geometry": {
            "dimensions": {
                "X": {"start": 0, "end": 600},
                "Y": {"start": 0, "end": 100},
                "C": {"start": 0, "end": 1},
            },
            "pixel_types": {0: "Bgr24"},
        },
        "subblocks": {
            "layer0": {
                "tile_size": {"width": 100, "height": 100},
                "nominal_stride_px": {"x": 100, "y": 100},
            },
            "levels": [{"zoom": 1 / 4}],
        },
    }


def _prepare(tmp_path, points, progress_index=None):
    _app()
    metadata = _stride_metadata()
    chunks = plan_czi_chunks(metadata, division="stride")
    source = os.path.join(tmp_path, "slide.czi")
    window = MainWindow(results_dir=str(tmp_path))
    window._output_dir = str(tmp_path)
    window._source = source
    window._chunks = chunks
    window._clicks = new_clicks(source)
    window._progress = None if progress_index is None else new_progress(source, chunks[progress_index])
    window._pixel_type = "Bgr24"
    window._czidoc = object()
    window._bounds = get_czi_layer0_bounds(metadata)
    window._overview_zoom = 1 / 4
    window._overview_size = (30, 10)
    window._mode = "overview"
    window._region_points = [dict(point) for point in points]
    window._view.show_array(np.zeros((10, 30, 3), dtype=np.uint8))
    reads = []

    def read_chunk(index, fill=30):
        reads.append(index)
        value = 255 if fill == "background" and index == 1 else 30
        return np.full((8, 8, 3), value, dtype=np.uint8)

    window._read_chunk = read_chunk
    return window, chunks, reads


def test_overview_clicks_build_a_polygon_and_can_remove_a_point(tmp_path):
    _app()
    window = MainWindow(results_dir=str(tmp_path))
    window._mode = "overview"
    window._bounds = {"x_start": 0, "x_end": 400, "y_start": 0, "y_end": 200}
    window._overview_size = (40, 20)
    window._view.show_array(np.zeros((20, 40, 3), dtype=np.uint8))

    window._on_image_click(0, 0)
    window._on_image_click(10, 0)
    assert len(window._region_points) == 2
    assert window._region_points[1]["image_x"] == pytest.approx(100)
    assert window._region_points[1]["image_y"] == pytest.approx(0)
    assert not window._approve_button.isEnabled()
    assert not any(isinstance(item, QGraphicsPolygonItem) for item in window._view.scene().items())

    window._on_image_click(10, 10)
    assert window._approve_button.isEnabled()
    assert sum(isinstance(item, QGraphicsPolygonItem) for item in window._view.scene().items()) == 1
    assert sum(isinstance(item, QGraphicsEllipseItem) for item in window._view.scene().items()) == 3

    window._on_image_remove(10, 10)
    assert len(window._region_points) == 2
    assert not window._approve_button.isEnabled()
    window._clear_region_points()
    assert window._region_points == []


def test_overview_draws_saved_clicks_as_red_crosses(tmp_path):
    _app()
    window = MainWindow(results_dir=str(tmp_path))
    window._mode = "overview"
    bounds = {"x_start": 0, "x_end": 400, "y_start": 0, "y_end": 200}
    window._bounds = bounds
    window._overview_size = (40, 20)
    window._view.show_array(np.zeros((20, 40, 3), dtype=np.uint8))
    clicks = new_clicks(os.path.join(tmp_path, "slide.czi"))
    clicks["clicks"].append({"image_x": 100, "image_y": 50})
    window._clicks = clicks

    window._on_image_click(0, 0)
    window._on_image_click(10, 0)
    window._on_image_click(10, 10)

    expected_x, expected_y = layer0_point_to_overview(100.5, 50.5, bounds, 40, 20)
    _assert_cross(_lines(window), expected_x, expected_y)
    assert len(_ellipses(window)) == 3

    window._on_image_remove(10, 10)
    assert len(window._region_points) == 2
    _assert_cross(_lines(window), expected_x, expected_y)
    assert len(_ellipses(window)) == 2


def _ellipses(window):
    return [item for item in window._view.scene().items() if isinstance(item, QGraphicsEllipseItem)]


def _lines(window):
    return [item for item in window._view.scene().items() if isinstance(item, QGraphicsLineItem)]


def _assert_cross(lines, center_x, center_y):
    """Two red diagonals of the click radius, crossing at the mapped pixel center."""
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


def test_approve_region_skips_tiles_outside_the_polygon(tmp_path):
    points = _polygon((101, 1), (499, 1), (499, 99), (101, 99))
    window, _chunks, reads = _prepare(tmp_path, points)
    window._read_chunk = _content_reader(reads, background_index=1)

    window._approve_region()

    assert window._mode == "tiles"
    assert window._chunk_index == 0
    assert reads == [1, 2]
    assert 0 not in reads
    assert window._next.isEnabled()
    assert not window._approve_button.isEnabled()
    saved = load_region(region_path(tmp_path), window._source)
    assert saved["approved"] is True
    assert saved["points"] == points

    window._show_previous()
    assert window._chunk_index == 0
    assert reads == [1, 2]
    assert not window._previous.isEnabled()

    window._show_next()
    assert window._chunk_index == 3
    assert reads == [1, 2, 3, 4]
    assert 5 not in reads
    assert window._previous.isEnabled()
    window._show_previous()
    assert window._chunk_index == 0
    assert not window._previous.isEnabled()


def test_approve_region_resumes_a_saved_tile_inside_the_polygon(tmp_path):
    points = _polygon((101, 1), (499, 1), (499, 99), (101, 99))
    window, _chunks, reads = _prepare(tmp_path, points, progress_index=2)
    window._approve_region()
    assert window._chunk_index == 0
    assert reads == [1, 2]
    assert window._next.isEnabled()
    window._show_next()
    assert window._chunk_index == 3
    assert reads == [1, 2, 3, 4]
    assert window._previous.isEnabled()


def test_approve_region_opens_the_block_when_only_the_saved_chunk_is_outside(tmp_path):
    points = _polygon((101, 1), (499, 1), (499, 99), (101, 99))
    window, _chunks, reads = _prepare(tmp_path, points, progress_index=0)
    window._approve_region()
    assert window._chunk_index == 0
    assert reads == [1, 2]
    assert 0 not in reads


def test_return_to_overview_restores_the_polygon(tmp_path, monkeypatch):
    points = _polygon((101, 1), (299, 1), (299, 99), (101, 99))
    window, _chunks, _reads = _prepare(tmp_path, points)
    window._approve_region()
    assert window._mode == "tiles"
    assert window._return_button.isEnabled()

    def fake_read(_czidoc, _roi, _plane, zoom=1.0):
        return np.zeros((10, 30, 3), dtype=np.uint8)

    monkeypatch.setattr("gui.window.read_czi_region", fake_read)
    window._return_to_overview()

    assert window._mode == "overview"
    assert not window._return_button.isEnabled()
    assert window._approve_button.isEnabled()
    assert not window._previous.isEnabled()
    assert not window._next.isEnabled()
    assert window._region_points == points
    assert sum(isinstance(item, QGraphicsPolygonItem) for item in window._view.scene().items()) == 1


def test_approve_region_starts_over_when_the_saved_place_is_outside(tmp_path):
    points = _polygon((310, 10), (590, 10), (450, 90))
    window, _chunks, reads = _prepare(tmp_path, points, progress_index=0)
    window._approve_region()
    assert window._chunk_index == 3
    assert reads == [3, 4, 5]


def test_approve_region_stays_on_the_overview_when_no_tile_meets_the_polygon(tmp_path):
    points = _polygon((1000, 1000), (1100, 1000), (1100, 1100))
    window, _chunks, reads = _prepare(tmp_path, points)
    window._approve_region()
    assert window._mode == "overview"
    assert reads == []
    assert not os.path.isfile(region_path(tmp_path))
    assert window.statusBar().currentMessage() == "No tiles in this region"


def _content_reader(reads, background_index=None):
    def read_chunk(index):
        reads.append(index)
        value = 255 if index == background_index else 30
        return np.full((8, 8, 3), value, dtype=np.uint8)

    return read_chunk
