"""Color and contrast adjustments for the tile image."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QGraphicsEllipseItem

from gui.adjust import adjust_display
from gui.blocks import block_containing
from gui.clicks import new_clicks
from gui.tile_errors import new_tile_errors
from gui.window import CLICK_RADIUS, MainWindow
from utils import get_czi_layer0_bounds, plan_czi_chunks


BROWN = (140, 80, 30)
BLUE = (40, 40, 180)


def test_neutral_settings_return_the_same_array():
    image = np.array([[BROWN, BLUE]], dtype=np.uint8)

    assert adjust_display(image) is image
    assert adjust_display(image, color=0) is image
    assert adjust_display(image, color=0, contrast=1) is image


def test_brown_keeps_brown_and_removes_blue():
    image = np.array([[BROWN, BLUE]], dtype=np.uint8)
    original = image.copy()

    filtered = adjust_display(image, color=1)

    assert np.array_equal(image, original)
    assert filtered[0, 0].tolist() == list(BROWN)
    assert filtered[0, 1].tolist() == [255, 255, 255]


def test_blue_keeps_blue_and_removes_brown():
    image = np.array([[BROWN, BLUE]], dtype=np.uint8)

    filtered = adjust_display(image, color=-1)

    assert filtered[0, 0].tolist() == [255, 255, 255]
    assert filtered[0, 1].tolist() == list(BLUE)


def test_a_partial_move_toward_brown_fades_blue_halfway():
    image = np.array([[BLUE]], dtype=np.uint8)

    filtered = adjust_display(image, color=0.5)

    expected = [round(channel * 0.5 + 255 * 0.5) for channel in BLUE]
    assert filtered[0, 0].tolist() == expected


def test_contrast_moves_samples_away_from_mid_gray():
    image = np.array([30, 128, 160], dtype=np.uint8)

    assert adjust_display(image, contrast=1) is image
    assert adjust_display(image, contrast=0).tolist() == [128, 128, 128]
    assert adjust_display(image, contrast=2).tolist() == [0, 128, 192]


def test_gray_images_ignore_color_and_keep_contrast():
    image = np.full((2, 2), 30, dtype=np.uint8)

    assert adjust_display(image, color=1) is image
    assert adjust_display(image, color=-1, contrast=0).tolist() == [
        [128, 128],
        [128, 128],
    ]


def test_sliders_change_the_tile_and_leave_minimap_and_overview_alone(tmp_path, monkeypatch):
    window, chunks = _ready_window(tmp_path)
    center = next(chunk for chunk in chunks if chunk["row"] == 2 and chunk["column"] == 2)
    members = block_containing(chunks, center["index"])
    tile = _stained_tile()
    window._read_chunk = lambda _index: pytest.fail("the tile should stay cached")
    window._show_block(members, {chunk["index"]: tile for chunk in members})

    layout = window._side_column.layout()
    assert layout.indexOf(window._minimap) < layout.indexOf(window._adjust_panel)
    assert not window._adjust_panel.isHidden()
    assert window._color_slider.value() == 0
    assert window._color_readout.text() == "0"
    assert _rgb(window._view, 0, 0) == BROWN
    assert _rgb(window._view, 4, 0) == BLUE
    assert _rgb(window._minimap, 0, 0) == (9, 9, 9)
    overview = window._overview_image.copy()

    window._color_slider.setValue(100)
    _settle(window)

    assert window._color_readout.text() == "Brown 100"
    assert _rgb(window._view, 0, 0) == BROWN
    assert _rgb(window._view, 4, 0) == (255, 255, 255)
    assert _rgb(window._minimap, 0, 0) == (9, 9, 9)
    assert np.array_equal(window._overview_image, overview)

    window._contrast_slider.setValue(0)
    _settle(window)
    assert window._contrast_label.text() == "Contrast 0%"
    assert _rgb(window._view, 0, 0) == (128, 128, 128)
    assert _rgb(window._minimap, 0, 0) == (9, 9, 9)
    assert np.array_equal(window._overview_image, overview)

    window._on_image_click(1.2, 1.4)
    dots = _dots(window)
    assert len(dots) == 1
    assert dots[0].rect().width() == CLICK_RADIUS * 2
    window._color_slider.setValue(0)
    _settle(window)
    assert window._color_readout.text() == "0"
    assert len(_dots(window)) == 1
    assert _rgb(window._view, 0, 0) == (128, 128, 128)
    assert _rgb(window._minimap, 0, 0) == (9, 9, 9)

    def fake_read(_czidoc, _roi, _plane, zoom=1.0):
        return np.full((50, 50, 3), 9, dtype=np.uint8)

    monkeypatch.setattr("gui.window.read_czi_region", fake_read)
    window._return_to_overview()

    assert window._mode == "overview"
    assert window._adjust_panel.isHidden()
    assert window._minimap.isHidden()
    assert _rgb(window._view, 0, 0) == (9, 9, 9)
    window._contrast_slider.setValue(200)
    window._color_slider.setValue(-100)
    _settle(window)
    assert window._color_readout.text() == "Blue 100"
    assert _rgb(window._view, 0, 0) == (9, 9, 9)


def _settle(window) -> None:
    if window._adjust_timer.isActive():
        window._adjust_timer.stop()
        window._apply_pending_adjust()


def _stained_tile():
    tile = np.zeros((8, 8, 3), dtype=np.uint8)
    tile[:, :4] = BROWN
    tile[:, 4:] = BLUE
    return tile


def _rgb(view, x: int, y: int) -> tuple[int, int, int]:
    color = view._pixmap_item.pixmap().toImage().pixelColor(x, y)
    return color.red(), color.green(), color.blue()


def _dots(window):
    return [item for item in window._view.scene().items() if isinstance(item, QGraphicsEllipseItem)]


def _ready_window(tmp_path):
    QApplication.instance() or QApplication([])
    metadata, chunks = _grid(5, 5)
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
    window._overview_image = np.full((50, 50, 3), 9, dtype=np.uint8)
    window._region_points = [
        {"image_x": 0, "image_y": 0},
        {"image_x": 500, "image_y": 0},
        {"image_x": 500, "image_y": 500},
        {"image_x": 0, "image_y": 500},
    ]
    window._plane = {}
    return window, chunks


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
