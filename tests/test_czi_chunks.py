import os
from pathlib import Path

import numpy as np
import pytest

from utils import (
    default_czi_plane,
    get_czi_chunk_pitch,
    get_czi_layer0_bounds,
    get_czi_metadata,
    image_for_display,
    plan_czi_chunks,
    read_czi_region,
)

# Slide recorded in docs/czi_inspection.md. Absent in a checkout without data/.
KNOWN_CZI = Path(__file__).resolve().parents[1] / "data" / "tmf_5_11_26" / "0822_CD68.czi"


def _chunk_metadata(
    *,
    x_start=-100,
    y_start=50,
    width=250,
    height=200,
    tile_w=120,
    tile_h=80,
    nominal=None,
    measured=None,
):
    return {
        "geometry": {
            "dimensions": {
                "X": {"start": x_start, "end": x_start + width},
                "Y": {"start": y_start, "end": y_start + height},
                "C": {"start": 0, "end": 1},
                "Z": {"start": 0, "end": 1},
                "T": {"start": 0, "end": 1},
            },
            "pixel_types": {0: "Bgr24"},
        },
        "subblocks": {
            "layer0": {
                "tile_size": {"width": tile_w, "height": tile_h},
                "nominal_stride_px": nominal,
                "measured_stride_px": measured,
            }
        },
    }


def _rois_stay_inside(chunks, bounds):
    for chunk in chunks:
        roi = chunk["roi"]
        assert bounds["x_start"] <= roi["x"]
        assert roi["x"] + roi["width"] <= bounds["x_end"]
        assert bounds["y_start"] <= roi["y"]
        assert roi["y"] + roi["height"] <= bounds["y_end"]
        assert roi["width"] > 0
        assert roi["height"] > 0


def _axis_coverage(chunks, axis_start, axis_end, origin_key, size_key, index_key):
    """Chunks along one row or column abut and cover ``[start, end)``."""
    covered = axis_start
    for chunk in chunks:
        roi = chunk["roi"]
        assert roi[origin_key] == covered
        covered += roi[size_key]
        assert chunk[index_key] >= 0
    assert covered == axis_end


def test_plan_czi_chunks_uses_layer0_origin_and_exclusive_end():
    metadata = _chunk_metadata(nominal={"x": 100, "y": 60})
    bounds = get_czi_layer0_bounds(metadata)
    chunks = plan_czi_chunks(metadata, division="stride")

    assert bounds == {"x_start": -100, "x_end": 150, "y_start": 50, "y_end": 250}
    assert chunks[0]["roi"]["x"] == -100
    assert chunks[0]["roi"]["y"] == 50
    assert default_czi_plane(metadata) == {"C": 0, "Z": 0, "T": 0}
    _rois_stay_inside(chunks, bounds)


def test_stride_chunks_cover_the_canvas_and_clip_the_final_partial():
    metadata = _chunk_metadata(nominal={"x": 100, "y": 60})
    bounds = get_czi_layer0_bounds(metadata)
    chunks = plan_czi_chunks(metadata, division="stride")

    row0 = [chunk for chunk in chunks if chunk["row"] == 0]
    col0 = [chunk for chunk in chunks if chunk["column"] == 0]
    assert [chunk["roi"]["width"] for chunk in row0] == [100, 100, 50]
    assert [chunk["roi"]["height"] for chunk in col0] == [60, 60, 60, 20]
    assert row0[-1]["roi"]["x"] + row0[-1]["roi"]["width"] == bounds["x_end"]
    assert col0[-1]["roi"]["y"] + col0[-1]["roi"]["height"] == bounds["y_end"]
    _axis_coverage(row0, bounds["x_start"], bounds["x_end"], "x", "width", "column")
    _axis_coverage(col0, bounds["y_start"], bounds["y_end"], "y", "height", "row")
    assert chunks[-1]["index"] == len(chunks) - 1
    assert {chunk["division"] for chunk in chunks} == {"stride"}


def test_tile_chunks_overlap_by_tile_size_minus_stride():
    metadata = _chunk_metadata(nominal={"x": 100, "y": 60})
    chunks = plan_czi_chunks(metadata, division="tile")
    first, right, below = chunks[0], chunks[1], chunks[3]

    assert first["roi"]["width"] == 120
    assert first["roi"]["height"] == 80
    assert right["roi"]["x"] - first["roi"]["x"] == 100
    assert below["roi"]["y"] - first["roi"]["y"] == 60
    overlap_x = first["roi"]["x"] + first["roi"]["width"] - right["roi"]["x"]
    overlap_y = first["roi"]["y"] + first["roi"]["height"] - below["roi"]["y"]
    assert overlap_x == 120 - 100
    assert overlap_y == 80 - 60
    _rois_stay_inside(chunks, get_czi_layer0_bounds(metadata))
    assert chunks[-1]["roi"]["width"] < 120
    assert chunks[-1]["roi"]["height"] < 80


def test_chunk_pitch_prefers_nominal_then_measured_then_tile_size():
    nominal = get_czi_chunk_pitch(
        _chunk_metadata(nominal={"x": 100, "y": 60}, measured={"x": 90, "y": 50})
    )
    measured = get_czi_chunk_pitch(
        _chunk_metadata(nominal=None, measured={"x": 90, "y": 50})
    )
    tile = get_czi_chunk_pitch(
        _chunk_metadata(nominal=None, measured={"x": None, "y": None})
    )

    assert (nominal["stride_x"], nominal["stride_y"]) == (100, 60)
    assert (measured["stride_x"], measured["stride_y"]) == (90, 50)
    assert (tile["stride_x"], tile["stride_y"]) == (120, 80)
    assert tile["tile_width"] == 120
    assert tile["tile_height"] == 80


def test_chunk_pitch_rejects_a_zero_stride():
    metadata = _chunk_metadata(nominal={"x": 0, "y": 60})
    with pytest.raises(ValueError):
        get_czi_chunk_pitch(metadata)


def test_plan_czi_chunks_rejects_an_unknown_division():
    metadata = _chunk_metadata(nominal={"x": 100, "y": 60})
    with pytest.raises(ValueError):
        plan_czi_chunks(metadata, division="mosaic")


def test_image_for_display_swaps_bgr_channels():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[..., 0] = 1
    image[..., 1] = 2
    image[..., 2] = 3

    shown = image_for_display(image, "Bgr24")

    assert shown[0, 0].tolist() == [3, 2, 1]
    assert image[0, 0].tolist() == [1, 2, 3]


def test_image_for_display_leaves_gray_unchanged():
    gray = np.arange(6, dtype=np.uint8).reshape(2, 3)
    assert image_for_display(gray, "Gray8") is gray
    assert image_for_display(gray, None) is gray


@pytest.mark.skipif(not KNOWN_CZI.exists(), reason="sample CZI is not in the workspace")
def test_read_czi_region_loads_first_stride_chunk():
    from pylibCZIrw import czi as pyczi

    metadata = get_czi_metadata(KNOWN_CZI)
    chunks = plan_czi_chunks(metadata, division="stride")
    roi = chunks[0]["roi"]

    with pyczi.open_czi(os.fspath(KNOWN_CZI)) as czidoc:
        image = read_czi_region(czidoc, roi, default_czi_plane(metadata))

    assert image.shape == (roi["height"], roi["width"], 3)
