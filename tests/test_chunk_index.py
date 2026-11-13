"""Labeled chunks built from counting results, without opening a slide."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from nn.images import CziChunkReader, drop_background, prepare_chunk_image
from nn.samples import (
    build_chunk_index,
    choose_czi_path,
    split_samples_by_slide,
)
from utils import is_background_image


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "adipose_counting_results"
DATA = ROOT / "data"


def _metadata(filename="slide.czi", width=70, height=20, stride=10, source_dir="tmf 5.11.26"):
    return {
        "path": f"D:\\Adipose slides\\{source_dir}\\{filename}",
        "geometry": {
            "dimensions": {
                "X": {"start": 0, "end": width},
                "Y": {"start": 0, "end": height},
                "C": {"start": 0, "end": 1},
                "Z": {"start": 0, "end": 1},
                "T": {"start": 0, "end": 1},
            },
            "pixel_types": {"0": "Bgr24"},
        },
        "subblocks": {
            "layer0": {
                "tile_size": {"width": stride, "height": stride},
                "nominal_stride_px": {"x": stride, "y": stride},
            }
        },
    }


def _click(index, row, column, division="stride"):
    return {
        "chunk_index": index,
        "row": row,
        "column": column,
        "division": division,
        "roi": {"x": 0, "y": 0, "width": 10, "height": 10},
        "chunk_x": 1,
        "chunk_y": 1,
        "image_x": 1,
        "image_y": 1,
    }


def _write_slide(results, filename, clicks, progress_index=0, columns=7):
    directory = results / filename
    directory.mkdir()
    (directory / "metadata.json").write_text(json.dumps(_metadata(filename)), encoding="utf-8")
    (directory / "clicks.json").write_text(
        json.dumps({"source": filename, "clicks": clicks}),
        encoding="utf-8",
    )
    (directory / "progress.json").write_text(
        json.dumps(
            {
                "source": filename,
                "chunk_index": progress_index,
                "row": progress_index // columns,
                "column": progress_index % columns,
                "division": "stride",
            }
        ),
        encoding="utf-8",
    )


def _counting_tree(tmp_path):
    """Two slides on a 7-by-2 grid of stride chunks.

    Progress is saved on chunk 0. A stride click on chunk 3 is further along,
    so the reviewed blocks run through the block that contains chunk 3.
    Chunks 6 and 13 sit in the following block and stay unlabeled. A
    tile-division mark on chunk 13 does not count.
    """
    results = tmp_path / "results"
    data = tmp_path / "data" / "tmf_5_11_26"
    results.mkdir()
    data.mkdir(parents=True)
    clicks = [
        _click(1, 0, 1),
        _click(3, 0, 3),
        _click(3, 0, 3),
        _click(13, 1, 6, division="tile"),
    ]
    _write_slide(results, "slide.czi", clicks)
    _write_slide(results, "other.czi", [_click(0, 0, 0)])
    (data / "slide.czi").write_bytes(b"")
    (data / "other.czi").write_bytes(b"")
    return results, data


def test_choose_czi_path_prefers_the_folder_closest_to_the_recorded_source():
    source = r"D:\Adipose slides\tmf 5.11.26\0806_CD14.czi"
    paths = [
        os.path.join("data", "test_data", "0806_CD14.czi"),
        os.path.join("data", "tmf_5_11_26", "0806_CD14.czi"),
    ]

    chosen = choose_czi_path(paths, source)

    assert chosen.endswith(os.path.join("tmf_5_11_26", "0806_CD14.czi"))


def test_index_labels_reviewed_chunks_and_keeps_clicks_past_the_saved_place(tmp_path):
    results, data = _counting_tree(tmp_path)

    index = build_chunk_index(results, data, slides=["slide.czi"])
    counts = {sample.chunk_index: sample.count for sample in index.samples}

    assert counts == {
        0: 0,
        1: 1,
        2: 0,
        3: 2,
        4: 0,
        5: 0,
        7: 0,
        8: 0,
        9: 0,
        10: 0,
        11: 0,
        12: 0,
    }
    assert 6 not in counts
    assert 13 not in counts
    assert index.missing == []
    clicked = next(sample for sample in index.samples if sample.chunk_index == 3)
    assert clicked.row == 0
    assert clicked.column == 3
    assert clicked.roi == {"x": 30, "y": 0, "width": 10, "height": 10}
    assert clicked.width == 10
    assert clicked.height == 10
    assert clicked.czi_path.endswith(os.path.join("tmf_5_11_26", "slide.czi"))
    assert clicked.pixel_type == "Bgr24"


def test_index_limits_zero_chunks_to_the_approved_region(tmp_path):
    results, data = _counting_tree(tmp_path)
    # Strictly inside chunk 0, so the shared edge with chunk 1 is not included.
    points = [(1, 1), (8, 1), (8, 8), (1, 8)]
    region = {
        "source": "slide.czi",
        "zoom": 0.125,
        "approved": True,
        "points": [{"image_x": x, "image_y": y} for x, y in points],
    }
    (results / "slide.czi" / "region.json").write_text(json.dumps(region), encoding="utf-8")

    index = build_chunk_index(results, data, slides=["slide.czi"])
    counts = {sample.chunk_index: sample.count for sample in index.samples}

    assert counts == {0: 0, 1: 1, 3: 2}


def test_index_can_omit_confirmed_zeros(tmp_path):
    results, data = _counting_tree(tmp_path)

    index = build_chunk_index(results, data, slides=["slide.czi"], include_zeros=False)

    assert {sample.chunk_index: sample.count for sample in index.samples} == {1: 1, 3: 2}


def test_index_reports_a_slide_whose_czi_is_not_in_the_data_directory(tmp_path):
    results, data = _counting_tree(tmp_path)
    os.remove(data / "other.czi")

    index = build_chunk_index(results, data)

    assert index.missing == ["other.czi"]
    assert {sample.slide for sample in index.samples} == {"slide.czi"}


def test_index_skips_a_folder_that_was_only_opened_for_metadata(tmp_path):
    results, data = _counting_tree(tmp_path)
    opened = results / "metadata_only.czi"
    opened.mkdir()
    (opened / "metadata.json").write_text(json.dumps(_metadata("metadata_only.czi")), encoding="utf-8")
    (data / "metadata_only.czi").write_bytes(b"")

    index = build_chunk_index(results, data)

    assert "metadata_only.czi" not in index.missing
    assert "metadata_only.czi" not in {sample.slide for sample in index.samples}


def test_split_samples_by_slide_does_not_divide_one_slide(tmp_path):
    results, data = _counting_tree(tmp_path)
    samples = build_chunk_index(results, data).samples

    train, val = split_samples_by_slide(samples, val_fraction=0.5, seed=0)

    train_slides = {sample.slide for sample in train}
    val_slides = {sample.slide for sample in val}
    assert train_slides.isdisjoint(val_slides)
    assert train_slides | val_slides == {"slide.czi", "other.czi"}
    assert len(train_slides) == 1
    assert len(val_slides) == 1


def test_split_samples_by_slide_keeps_a_single_slide_in_training(tmp_path):
    results, data = _counting_tree(tmp_path)
    samples = build_chunk_index(results, data, slides=["slide.czi"]).samples

    train, val = split_samples_by_slide(samples, val_fraction=0.5, seed=0)

    assert len(train) == len(samples)
    assert val == []


def test_prepare_chunk_image_swaps_bgr_and_pads_with_white():
    array = np.zeros((4, 6, 3), dtype=np.uint8)
    array[..., 0] = 10
    array[..., 1] = 20
    array[..., 2] = 30

    image = prepare_chunk_image(array, "Bgr24", width=8, height=5)

    assert image.shape == (5, 8, 3)
    assert image.dtype == np.uint8
    assert image[0, 0].tolist() == [30, 20, 10]
    assert image[3, 5].tolist() == [30, 20, 10]
    assert image[4, 0].tolist() == [255, 255, 255]
    assert image[0, 7].tolist() == [255, 255, 255]
    assert array[0, 0].tolist() == [10, 20, 30]


def test_drop_background_removes_blank_chunks():
    class _Reader:
        def read(self, path, roi, plane):
            value = 255 if roi["x"] == 0 else 0
            if roi["x"] != 0:
                image = np.zeros((roi["height"], roi["width"], 3), dtype=np.uint8)
                image[0, 0, 0] = 4
                return image
            return np.full((roi["height"], roi["width"], 3), value, dtype=np.uint8)

    samples = [
        type("S", (), {"czi_path": "a", "roi": {"x": 0, "y": 0, "width": 2, "height": 2}, "plane": {}})(),
        type("S", (), {"czi_path": "a", "roi": {"x": 10, "y": 0, "width": 2, "height": 2}, "plane": {}})(),
    ]

    kept = drop_background(samples, _Reader())

    assert kept == [samples[1]]
    assert is_background_image(np.full((2, 2, 3), 255, dtype=np.uint8))


def test_local_counting_results_resolve_into_the_data_directory():
    slide = DATA / "tmf_5_11_26" / "0806_CD14.czi"
    if not RESULTS.is_dir() or not slide.is_file():
        pytest.skip("counting results or the local slide are not in the workspace")

    index = build_chunk_index(
        RESULTS,
        DATA,
        slides=["0806_CD14.czi", "10092026-0330.czi"],
    )

    assert index.missing == ["10092026-0330.czi"]
    assert index.samples
    assert {sample.czi_path for sample in index.samples} == {str(slide)}
    assert sum(sample.count for sample in index.samples) == 995
    assert any(sample.count == 0 for sample in index.samples)


def test_reader_closes_the_least_recently_used_slide():
    class _Document:
        def __init__(self):
            self.closed = False

        def __exit__(self, *_args):
            self.closed = True

    reader = CziChunkReader(max_open=1)
    oldest = _Document()
    newest = _Document()
    reader._open["old.czi"] = (oldest, None)
    reader._open["new.czi"] = (newest, None)

    reader._evict()

    assert oldest.closed
    assert not newest.closed
    assert list(reader._open) == ["new.czi"]


def test_read_counted_chunk_from_local_czi():
    pytest.importorskip("pylibCZIrw")
    slide = DATA / "tmf_5_11_26" / "0806_CD14.czi"
    if not RESULTS.is_dir() or not slide.is_file():
        pytest.skip("counting results or the local slide are not in the workspace")

    index = build_chunk_index(RESULTS, DATA, slides=["0806_CD14.czi"])
    sample = next(item for item in index.samples if item.count > 0)
    reader = CziChunkReader()
    try:
        array = reader.read(sample.czi_path, sample.roi, sample.plane)
    finally:
        reader.close()
    image = prepare_chunk_image(array, sample.pixel_type, sample.width, sample.height)

    assert array.shape[:2] == (sample.roi["height"], sample.roi["width"])
    assert image.shape == (sample.height, sample.width, 3)
    assert image.dtype == np.uint8
    assert sample.count >= 1
