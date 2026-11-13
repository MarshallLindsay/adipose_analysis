"""Lightning loader that yields a chunk image and its macrophage count."""

import json
from types import SimpleNamespace

import numpy as np
import torch

from nn.data import (
    MacrophageChunkDataset,
    MacrophageCountDataModule,
    SlideBatchSampler,
    chunk_to_tensor,
    collate_chunks,
)
from nn.samples import ChunkSample


def _metadata(filename, width=40, height=20, stride=10):
    return {
        "path": f"D:\\Adipose slides\\tmf 5.11.26\\{filename}",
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


def _click(index, row, column):
    return {
        "chunk_index": index,
        "row": row,
        "column": column,
        "division": "stride",
        "roi": {"x": 0, "y": 0, "width": 10, "height": 10},
        "chunk_x": 1,
        "chunk_y": 1,
        "image_x": 1,
        "image_y": 1,
    }


class _FakeReader:
    """BGR chunk whose first pixel records the ROI origin. Column 0 is blank."""

    def __init__(self):
        self.rois = []

    def read(self, path, roi, plane):
        self.rois.append(dict(roi))
        height = int(roi["height"])
        width = int(roi["width"])
        if int(roi["x"]) == 0:
            return np.full((height, width, 3), 255, dtype=np.uint8)
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[..., 0] = 10
        image[..., 1] = 20
        image[..., 2] = 30
        return image

    def close(self):
        return None


def _write_slide(results, data, filename, clicks):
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
                "chunk_index": 0,
                "row": 0,
                "column": 0,
                "division": "stride",
            }
        ),
        encoding="utf-8",
    )
    (data / filename).write_bytes(b"")


def _tree(tmp_path):
    results = tmp_path / "results"
    data = tmp_path / "data"
    results.mkdir()
    data.mkdir()
    _write_slide(results, data, "slide.czi", [_click(1, 0, 1), _click(1, 0, 1)])
    _write_slide(results, data, "other.czi", [_click(0, 0, 0)])
    return results, data


def test_chunk_to_tensor_is_rgb_in_channel_first_order():
    array = np.zeros((2, 3, 3), dtype=np.uint8)
    array[..., 0] = 0
    array[..., 1] = 0
    array[..., 2] = 255

    tensor = chunk_to_tensor(array, "Bgr24", width=3, height=2)

    assert tensor.shape == (3, 2, 3)
    assert tensor.dtype == torch.float32
    assert torch.allclose(tensor[0], torch.ones(2, 3))
    assert torch.allclose(tensor[2], torch.zeros(2, 3))


def test_collate_pads_a_shorter_chunk_with_white():
    short = torch.zeros(3, 2, 2)
    tall = torch.zeros(3, 4, 3)
    batch = collate_chunks(
        [
            {"image": short, "count": torch.tensor(1.0), "chunk_index": 0, "row": 0, "column": 0, "slide": "a"},
            {"image": tall, "count": torch.tensor(2.0), "chunk_index": 1, "row": 0, "column": 1, "slide": "b"},
        ]
    )

    assert batch["image"].shape == (2, 3, 4, 3)
    assert torch.equal(batch["image"][0, :, :2, :2], short)
    assert torch.equal(batch["image"][0, :, 2:, :], torch.ones(3, 2, 3))
    assert torch.equal(batch["count"], torch.tensor([1.0, 2.0]))
    assert batch["slide"] == ["a", "b"]


def test_each_batch_comes_from_one_slide():
    samples = [SimpleNamespace(slide="a.czi") for _ in range(3)]
    samples += [SimpleNamespace(slide="b.czi") for _ in range(5)]
    sampler = SlideBatchSampler(samples, batch_size=2, shuffle=True, seed=1)

    first = list(sampler)
    sampler.epoch = 0
    assert list(sampler) == first
    flat = [index for batch in first for index in batch]
    assert sorted(flat) == list(range(len(samples)))
    for batch in first:
        assert len({samples[index].slide for index in batch}) == 1


def test_workers_open_czi_files_in_their_own_process(tmp_path):
    results, data = _tree(tmp_path)
    module = MacrophageCountDataModule(
        results_dir=str(results),
        data_dir=str(data),
        num_workers=2,
        slides=["slide.czi"],
        reader=_FakeReader(),
    )

    module.setup()
    loader = module.train_dataloader()

    assert loader.num_workers == 2
    assert loader.persistent_workers
    assert loader.multiprocessing_context.get_start_method() == "spawn"


def test_dataloader_batch_matches_the_click_count(tmp_path):
    results, data = _tree(tmp_path)
    reader = _FakeReader()
    module = MacrophageCountDataModule(
        results_dir=str(results),
        data_dir=str(data),
        batch_size=16,
        val_fraction=0.5,
        seed=0,
        slides=["slide.czi"],
        reader=reader,
    )

    module.setup()
    batch = next(iter(module.train_dataloader()))
    by_index = {int(index): float(count) for index, count in zip(batch["chunk_index"], batch["count"])}

    assert module.val_dataset is not None
    assert len(module.val_dataset) == 0
    assert by_index[1] == 2.0
    assert batch["image"].dtype == torch.float32
    assert batch["image"].shape[1:] == (3, 10, 10)
    clicked = batch["chunk_index"].tolist().index(1)
    # Stored BGR (10, 20, 30) is RGB (30, 20, 10) in the unit interval.
    assert torch.allclose(batch["image"][clicked, :, 0, 0], torch.tensor([30, 20, 10]) / 255)
    requested = {roi["x"] for roi in reader.rois}
    assert 10 in requested


def test_dataloader_holds_out_a_whole_slide_and_drops_blank_chunks(tmp_path):
    results, data = _tree(tmp_path)
    reader = _FakeReader()
    module = MacrophageCountDataModule(
        results_dir=str(results),
        data_dir=str(data),
        batch_size=8,
        val_fraction=0.5,
        seed=0,
        skip_background=True,
        reader=reader,
    )

    module.setup()
    train_slides = {sample.slide for sample in module.train_dataset.samples}
    val_slides = {sample.slide for sample in module.val_dataset.samples}
    remaining = module.train_dataset.samples + module.val_dataset.samples

    assert train_slides.isdisjoint(val_slides)
    assert train_slides | val_slides == {"slide.czi", "other.czi"}
    assert all(sample.roi["x"] != 0 for sample in remaining)
    assert any(sample.count == 2 for sample in remaining)


def test_dataset_reads_the_roi_stored_on_the_sample():
    sample = ChunkSample(
        czi_path="slide.czi",
        slide="slide.czi",
        chunk_index=4,
        row=1,
        column=1,
        count=3,
        roi={"x": 12, "y": 7, "width": 5, "height": 4},
        plane={"C": 0},
        pixel_type="Bgr24",
        width=6,
        height=5,
    )
    reader = _FakeReader()

    item = MacrophageChunkDataset([sample], reader=reader)[0]

    assert reader.rois == [{"x": 12, "y": 7, "width": 5, "height": 4}]
    assert item["image"].shape == (3, 5, 6)
    assert float(item["count"]) == 3.0
    assert item["chunk_index"] == 4
    assert torch.allclose(item["image"][:, 4, :], torch.ones(3, 6))
