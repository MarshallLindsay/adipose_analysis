"""Lightning data module that yields a chunk image and its macrophage count."""

import random

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from nn.images import CziChunkReader, drop_background, prepare_chunk_image
from nn.samples import ChunkSample, build_chunk_index, split_samples_by_slide


def chunk_to_tensor(array, pixel_type: str | None, width: int, height: int) -> torch.Tensor:
    """Float RGB tensor shaped ``(3, height, width)`` with values in ``[0, 1]``."""
    image = prepare_chunk_image(array, pixel_type, width, height)
    tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    return tensor.float().div(255)


def collate_chunks(batch: list[dict]) -> dict:
    """Stack chunk samples. A shorter image is padded with white on the bottom and right."""
    images = [item["image"] for item in batch]
    channels = images[0].shape[0]
    max_height = max(image.shape[1] for image in images)
    max_width = max(image.shape[2] for image in images)
    stacked = images[0].new_ones(len(images), channels, max_height, max_width)
    for index, image in enumerate(images):
        _channels, height, width = image.shape
        stacked[index, :, :height, :width] = image
    return {
        "image": stacked,
        "count": torch.stack([item["count"] for item in batch]),
        "chunk_index": torch.tensor([item["chunk_index"] for item in batch], dtype=torch.long),
        "row": torch.tensor([item["row"] for item in batch], dtype=torch.long),
        "column": torch.tensor([item["column"] for item in batch], dtype=torch.long),
        "slide": [item["slide"] for item in batch],
    }


class MacrophageChunkDataset(Dataset):
    """Image chunks labeled with the number of macrophage clicks.

    Each item is a dict with ``image`` (float RGB, shape ``3 × H × W``) and
    ``count`` (float scalar). ``chunk_index``, ``row``, ``column``, and
    ``slide`` identify the chunk.
    """

    def __init__(self, samples: list[ChunkSample], reader=None):
        self.samples = list(samples)
        self.reader = reader
        self._owns_reader = reader is None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        array = self._reader().read(sample.czi_path, sample.roi, sample.plane)
        return {
            "image": chunk_to_tensor(array, sample.pixel_type, sample.width, sample.height),
            "count": torch.tensor(sample.count, dtype=torch.float32),
            "chunk_index": sample.chunk_index,
            "row": sample.row,
            "column": sample.column,
            "slide": sample.slide,
        }

    def close(self) -> None:
        """Close a reader this dataset opened. An injected reader is left open."""
        if self._owns_reader and self.reader is not None:
            self.reader.close()
            self.reader = None

    def _reader(self):
        if self.reader is None:
            # One slide at a time. Keeping every CZI open retains each slide's decode cache.
            self.reader = CziChunkReader(max_open=1)
        return self.reader


class SlideBatchSampler(Sampler[list[int]]):
    """Yield batches whose chunks all come from one slide.

    Shuffle randomizes the slide order and the chunks within a slide. Each new
    iteration advances the epoch, so training does not repeat the same order.
    """

    def __init__(self, samples: list[ChunkSample], batch_size: int, shuffle: bool, seed: int):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        groups: dict[str, list[int]] = {}
        for index, sample in enumerate(samples):
            groups.setdefault(sample.slide, []).append(index)
        self.groups = groups

    def __len__(self) -> int:
        return sum(
            (len(indexes) + self.batch_size - 1) // self.batch_size
            for indexes in self.groups.values()
        )

    def __iter__(self):
        slides = list(self.groups)
        groups = {slide: list(indexes) for slide, indexes in self.groups.items()}
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(slides)
            for indexes in groups.values():
                rng.shuffle(indexes)
        self.epoch += 1
        for slide in slides:
            indexes = groups[slide]
            for start in range(0, len(indexes), self.batch_size):
                yield indexes[start : start + self.batch_size]


class MacrophageCountDataModule(pl.LightningDataModule):
    """Train and validation loaders for macrophage counts on reviewed chunks.

    Validation holds out whole slides. ``reader`` replaces the CZI decoder,
    which is how tests supply images without opening a slide.
    """

    def __init__(
        self,
        results_dir: str = "adipose_counting_results",
        data_dir: str = "data",
        batch_size: int = 4,
        num_workers: int = 0,
        val_fraction: float = 0.2,
        seed: int = 0,
        include_zeros: bool = True,
        skip_background: bool = False,
        division: str = "stride",
        slides: list[str] | None = None,
        reader=None,
    ):
        super().__init__()
        self.results_dir = results_dir
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction
        self.seed = seed
        self.include_zeros = include_zeros
        self.skip_background = skip_background
        self.division = division
        self.slides = slides
        self.reader = reader
        self.missing: list[str] = []
        self.train_dataset = None
        self.val_dataset = None

    def setup(self, stage: str | None = None) -> None:
        index = build_chunk_index(
            self.results_dir,
            self.data_dir,
            division=self.division,
            include_zeros=self.include_zeros,
            slides=self.slides,
        )
        self.missing = list(index.missing)
        samples = index.samples
        if self.skip_background:
            samples = self._without_background(samples)
        train, val = split_samples_by_slide(samples, self.val_fraction, self.seed)
        self.train_dataset = MacrophageChunkDataset(train, reader=self.reader)
        self.val_dataset = MacrophageChunkDataset(val, reader=self.reader)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, shuffle=False)

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        workers = self.num_workers
        # Spawn so each worker opens its own CZI. A copied document does not stay valid,
        # and fork after CUDA starts can hang the loader.
        return DataLoader(
            dataset,
            num_workers=workers,
            collate_fn=collate_chunks,
            batch_sampler=SlideBatchSampler(
                dataset.samples,
                self.batch_size,
                shuffle=shuffle,
                seed=self.seed,
            ),
            persistent_workers=workers > 0,
            multiprocessing_context="spawn" if workers > 0 else None,
        )

    def _without_background(self, samples: list[ChunkSample]) -> list[ChunkSample]:
        if self.reader is not None:
            return drop_background(samples, self.reader)
        reader = CziChunkReader(max_open=1)
        try:
            return drop_background(samples, reader)
        finally:
            reader.close()
