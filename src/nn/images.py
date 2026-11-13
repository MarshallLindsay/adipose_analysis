"""Read one layer-0 chunk and turn it into a fixed-size RGB image."""

import os
from collections import OrderedDict

import numpy as np

from utils import image_for_display, is_background_image, read_czi_region


class CziChunkReader:
    """Decode layer-0 regions from CZI files. One open document per path.

    Documents stay open until ``close``. ``max_open`` drops the least recently
    used document when a new path would exceed it; each open slide keeps a
    decoded cache, and a worker that holds every slide runs out of memory.
    Create the reader inside the process that calls ``read``; an open document
    does not survive a worker spawn.
    """

    def __init__(self, max_open: int | None = None):
        if max_open is not None and max_open < 1:
            raise ValueError("max_open must be at least 1")
        self.max_open = max_open
        self._open = OrderedDict()

    def read(self, path: str, roi: dict, plane: dict):
        """Return the uint8 array for one ROI. Bgr slides stay in BGR order."""
        return read_czi_region(self._document(path), roi, plane)

    def close(self) -> None:
        """Close every document this reader opened."""
        for context, _doc in self._open.values():
            context.__exit__(None, None, None)
        self._open.clear()

    def _document(self, path: str):
        key = os.path.abspath(path)
        opened = self._open.get(key)
        if opened is None:
            from pylibCZIrw import czi as pyczi

            context = pyczi.open_czi(key)
            opened = (context, context.__enter__())
            self._open[key] = opened
            self._evict()
        else:
            self._open.move_to_end(key)
        return opened[1]

    def _evict(self) -> None:
        if self.max_open is None:
            return
        while len(self._open) > self.max_open:
            _key, (context, _doc) = self._open.popitem(last=False)
            context.__exit__(None, None, None)


def prepare_chunk_image(array, pixel_type: str | None, width: int, height: int) -> np.ndarray:
    """RGB uint8 image of shape ``(height, width, 3)``.

    Bgr planes are swapped to RGB. A chunk clipped by the slide edge is padded
    on the bottom and right with white, which is the pyramid fill.
    """
    display = image_for_display(np.asarray(array), pixel_type)
    image = np.asarray(display)
    if image.dtype != np.uint8:
        raise TypeError(f"chunk image must be uint8, got {image.dtype}")
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    elif image.ndim == 3 and image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an HxW or HxWx3 chunk, got {image.shape}")

    image_height, image_width, _channels = image.shape
    if image_height > height or image_width > width:
        raise ValueError(
            f"chunk {(image_width, image_height)} is larger than the window {(width, height)}"
        )
    if image_height == height and image_width == width:
        return np.ascontiguousarray(image)

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas[:image_height, :image_width] = image
    return canvas


def drop_background(samples: list, reader) -> list:
    """Drop chunks whose pixels are entirely 0 or entirely 255."""
    kept = []
    for sample in samples:
        array = reader.read(sample.czi_path, sample.roi, sample.plane)
        if is_background_image(array):
            continue
        kept.append(sample)
    return kept
