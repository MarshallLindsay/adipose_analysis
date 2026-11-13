"""Pair reviewed CZI chunks with the macrophage clicks recorded on them."""

import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from gui.blocks import block_list_index, group_blocks
from gui.clicks import clicks_path, load_clicks
from gui.progress import load_progress, progress_path, resume_chunk_index
from gui.region import load_region, region_path, roi_intersects_polygon
from utils import (
    _pixel_type_for_plane,
    default_czi_plane,
    get_czi_chunk_pitch,
    plan_czi_chunks,
)


@dataclass(frozen=True)
class ChunkSample:
    """One labeled chunk. ``count`` is the number of macrophage clicks on it.

    ``width`` and ``height`` are the full stride window. ``roi`` may be smaller
    when the chunk is clipped by the slide edge.
    """

    czi_path: str
    slide: str
    chunk_index: int
    row: int
    column: int
    count: int
    roi: dict
    plane: dict
    pixel_type: str | None
    width: int
    height: int


@dataclass(frozen=True)
class ChunkIndex:
    """Labeled chunks, plus slide folders whose CZI is not in the data directory."""

    samples: list[ChunkSample]
    missing: list[str]


def build_chunk_index(
    results_dir: str,
    data_dir: str,
    *,
    division: str = "stride",
    include_zeros: bool = True,
    slides: list[str] | None = None,
) -> ChunkIndex:
    """Build labeled chunks from counting results and the CZI files in ``data_dir``.

    A chunk is labeled when it carries at least one click, or when the counter
    had reached its block and the chunk meets the approved region. The second
    case is a confirmed zero: the chunk was on screen and no macrophage was
    marked. Chunks past the saved place, and chunks outside the region, are
    left out unless a click landed on them. Slides saved before regions existed
    treat every chunk in a reached block as reviewed.

    The image path is the ``.czi`` under ``data_dir`` with the same file name.
    When that name occurs more than once, the copy whose parent folder is
    closest to the folder recorded in the metadata is used.
    """
    if not os.path.isdir(results_dir):
        raise FileNotFoundError(results_dir)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(data_dir)

    wanted = None if slides is None else set(slides)
    czi_files = index_czi_files(data_dir)
    samples = []
    missing = []
    for slide in sorted(os.listdir(results_dir)):
        if wanted is not None and slide not in wanted:
            continue
        directory = os.path.join(results_dir, slide)
        if not os.path.isdir(directory):
            continue
        if not _has_counts(directory):
            continue
        built = _samples_for_slide(directory, slide, czi_files, division, include_zeros)
        if built is None:
            missing.append(slide)
            continue
        samples.extend(built)
    samples.sort(key=lambda sample: (sample.slide, sample.chunk_index))
    return ChunkIndex(samples=samples, missing=missing)


def split_samples_by_slide(
    samples: list[ChunkSample],
    val_fraction: float,
    seed: int,
) -> tuple[list[ChunkSample], list[ChunkSample]]:
    """Split chunks by slide so tissue from one CZI stays in one subset.

    With a single slide, or a non-positive fraction, every chunk is training.
    Otherwise at least one slide is held out and at least one slide remains
    for training.
    """
    slides = sorted({sample.slide for sample in samples})
    if len(slides) < 2 or val_fraction <= 0:
        return list(samples), []
    order = slides[:]
    random.Random(seed).shuffle(order)
    n_val = int(round(len(order) * float(val_fraction)))
    n_val = min(max(n_val, 1), len(order) - 1)
    held_out = set(order[:n_val])
    train = [sample for sample in samples if sample.slide not in held_out]
    val = [sample for sample in samples if sample.slide in held_out]
    return train, val


def index_czi_files(data_dir: str) -> dict[str, list[str]]:
    """Map each ``.czi`` file name to the paths where it occurs under ``data_dir``."""
    found: dict[str, list[str]] = {}
    for dirpath, dirnames, filenames in os.walk(data_dir):
        dirnames.sort()
        for filename in sorted(filenames):
            if filename.lower().endswith(".czi"):
                found.setdefault(filename, []).append(os.path.join(dirpath, filename))
    return found


def choose_czi_path(paths: list[str], source: str) -> str:
    """Pick the CZI whose parent folder best matches the recorded source folder."""
    if not paths:
        raise ValueError("choose_czi_path requires at least one path")
    if len(paths) == 1:
        return paths[0]
    source_key = _folder_key(source)
    ranked = sorted(
        paths,
        key=lambda path: (-SequenceMatcher(None, source_key, _folder_key(path)).ratio(), path),
    )
    return ranked[0]


def _samples_for_slide(
    directory: str,
    slide: str,
    czi_files: dict[str, list[str]],
    division: str,
    include_zeros: bool,
) -> list[ChunkSample] | None:
    """Labeled chunks for one results folder, or None when its CZI is absent."""
    metadata_path = os.path.join(directory, "metadata.json")
    if not os.path.isfile(metadata_path):
        return None
    with open(metadata_path, encoding="utf-8") as handle:
        metadata = json.load(handle)

    source = metadata.get("path") or slide
    filename = os.path.basename(str(source).replace("\\", "/")) or slide
    paths = czi_files.get(filename) or czi_files.get(slide)
    if not paths:
        return None
    czi_path = choose_czi_path(paths, str(source))

    clicks = load_clicks(clicks_path(directory), source)
    progress = load_progress(progress_path(directory), source)
    region = load_region(region_path(directory), source)
    chunks = plan_czi_chunks(metadata, division=division)
    frontier = resume_chunk_index(chunks, clicks, progress)
    reviewed = _reviewed_indexes(chunks, frontier)
    counts = _click_counts(chunks, clicks, division)
    points = _region_points(region)
    plane = default_czi_plane(metadata)
    pixel_type = _pixel_type_for_plane(metadata, plane)
    pitch = get_czi_chunk_pitch(metadata)
    width, height = _window_size(pitch, division)

    samples = []
    for chunk in chunks:
        index = int(chunk["index"])
        count = counts.get(index, 0)
        in_region = _in_region(chunk, points)
        if count > 0:
            labeled = True
        elif include_zeros and index in reviewed and in_region:
            labeled = True
        else:
            labeled = False
        if not labeled:
            continue
        roi = chunk["roi"]
        samples.append(
            ChunkSample(
                czi_path=czi_path,
                slide=slide,
                chunk_index=index,
                row=int(chunk["row"]),
                column=int(chunk["column"]),
                count=count,
                roi={
                    "x": int(roi["x"]),
                    "y": int(roi["y"]),
                    "width": int(roi["width"]),
                    "height": int(roi["height"]),
                },
                plane=dict(plane),
                pixel_type=pixel_type,
                width=width,
                height=height,
            )
        )
    return samples


def _has_counts(directory: str) -> bool:
    """True when this folder has a click file or a saved place."""
    return os.path.isfile(clicks_path(directory)) or os.path.isfile(progress_path(directory))


def _reviewed_indexes(chunks: list[dict], frontier: int | None) -> set[int]:
    """Chunk indexes in blocks up through the block that holds the saved place.

    The counter shows a whole 3×3 block at once, so every member of a block
    reached by that place was on screen. Later blocks were not.
    """
    if frontier is None:
        return set()
    blocks = group_blocks(chunks)
    found = block_list_index(blocks, frontier)
    if found is None:
        return set()
    indexes = set()
    for members in blocks[: found + 1]:
        for member in members:
            indexes.add(int(member["index"]))
    return indexes


def _click_counts(chunks: list[dict], clicks: dict, division: str) -> dict[int, int]:
    """Clicks per chunk, ignoring marks that do not match the planned grid."""
    by_index = {int(chunk["index"]): chunk for chunk in chunks}
    counts: Counter[int] = Counter()
    for click in clicks.get("clicks") or []:
        if click.get("division") != division:
            continue
        index = click.get("chunk_index")
        chunk = by_index.get(index)
        if chunk is None:
            continue
        if int(chunk["row"]) != int(click["row"]) or int(chunk["column"]) != int(click["column"]):
            continue
        counts[index] += 1
    return dict(counts)


def _region_points(region: dict | None) -> list[dict]:
    """Approved polygon vertices. Fewer than three points is not a region."""
    if not region or region.get("approved") is False:
        return []
    points = region.get("points") or []
    if len(points) < 3:
        return []
    return points


def _in_region(chunk: dict, points: list[dict]) -> bool:
    """True when no polygon limits the slide, or this chunk meets the polygon."""
    if not points:
        return True
    return roi_intersects_polygon(chunk["roi"], points)


def _window_size(pitch: dict, division: str) -> tuple[int, int]:
    """Full chunk window as ``(width, height)`` before edge clipping."""
    if division == "stride":
        return int(pitch["stride_x"]), int(pitch["stride_y"])
    if division == "tile":
        return int(pitch["tile_width"]), int(pitch["tile_height"])
    raise ValueError(f"division must be 'stride' or 'tile', got {division!r}")


def _folder_key(path: str) -> str:
    """Parent folder name, reduced to letters and digits, for path matching."""
    normalized = str(path).replace("\\", "/").rstrip("/")
    parent = normalized.rsplit("/", 1)[0] if "/" in normalized else ""
    name = parent.rsplit("/", 1)[-1]
    return "".join(character for character in name.lower() if character.isalnum())
