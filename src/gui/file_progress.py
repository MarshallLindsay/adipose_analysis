"""How far the saved place is through one CZI file."""

import json
import os

from gui.clicks import clicks_path, load_clicks
from gui.progress import load_progress, progress_path, resume_chunk_index
from utils import plan_czi_chunks


METADATA_FILENAME = "metadata.json"


def place_from_chunks(chunks: list[dict], index: int | None) -> dict | None:
    """Describe one chunk as a position through ``chunks``.

    ``fraction`` is just above 0 at the first chunk and 1 at the last.
    ``row`` and ``column`` use the same numbering as the viewer.
    """
    if index is None or not chunks or index < 0 or index >= len(chunks):
        return None
    chunk = chunks[index]
    count = len(chunks)
    return {
        "index": index,
        "count": count,
        "fraction": (index + 1) / count,
        "row": int(chunk["row"]),
        "column": int(chunk["column"]),
        "max_row": max(int(item["row"]) for item in chunks),
        "max_column": max(int(item["column"]) for item in chunks),
    }


def place_percent(fraction: float) -> str:
    """Whole-percent label for a place. A short file still shows that it has started."""
    if fraction >= 1:
        return "100%"
    percent = int(fraction * 100)
    if percent < 1:
        return "<1%"
    return f"{percent}%"


def file_progress(results_directory: str, source: str, division: str = "stride") -> dict | None:
    """Saved place in one CZI, or None when that file has not been started.

    The place is the furthest of the saved progress and the matching clicks.
    The chunk count comes from the metadata written when the file was opened.
    """
    if not os.path.isdir(results_directory):
        return None
    has_clicks = os.path.isfile(clicks_path(results_directory))
    has_progress = os.path.isfile(progress_path(results_directory))
    if not has_clicks and not has_progress:
        return None

    clicks = load_clicks(clicks_path(results_directory), source)
    progress = load_progress(progress_path(results_directory), source)
    if progress is None and not clicks.get("clicks"):
        return None

    metadata_path = os.path.join(results_directory, METADATA_FILENAME)
    if not os.path.isfile(metadata_path):
        return None
    with open(metadata_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    chunks = plan_czi_chunks(metadata, division=division)
    return place_from_chunks(chunks, resume_chunk_index(chunks, clicks, progress))
