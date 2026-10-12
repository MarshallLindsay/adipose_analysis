"""Saved tile position for one CZI file."""

import json
import os
from collections.abc import Collection


PROGRESS_FILENAME = "progress.json"


def progress_path(results_directory: str) -> str:
    """Path of the progress file for one results directory."""
    return os.path.join(results_directory, PROGRESS_FILENAME)


def new_progress(source: str, chunk: dict) -> dict:
    """The tile to reopen for one CZI file."""
    return {
        "source": os.path.abspath(source),
        "chunk_index": int(chunk["index"]),
        "row": int(chunk["row"]),
        "column": int(chunk["column"]),
        "division": chunk["division"],
    }


def load_progress(path: str, source: str) -> dict | None:
    """Load a progress document, or None when the file is absent."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not _is_progress(document):
        raise ValueError(f"{path} is not a progress document")
    document.setdefault("source", os.path.abspath(source))
    return document


def save_progress(path: str, document: dict) -> None:
    """Rewrite the progress document."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=4)
        handle.write("\n")


def resume_chunk_index(chunks: list[dict], clicks: dict, progress: dict | None) -> int | None:
    """Chunk to reopen, or None when the file has no saved place.

    The place is the furthest of the saved progress and the matching clicks.
    A click on an earlier tile does not pull that place backward. Clicks on
    a division that is not in ``chunks`` are skipped.
    """
    furthest = None
    if progress is not None:
        furthest = _match_location(chunks, progress)
    for click in clicks.get("clicks") or []:
        matched = _match_location(chunks, click)
        if matched is not None and (furthest is None or matched > furthest):
            furthest = matched
    return furthest


def forward_progress(
    chunks: list[dict],
    clicks: dict,
    progress: dict | None,
    chunk: dict,
    source: str,
) -> dict | None:
    """Progress to store after a click on ``chunk``, or None when it does not advance.

    ``clicks`` is the document before this click. A tile further along than
    the current progress replaces it. A tile at or before that progress does
    not. The first click is stored when the file has no progress yet.
    """
    current = resume_chunk_index(chunks, clicks, progress)
    clicked = _match_location(
        chunks,
        {
            "chunk_index": int(chunk["index"]),
            "row": int(chunk["row"]),
            "column": int(chunk["column"]),
            "division": chunk["division"],
        },
    )
    if clicked is None:
        return None
    if current is not None and clicked <= current:
        return None
    return new_progress(source, chunk)


def reconcile_progress(
    chunks: list[dict],
    clicks: dict,
    progress: dict | None,
    source: str,
    cleared_indexes: int | Collection[int] | None,
) -> dict | None:
    """Progress to keep after points were removed.

    ``cleared_indexes`` is the tile, or the tiles, that lost points. None means
    every point in the file was cleared, which drops the saved place. A saved
    place outside that set is kept. Otherwise the place becomes the furthest
    remaining click, or None when no click remains.
    """
    cleared = _cleared_set(cleared_indexes)
    click_index = resume_chunk_index(chunks, clicks, None)
    saved_index = resume_chunk_index(chunks, {"clicks": []}, progress)
    if cleared is not None and saved_index is not None and saved_index not in cleared:
        return progress
    if click_index is None:
        return None
    return new_progress(source, chunks[click_index])


def _cleared_set(cleared_indexes: int | Collection[int] | None) -> set[int] | None:
    """Indexes whose points were removed. None means the whole file."""
    if cleared_indexes is None:
        return None
    if isinstance(cleared_indexes, bool):
        raise TypeError("cleared indexes must be integers")
    if isinstance(cleared_indexes, int):
        return {cleared_indexes}
    return {int(index) for index in cleared_indexes}


def _match_location(chunks: list[dict], location: dict) -> int | None:
    """List index of the chunk a saved location names."""
    if not isinstance(location, dict):
        return None
    division = location.get("division")
    row = location.get("row")
    column = location.get("column")
    index = location.get("chunk_index")
    if _is_index(index) and index < len(chunks):
        chunk = chunks[index]
        if (
            chunk.get("index") == index
            and chunk.get("division") == division
            and chunk.get("row") == row
            and chunk.get("column") == column
        ):
            return index
    for position, chunk in enumerate(chunks):
        if (
            chunk.get("division") == division
            and chunk.get("row") == row
            and chunk.get("column") == column
        ):
            return position
    return None


def _is_progress(document) -> bool:
    if not isinstance(document, dict):
        return False
    return (
        _is_index(document.get("chunk_index"))
        and _is_index(document.get("row"))
        and _is_index(document.get("column"))
        and isinstance(document.get("division"), str)
    )


def _is_index(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
