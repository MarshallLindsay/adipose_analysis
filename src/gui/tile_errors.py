"""Tiles that could not be loaded, stored beside the other results for one CZI file."""

import json
import os


TILE_ERRORS_FILENAME = "tile_errors.json"


def tile_errors_path(results_directory: str) -> str:
    """Path of the tile-error file for one results directory."""
    return os.path.join(results_directory, TILE_ERRORS_FILENAME)


def new_tile_errors(source: str) -> dict:
    """An empty tile-error document for one CZI file."""
    return {"source": os.path.abspath(source), "errors": []}


def record_tile_error(document: dict, chunk: dict, error: BaseException) -> dict:
    """Remember one tile that failed to load.

    A later failure of the same chunk replaces the stored message. The list
    length is the number of tiles that failed, not the number of attempts.
    """
    entry = {
        "chunk_index": int(chunk["index"]),
        "row": int(chunk["row"]),
        "column": int(chunk["column"]),
        "division": chunk["division"],
        "roi": {
            "x": int(chunk["roi"]["x"]),
            "y": int(chunk["roi"]["y"]),
            "width": int(chunk["roi"]["width"]),
            "height": int(chunk["roi"]["height"]),
        },
        "error": f"{type(error).__name__}: {error}",
    }
    errors = document["errors"]
    for index, existing in enumerate(errors):
        if (
            existing.get("chunk_index") == entry["chunk_index"]
            and existing.get("division") == entry["division"]
        ):
            errors[index] = entry
            return entry
    errors.append(entry)
    return entry


def load_tile_errors(path: str, source: str) -> dict:
    """Load a tile-error document, or an empty one when the file is absent."""
    if not os.path.isfile(path):
        return new_tile_errors(source)
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or not isinstance(document.get("errors"), list):
        raise ValueError(f"{path} is not a tile-error document")
    document.setdefault("source", os.path.abspath(source))
    return document


def save_tile_errors(path: str, document: dict) -> None:
    """Rewrite the tile-error document."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=4)
        handle.write("\n")
