"""Click positions on a CZI chunk, stored so they can be matched back to the raw image."""

import json
import math
import os


CLICKS_FILENAME = "clicks.json"


def clicks_path(results_directory: str) -> str:
    """Path of the click file for one results directory."""
    return os.path.join(results_directory, CLICKS_FILENAME)


def new_clicks(source: str) -> dict:
    """An empty click document for one CZI file."""
    return {"source": os.path.abspath(source), "clicks": []}


def record_click(chunk: dict, chunk_x: float, chunk_y: float) -> dict | None:
    """Register a click on one chunk, or return None when it misses the image.

    ``chunk_x`` and ``chunk_y`` are pixmap coordinates whose origin is the
    top-left of the chunk. The pixel that contains the point is stored, and
    ``image_x`` / ``image_y`` place that pixel on the layer-0 canvas.
    """
    pixel_x = _pixel_index(chunk_x)
    pixel_y = _pixel_index(chunk_y)
    if pixel_x is None or pixel_y is None:
        return None

    roi = chunk["roi"]
    origin_x = int(roi["x"])
    origin_y = int(roi["y"])
    width = int(roi["width"])
    height = int(roi["height"])
    if pixel_x < 0 or pixel_y < 0 or pixel_x >= width or pixel_y >= height:
        return None

    return {
        "chunk_index": int(chunk["index"]),
        "row": int(chunk["row"]),
        "column": int(chunk["column"]),
        "division": chunk["division"],
        "roi": {
            "x": origin_x,
            "y": origin_y,
            "width": width,
            "height": height,
        },
        "chunk_x": pixel_x,
        "chunk_y": pixel_y,
        "image_x": origin_x + pixel_x,
        "image_y": origin_y + pixel_y,
    }


def clicks_for_chunk(document: dict, chunk_index: int, division: str) -> list[dict]:
    """Clicks that belong to one chunk of one division."""
    return [
        click
        for click in document["clicks"]
        if click.get("chunk_index") == chunk_index and click.get("division") == division
    ]


def clear_chunk_clicks(document: dict, chunk_index: int, division: str) -> int:
    """Remove clicks for one chunk of one division. Return how many were removed."""
    kept = [
        click
        for click in document["clicks"]
        if click.get("chunk_index") != chunk_index or click.get("division") != division
    ]
    removed = len(document["clicks"]) - len(kept)
    document["clicks"] = kept
    return removed


def clear_file_clicks(document: dict) -> int:
    """Remove every click. The source path is kept. Return how many were removed."""
    removed = len(document["clicks"])
    document["clicks"] = []
    return removed


def index_of_click_at(
    document: dict,
    chunk_index: int,
    division: str,
    chunk_x: float,
    chunk_y: float,
    radius: float,
) -> int | None:
    """Index of the dot a point lands on, or None when it misses every dot.

    Each dot is a circle of ``radius`` centered on its pixel. When the point
    lands on more than one dot, the last placed click is the one returned.
    """
    point_x = float(chunk_x)
    point_y = float(chunk_y)
    reach = float(radius)
    if (
        not math.isfinite(point_x)
        or not math.isfinite(point_y)
        or not math.isfinite(reach)
        or reach < 0
    ):
        return None

    reach_squared = reach * reach
    clicks = document["clicks"]
    for index in range(len(clicks) - 1, -1, -1):
        click = clicks[index]
        if click.get("chunk_index") != chunk_index or click.get("division") != division:
            continue
        center_x = click["chunk_x"] + 0.5
        center_y = click["chunk_y"] + 0.5
        dx = point_x - center_x
        dy = point_y - center_y
        if dx * dx + dy * dy <= reach_squared:
            return index
    return None


def load_clicks(path: str, source: str) -> dict:
    """Load a click document, or an empty one when the file is absent."""
    if not os.path.isfile(path):
        return new_clicks(source)
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or not isinstance(document.get("clicks"), list):
        raise ValueError(f"{path} is not a clicks document")
    document.setdefault("source", os.path.abspath(source))
    return document


def save_clicks(path: str, document: dict) -> None:
    """Rewrite the click document. The chunk images are not modified."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=4)
        handle.write("\n")


def _pixel_index(value: float) -> int | None:
    """Pixel that contains a pixmap coordinate. The pixel covers ``[i, i + 1)``."""
    number = float(value)
    if not math.isfinite(number):
        return None
    return math.floor(number)
