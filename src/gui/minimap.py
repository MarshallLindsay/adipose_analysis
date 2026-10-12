"""The 3x3 of tiles around the one on screen, mapped onto the slide overview."""

import math

from utils import layer0_point_to_overview


def neighbor_chunks(chunks: list[dict], row: int, column: int) -> list[dict]:
    """Chunks whose row and column are within 1 of the current tile.

    The current tile is included. Tiles past the edge of the grid are omitted,
    so a corner has four chunks and a middle tile on a larger grid has nine.
    """
    center_row = int(row)
    center_column = int(column)
    return [
        chunk
        for chunk in chunks
        if abs(int(chunk["row"]) - center_row) <= 1
        and abs(int(chunk["column"]) - center_column) <= 1
    ]


def overview_crop(
    bounds: dict,
    overview_size: tuple[int, int],
    chunks: list[dict],
) -> tuple[int, int, int, int]:
    """Overview pixel rect covering these chunks, as ``(x, y, width, height)``.

    The rect is clipped to the overview image. A shared edge between abutting
    tiles is included once, on the tile that starts there.
    """
    if not chunks:
        raise ValueError("overview crop requires at least one chunk")
    image_width, image_height = int(overview_size[0]), int(overview_size[1])
    if image_width <= 0 or image_height <= 0:
        raise ValueError("overview crop requires a positive image")

    x0 = min(int(chunk["roi"]["x"]) for chunk in chunks)
    y0 = min(int(chunk["roi"]["y"]) for chunk in chunks)
    x1 = max(int(chunk["roi"]["x"]) + int(chunk["roi"]["width"]) for chunk in chunks)
    y1 = max(int(chunk["roi"]["y"]) + int(chunk["roi"]["height"]) for chunk in chunks)
    overview_x0, overview_y0 = layer0_point_to_overview(x0, y0, bounds, image_width, image_height)
    overview_x1, overview_y1 = layer0_point_to_overview(x1, y1, bounds, image_width, image_height)
    left = max(0, math.floor(min(overview_x0, overview_x1)))
    top = max(0, math.floor(min(overview_y0, overview_y1)))
    right = min(image_width, math.ceil(max(overview_x0, overview_x1)))
    bottom = min(image_height, math.ceil(max(overview_y0, overview_y1)))
    if right <= left:
        right = min(image_width, left + 1)
    if bottom <= top:
        bottom = min(image_height, top + 1)
    return left, top, right - left, bottom - top


def chunk_at_point(chunks: list[dict], image_x: float, image_y: float) -> dict | None:
    """Chunk whose ROI contains the layer-0 point, or None when it misses.

    Each ROI covers ``[x, x + width)`` and ``[y, y + height)``. A point on the
    shared edge of two abutting tiles belongs to the tile that starts there.
    """
    x = float(image_x)
    y = float(image_y)
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    for chunk in chunks:
        roi = chunk["roi"]
        origin_x = int(roi["x"])
        origin_y = int(roi["y"])
        within_x = origin_x <= x < origin_x + int(roi["width"])
        within_y = origin_y <= y < origin_y + int(roi["height"])
        if within_x and within_y:
            return chunk
    return None
