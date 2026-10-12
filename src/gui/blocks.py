"""Non-overlapping 3×3 blocks of layer-0 chunks."""

from gui.minimap import chunk_at_point


BLOCK_SIZE = 3


def block_key(chunk: dict) -> tuple[int, int]:
    """Block row and column that contain this chunk."""
    return int(chunk["row"]) // BLOCK_SIZE, int(chunk["column"]) // BLOCK_SIZE


def group_blocks(chunks: list[dict]) -> list[list[dict]]:
    """Group chunks into non-overlapping 3×3 blocks, in row-major order.

    The anchor of a block is its lowest ``index``. A block against the right
    or bottom edge has fewer than nine chunks.
    """
    grouped: dict[tuple[int, int], list[dict]] = {}
    for chunk in chunks:
        grouped.setdefault(block_key(chunk), []).append(chunk)
    blocks = []
    for key in sorted(grouped):
        members = sorted(grouped[key], key=lambda item: int(item["index"]))
        blocks.append(members)
    return blocks


def block_anchor(members: list[dict]) -> dict:
    """Chunk that identifies the block. It has the lowest index."""
    return min(members, key=lambda item: int(item["index"]))


def block_containing(chunks: list[dict], chunk_index: int) -> list[dict] | None:
    """Members of the block that contains ``chunk_index``, or None."""
    wanted = int(chunk_index)
    for members in group_blocks(chunks):
        if any(int(member["index"]) == wanted for member in members):
            return members
    return None


def block_list_index(blocks: list[list[dict]], chunk_index: int) -> int | None:
    """Position of the block that contains ``chunk_index``."""
    wanted = int(chunk_index)
    for index, members in enumerate(blocks):
        if any(int(member["index"]) == wanted for member in members):
            return index
    return None


def block_neighborhood(
    chunks: list[dict],
    block_row: int,
    block_column: int,
    radius: int = 1,
) -> list[dict]:
    """Chunks in blocks within ``radius`` of the given block.

    The current block is included. A radius of one reaches the surrounding
    blocks, which is up to a 9×9 of the original chunks.
    """
    center_row = int(block_row)
    center_column = int(block_column)
    reach = int(radius)
    return [
        chunk
        for chunk in chunks
        if abs(int(chunk["row"]) // BLOCK_SIZE - center_row) <= reach
        and abs(int(chunk["column"]) // BLOCK_SIZE - center_column) <= reach
    ]


def block_bounds(members: list[dict]) -> tuple[int, int, int, int]:
    """Union of every member ROI, as ``(x, y, width, height)``.

    Cells that are left blank still occupy their place in this rectangle.
    """
    if not members:
        raise ValueError("block bounds require at least one chunk")
    x0 = min(int(chunk["roi"]["x"]) for chunk in members)
    y0 = min(int(chunk["roi"]["y"]) for chunk in members)
    x1 = max(int(chunk["roi"]["x"]) + int(chunk["roi"]["width"]) for chunk in members)
    y1 = max(int(chunk["roi"]["y"]) + int(chunk["roi"]["height"]) for chunk in members)
    return x0, y0, x1 - x0, y1 - y0


def pasted_members(members: list[dict], pasted: dict) -> list[dict]:
    """Members whose index is present in ``pasted``."""
    return [chunk for chunk in members if int(chunk["index"]) in pasted]


def compose_block(members: list[dict], pasted: dict):
    """Stitch pasted arrays onto the union of ``members``.

    ``pasted`` maps a chunk index to the array decoded for that chunk. An
    index that is absent stays 0, so a hole keeps its place. Each array is
    placed at its ROI origin. A clipped edge chunk keeps the size of the
    array that was read for it.
    """
    import numpy as np

    origin_x, origin_y, width, height = block_bounds(members)
    arrays = [np.asarray(array) for array in pasted.values()]
    if not arrays:
        return np.zeros((height, width), dtype=np.uint8)
    sample = arrays[0]
    if sample.ndim == 2:
        canvas = np.zeros((height, width), dtype=sample.dtype)
    elif sample.ndim == 3:
        canvas = np.zeros((height, width, sample.shape[2]), dtype=sample.dtype)
    else:
        raise ValueError(f"cannot stitch an array with shape {sample.shape}")
    for chunk in members:
        array = pasted.get(int(chunk["index"]))
        if array is None:
            continue
        array = np.asarray(array)
        roi = chunk["roi"]
        left = int(roi["x"]) - origin_x
        top = int(roi["y"]) - origin_y
        view_h = min(int(array.shape[0]), height - top)
        view_w = min(int(array.shape[1]), width - left)
        if view_h <= 0 or view_w <= 0:
            continue
        canvas[top : top + view_h, left : left + view_w] = array[:view_h, :view_w]
    return canvas


def chunk_local_point(
    members: list[dict],
    origin_x: int,
    origin_y: int,
    composite_x: float,
    composite_y: float,
):
    """Chunk and chunk-local point under one composite pixel, or None.

    ``members`` are the cells that were pasted. A hole is not hittable. The
    shared edge of two cells belongs to the cell that starts there.
    """
    image_x = int(origin_x) + float(composite_x)
    image_y = int(origin_y) + float(composite_y)
    chunk = chunk_at_point(members, image_x, image_y)
    if chunk is None:
        return None
    local_x = image_x - int(chunk["roi"]["x"])
    local_y = image_y - int(chunk["roi"]["y"])
    return chunk, local_x, local_y
