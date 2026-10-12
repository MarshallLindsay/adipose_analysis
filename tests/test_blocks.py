"""Grouping, stitching, and hit testing for 3×3 chunk blocks."""

import numpy as np

from gui.blocks import (
    block_anchor,
    block_bounds,
    chunk_local_point,
    compose_block,
    group_blocks,
    pasted_members,
)
from gui.clicks import record_click
from utils import plan_czi_chunks


def _grid(rows, columns, size=10, x_end=None, y_end=None):
    metadata = {
        "geometry": {
            "dimensions": {
                "X": {"start": 0, "end": columns * size if x_end is None else x_end},
                "Y": {"start": 0, "end": rows * size if y_end is None else y_end},
            }
        },
        "subblocks": {
            "layer0": {
                "tile_size": {"width": size, "height": size},
                "nominal_stride_px": {"x": size, "y": size},
            },
            "levels": [{"zoom": 1}],
        },
    }
    return plan_czi_chunks(metadata, division="stride")


def _shape(members):
    rows = {chunk["row"] for chunk in members}
    columns = {chunk["column"] for chunk in members}
    return len(rows), len(columns)


def test_blocks_follow_row_major_order_and_keep_the_short_edges():
    """Five columns and five rows are 3+2 on each axis.

    That is a full 3×3, a 3×2 right edge, a 2×3 bottom edge, and a 2×2 corner.
    """
    chunks = _grid(5, 5)
    blocks = group_blocks(chunks)

    assert [_shape(members) for members in blocks] == [(3, 3), (3, 2), (2, 3), (2, 2)]
    assert [block_anchor(members)["index"] for members in blocks] == [0, 3, 15, 18]
    assert blocks[1] == sorted(blocks[1], key=lambda chunk: chunk["index"])
    assert {(chunk["row"], chunk["column"]) for chunk in blocks[3]} == {
        (3, 3),
        (3, 4),
        (4, 3),
        (4, 4),
    }


def test_compose_places_each_array_and_a_hole_is_not_hittable():
    chunks = _grid(3, 3, size=10)
    members = group_blocks(chunks)[0]
    pasted = {}
    for chunk in members:
        if (chunk["row"], chunk["column"]) == (1, 1):
            continue
        pasted[chunk["index"]] = np.full((10, 10), chunk["index"] + 1, dtype=np.uint8)

    image = compose_block(members, pasted)
    origin_x, origin_y, width, height = block_bounds(members)
    shown = pasted_members(members, pasted)

    assert (origin_x, origin_y, width, height) == (0, 0, 30, 30)
    assert image.shape == (30, 30)
    assert image[0, 0] == 1
    assert image[5, 15] == pasted[1][0, 0]
    assert image[15, 15] == 0
    assert chunk_local_point(shown, origin_x, origin_y, 15, 15) is None

    on_edge = chunk_local_point(shown, origin_x, origin_y, 10, 5)
    inside = chunk_local_point(shown, origin_x, origin_y, 9.9, 5)
    assert (on_edge[0]["row"], on_edge[0]["column"]) == (0, 1)
    assert (inside[0]["row"], inside[0]["column"]) == (0, 0)
    assert record_click(on_edge[0], on_edge[1], on_edge[2])["chunk_x"] == 0
    assert record_click(on_edge[0], on_edge[1], on_edge[2])["chunk_y"] == 5
    assert record_click(inside[0], inside[1], inside[2])["chunk_x"] == 9


def test_a_clipped_edge_chunk_keeps_its_own_size():
    chunks = _grid(1, 3, size=10, x_end=25)
    members = group_blocks(chunks)[0]
    pasted = {
        chunk["index"]: np.full(
            (chunk["roi"]["height"], chunk["roi"]["width"]),
            chunk["index"] + 1,
            dtype=np.uint8,
        )
        for chunk in members
    }

    image = compose_block(members, pasted)

    assert [chunk["roi"]["width"] for chunk in members] == [10, 10, 5]
    assert image.shape == (10, 25)
    assert image[0, 24] == 3
    assert int(image[:, 20:].max()) == 3
    assert int(image[:, :20].max()) == 2
