"""Polygon of interest on one CZI slide, stored in layer-0 coordinates."""

import json
import math
import os


REGION_FILENAME = "region.json"
_EPS = 1e-6


def region_path(results_directory: str) -> str:
    """Path of the region file for one results directory."""
    return os.path.join(results_directory, REGION_FILENAME)


def new_region(source: str, zoom: float) -> dict:
    """An approved region document for one CZI file. Points are filled by the caller."""
    return {
        "source": os.path.abspath(source),
        "zoom": float(zoom),
        "approved": True,
        "points": [],
    }


def load_region(path: str, source: str) -> dict | None:
    """Load a region document, or None when the file is absent."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not _is_region(document):
        raise ValueError(f"{path} is not a region document")
    document.setdefault("source", os.path.abspath(source))
    return document


def save_region(path: str, document: dict) -> None:
    """Rewrite the region document."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=4)
        handle.write("\n")


def index_of_point_near(points, x: float, y: float, radius: float) -> int | None:
    """Index of the vertex a point lands on, or None when it misses every vertex.

    ``points`` are ``(x, y)`` in the same space as the query. Each vertex is a
    circle of ``radius``. When the point lands on more than one vertex, the
    last placed one is returned.
    """
    point_x = float(x)
    point_y = float(y)
    reach = float(radius)
    if (
        not math.isfinite(point_x)
        or not math.isfinite(point_y)
        or not math.isfinite(reach)
        or reach < 0
    ):
        return None
    reach_squared = reach * reach
    for index in range(len(points) - 1, -1, -1):
        vertex_x, vertex_y = points[index]
        dx = point_x - float(vertex_x)
        dy = point_y - float(vertex_y)
        if dx * dx + dy * dy <= reach_squared:
            return index
    return None


def roi_intersects_polygon(roi: dict, points: list[dict]) -> bool:
    """True when any part of the tile rectangle meets the closed polygon.

    ``points`` are layer-0 ``{image_x, image_y}`` vertices in click order.
    Contact on the boundary counts. Fewer than three points is not a polygon.
    """
    polygon = [_layer0_xy(point) for point in points]
    if len(polygon) < 3:
        return False
    if any(_point_in_closed_roi(x, y, roi) for x, y in polygon):
        return True
    corners = _roi_corners(roi)
    if any(point_in_polygon(x, y, polygon) for x, y in corners):
        return True
    count = len(polygon)
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        for edge in _roi_edges(corners):
            if _segments_intersect(ax, ay, bx, by, *edge):
                return True
    return False


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    """True when ``(x, y)`` is inside or on the boundary of a closed polygon."""
    count = len(polygon)
    if count < 3:
        return False
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        if _point_on_segment(x, y, ax, ay, bx, by):
            return True
    inside = False
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        if (ay > y) == (by > y):
            continue
        x_at = ax + (bx - ax) * (y - ay) / (by - ay)
        if x < x_at:
            inside = not inside
    return inside


def _layer0_xy(point: dict) -> tuple[float, float]:
    return float(point["image_x"]), float(point["image_y"])


def _point_in_closed_roi(x: float, y: float, roi: dict) -> bool:
    x0 = float(roi["x"])
    y0 = float(roi["y"])
    return x0 <= x <= x0 + float(roi["width"]) and y0 <= y <= y0 + float(roi["height"])


def _roi_corners(roi: dict) -> list[tuple[float, float]]:
    x0 = float(roi["x"])
    y0 = float(roi["y"])
    x1 = x0 + float(roi["width"])
    y1 = y0 + float(roi["height"])
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _roi_edges(corners: list[tuple[float, float]]):
    count = len(corners)
    for index in range(count):
        ax, ay = corners[index]
        bx, by = corners[(index + 1) % count]
        yield ax, ay, bx, by


def _cross(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _sgn(value: float) -> int:
    if value > _EPS:
        return 1
    if value < -_EPS:
        return -1
    return 0


def _point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> bool:
    if abs(_cross(ax, ay, bx, by, px, py)) > _EPS:
        return False
    return (
        min(ax, bx) - _EPS <= px <= max(ax, bx) + _EPS
        and min(ay, by) - _EPS <= py <= max(ay, by) + _EPS
    )


def _segments_intersect(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    o1 = _sgn(_cross(ax, ay, bx, by, cx, cy))
    o2 = _sgn(_cross(ax, ay, bx, by, dx, dy))
    o3 = _sgn(_cross(cx, cy, dx, dy, ax, ay))
    o4 = _sgn(_cross(cx, cy, dx, dy, bx, by))
    if o1 == 0 and _point_on_segment(cx, cy, ax, ay, bx, by):
        return True
    if o2 == 0 and _point_on_segment(dx, dy, ax, ay, bx, by):
        return True
    if o3 == 0 and _point_on_segment(ax, ay, cx, cy, dx, dy):
        return True
    if o4 == 0 and _point_on_segment(bx, by, cx, cy, dx, dy):
        return True
    return o1 * o2 < 0 and o3 * o4 < 0


def _is_region(document) -> bool:
    if not isinstance(document, dict):
        return False
    zoom = document.get("zoom")
    if isinstance(zoom, bool) or not isinstance(zoom, (int, float)):
        return False
    if not isinstance(document.get("points"), list):
        return False
    for point in document["points"]:
        if not isinstance(point, dict):
            return False
        if not _is_coordinate(point.get("image_x")) or not _is_coordinate(point.get("image_y")):
            return False
    return isinstance(document.get("approved"), bool)


def _is_coordinate(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
