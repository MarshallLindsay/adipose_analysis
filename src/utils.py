import json
import math
import os
from collections import Counter

##############
# File and directory utilities
##############

def get_file_paths(path_data, file_extension) -> list[str]:
    """
    Get the file paths of the files in the data directory.
    """
    return [os.path.join(path_data, f) for f in os.listdir(path_data) if f.endswith(file_extension)]

def get_num_files_extension(path_data, file_extension) -> int:
    """
    Get the number of files in the data directory with the given file extension.
    """
    return len(get_file_paths(path_data, file_extension))

def create_directory(path_directory) -> str:
    """
    Create a directory if it doesn't exist.
    """
    if not os.path.exists(path_directory):
        os.makedirs(path_directory)
    return path_directory

def inspect_input_data_directory(path_data, file_extension) -> tuple[int, list[str]]:
    """
    Inspect the input data directory and return the number of files and their paths.
    """
    return get_num_files_extension(path_data, file_extension), get_file_paths(path_data, file_extension)

def create_directories_for_results(path_results, paths) -> list[str]:
    """
    Create a directory for each path in the list.
    """
    output_paths = []
    for path in paths:
        output_path = create_directory(os.path.join(path_results, os.path.basename(path)))
        output_paths.append(output_path)
    return output_paths

# Bytes per pixel for the types pylibCZIrw reports. Bgr pixel types already
# include every color component, so a Bgr24 plane is 3 bytes per pixel.
_BYTES_PER_PIXEL = {
    "Gray8": 1,
    "Gray16": 2,
    "Gray32Float": 4,
    "Bgr24": 3,
    "Bgr48": 6,
    "Bgr96Float": 12,
}


def _text(node):
    """Return the text of an xmltodict node, unwrapping a ``#text`` element."""
    if isinstance(node, dict) and "#text" in node:
        return node["#text"]
    return node


def _dig(mapping, *keys):
    """Walk nested dicts, returning None when any key is missing."""
    current = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
        if current is None:
            return None
    return current


def _as_list(value) -> list:
    """Normalize an xmltodict node that is either one dict or a list of them."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _maybe_int(value) -> int | None:
    text = _text(value)
    if isinstance(text, bool) or text is None:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _maybe_float(value) -> float | None:
    text = _text(value)
    if isinstance(text, bool) or text is None:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _maybe_bool(value) -> bool | None:
    text = _text(value)
    if isinstance(text, bool):
        return text
    if not isinstance(text, str):
        return None
    lowered = text.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def _pair(value) -> dict | None:
    """Parse a ``"x,y"`` string into floats."""
    text = _text(value)
    if not isinstance(text, str) or "," not in text:
        return None
    left, right = text.split(",", 1)
    x = _maybe_float(left)
    y = _maybe_float(right)
    if x is None or y is None:
        return None
    return {"x": x, "y": y}


def _find_all(obj, predicate) -> list:
    """Return every nested dict or list node for which ``predicate`` is true."""
    found = []
    stack = [obj]
    while stack:
        current = stack.pop()
        if predicate(current):
            found.append(current)
        if isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return found


def _enum_name(value) -> str:
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name
    return str(value).rsplit(".", 1)[-1]


def _rect_dict(rect) -> dict:
    return {
        "x": int(rect.x),
        "y": int(rect.y),
        "width": int(rect.w),
        "height": int(rect.h),
    }


def _dimension_ranges(bounding_box: dict) -> dict:
    """Convert reader ranges to ``{dim: {start, end}}``.

    ``end`` is exclusive for every axis the reader reports, including X and Y.
    """
    return {
        dimension: {"start": int(start), "end": int(end)}
        for dimension, (start, end) in bounding_box.items()
    }


def _uncompressed_plane_bytes(width: int, height: int, pixel_types: dict) -> int | None:
    total = 0
    for pixel_type in pixel_types.values():
        bytes_per_pixel = _BYTES_PER_PIXEL.get(pixel_type)
        if bytes_per_pixel is None:
            return None
        total += width * height * bytes_per_pixel
    return total


def _size_counts(counter: Counter) -> list[dict]:
    return [
        {"width": int(width), "height": int(height), "count": int(count)}
        for (width, height), count in counter.most_common()
    ]


def _pitch_stats(steps: list[int]) -> dict | None:
    if not steps:
        return None
    ordered = sorted(steps)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[midpoint]
    else:
        median = int(round((ordered[midpoint - 1] + ordered[midpoint]) / 2))
    return {
        "min": ordered[0],
        "max": ordered[-1],
        "median": median,
        "mode": Counter(steps).most_common(1)[0][0],
    }


def _grid_residuals(values: list[int], stride: int | None) -> dict | None:
    """Offset of each position from a regular grid anchored at the minimum."""
    if not values or stride is None or stride == 0:
        return None
    origin = min(values)
    offsets = [
        int(value - (origin + round((value - origin) / stride) * stride))
        for value in values
    ]
    return {"min": min(offsets), "max": max(offsets)}


def _spread(groups: list[list[int]]) -> dict | None:
    if not groups:
        return None
    spreads = [max(group) - min(group) for group in groups]
    return {"min": min(spreads), "max": max(spreads)}


def cluster_positions(values: list[int], gap: float) -> list[list[int]]:
    """Group positions that sit within ``gap`` of their neighbor.

    Positions are sorted first. A new group starts wherever consecutive
    positions differ by more than ``gap``. Use a gap larger than stage jitter
    and smaller than the tile stride.
    """
    if not values:
        return []
    ordered = sorted(values)
    groups = [[ordered[0]]]
    for value in ordered[1:]:
        if value - groups[-1][-1] > gap:
            groups.append([value])
        else:
            groups[-1].append(value)
    return groups


def summarize_layer0_tiles(
    tiles: list[tuple[int, int, int, int]],
    nominal_overlap: float | None = None,
) -> dict:
    """Summarize a layer-0 mosaic from ``(x, y, width, height)`` tile origins.

    Columns and rows are clusters of origins. The cluster gap is one quarter of
    the modal tile size, which separates about 10% overlap from the tens-of-pixels
    stage jitter on these slides. Measured stride is the median center-to-center
    pitch. When ``nominal_overlap`` is set (0.1 means 10%), residuals are measured
    against that designed stride instead of the median pitch.
    """
    summary = {
        "count": len(tiles),
        "tile_size": None,
        "tile_sizes": [],
        "columns": 0,
        "rows": 0,
        "max_tiles_per_cell": 0,
        "cluster_gap_px": None,
        "within_column_spread_px": None,
        "within_row_spread_px": None,
        "pitch_px": {"x": None, "y": None},
        "measured_stride_px": {"x": None, "y": None},
        "measured_overlap_px": {"x": None, "y": None},
        "nominal_stride_px": None,
        "nominal_overlap_px": None,
        "occupied_fraction": None,
        "grid_residual_px": None,
    }
    if not tiles:
        return summary

    size_counter = Counter((int(width), int(height)) for _x, _y, width, height in tiles)
    summary["tile_sizes"] = _size_counts(size_counter)
    tile_w, tile_h = size_counter.most_common(1)[0][0]
    summary["tile_size"] = {"width": int(tile_w), "height": int(tile_h)}

    xs = [int(x) for x, _y, _w, _h in tiles]
    ys = [int(y) for _x, y, _w, _h in tiles]
    gap_x = max(1, int(tile_w * 0.25))
    gap_y = max(1, int(tile_h * 0.25))
    x_groups = cluster_positions(xs, gap_x)
    y_groups = cluster_positions(ys, gap_y)
    summary["columns"] = len(x_groups)
    summary["rows"] = len(y_groups)
    summary["cluster_gap_px"] = {"x": gap_x, "y": gap_y}
    summary["within_column_spread_px"] = _spread(x_groups)
    summary["within_row_spread_px"] = _spread(y_groups)

    x_index = {value: index for index, group in enumerate(x_groups) for value in group}
    y_index = {value: index for index, group in enumerate(y_groups) for value in group}
    per_cell = Counter((x_index[x], y_index[y]) for x, y in zip(xs, ys))
    summary["max_tiles_per_cell"] = max(per_cell.values())
    if x_groups and y_groups:
        summary["occupied_fraction"] = len(per_cell) / (len(x_groups) * len(y_groups))

    def axis_pitch(groups: list[list[int]]) -> dict | None:
        if len(groups) < 2:
            return None
        centers = [sum(group) / len(group) for group in groups]
        steps = [int(round(right - left)) for left, right in zip(centers, centers[1:])]
        return _pitch_stats(steps)

    pitch_x = axis_pitch(x_groups)
    pitch_y = axis_pitch(y_groups)
    summary["pitch_px"] = {"x": pitch_x, "y": pitch_y}
    stride_x = None if pitch_x is None else pitch_x["median"]
    stride_y = None if pitch_y is None else pitch_y["median"]
    summary["measured_stride_px"] = {"x": stride_x, "y": stride_y}
    summary["measured_overlap_px"] = {
        "x": None if stride_x is None else int(tile_w) - stride_x,
        "y": None if stride_y is None else int(tile_h) - stride_y,
    }

    reference_x = stride_x
    reference_y = stride_y
    if nominal_overlap is not None:
        nominal_x = int(round(tile_w * (1 - nominal_overlap)))
        nominal_y = int(round(tile_h * (1 - nominal_overlap)))
        summary["nominal_stride_px"] = {"x": nominal_x, "y": nominal_y}
        summary["nominal_overlap_px"] = {
            "x": int(tile_w) - nominal_x,
            "y": int(tile_h) - nominal_y,
        }
        reference_x = nominal_x
        reference_y = nominal_y

    residual_x = _grid_residuals(xs, reference_x)
    residual_y = _grid_residuals(ys, reference_y)
    if residual_x is not None or residual_y is not None:
        summary["grid_residual_px"] = {
            "x": residual_x,
            "y": residual_y,
            "reference_stride_px": {"x": reference_x, "y": reference_y},
        }
    return summary


def get_czi_geometry(czidoc) -> dict:
    """Read canvas size, dimension ranges, and pixel types from reader statistics.

    Does not decode pixels. Layer 0 is the full-resolution canvas. Its origin is
    often not ``(0, 0)``.
    """
    layer0 = _rect_dict(czidoc.total_bounding_rectangle_no_pyramid)
    pixel_types = {
        int(index): pixel_type for index, pixel_type in czidoc.pixel_types.items()
    }
    scenes = []
    scenes_error = None
    try:
        for index, rect in czidoc.scenes_bounding_rectangle_no_pyramid.items():
            scene = _rect_dict(rect)
            scene["index"] = int(index)
            scenes.append(scene)
    except Exception as exc:
        scenes_error = str(exc)

    return {
        "layer0": layer0,
        "all_layers": _rect_dict(czidoc.total_bounding_rectangle),
        "dimensions": _dimension_ranges(czidoc.total_bounding_box_no_pyramid),
        "pixel_types": pixel_types,
        "scenes": scenes,
        "scenes_error": scenes_error,
        "uncompressed_layer0_bytes": _uncompressed_plane_bytes(
            layer0["width"], layer0["height"], pixel_types
        ),
    }


def get_czi_document_info(metadata: dict) -> dict:
    """Read document, image-size, and acquisition fields from parsed CZI XML."""
    information = _dig(metadata, "ImageDocument", "Metadata", "Information") or {}
    image = information.get("Image") or {}
    application = information.get("Application") or {}
    document = information.get("Document") or {}
    experiment = _dig(metadata, "ImageDocument", "Metadata", "Experiment") or {}
    dimensions = image.get("Dimensions") or {}
    sizes = {
        key.removeprefix("Size"): _maybe_int(value)
        for key, value in image.items()
        if key.startswith("Size")
    }
    axis_orientation = {}
    for axis in ("X", "Y", "Z"):
        orientation = _maybe_int(_dig(dimensions, axis, "AxisOrientation"))
        if orientation is not None:
            axis_orientation[axis] = orientation

    return {
        "original_image_name": experiment.get("ImageName"),
        "software": application.get("Name"),
        "software_version": application.get("Version"),
        "creation_date": document.get("CreationDate"),
        "user": document.get("UserName"),
        "acquisition_date": image.get("AcquisitionDateAndTime"),
        "acquisition_duration": _maybe_float(image.get("AcquisitionDuration")),
        "pixel_type": image.get("PixelType"),
        "component_bit_count": _maybe_int(image.get("ComponentBitCount")),
        "compression": image.get("OriginalCompressionMethod"),
        "encoding_quality": _maybe_int(image.get("OriginalEncodingQuality")),
        "sizes": sizes,
        "axis_orientation": axis_orientation,
        "session_matrix": _text(_dig(image, "Session", "SessionMatrix")),
    }


def get_czi_scaling(metadata: dict) -> dict:
    """Read pixel scale from CZI XML.

    ``Value`` on each distance axis is meters per pixel. ``unit`` is only the
    display unit stored beside that value.
    """
    scaling = _dig(metadata, "ImageDocument", "Metadata", "Scaling") or {}
    auto = scaling.get("AutoScaling") or {}
    axes = {}
    for item in _as_list(_dig(scaling, "Items", "Distance")):
        if not isinstance(item, dict):
            continue
        axis = item.get("@Id")
        meters = _maybe_float(item.get("Value"))
        if axis is None or meters is None:
            continue
        axes[axis] = {
            "meters_per_pixel": meters,
            "micrometers_per_pixel": meters * 1e6,
            "unit": item.get("DefaultUnitFormat"),
        }
    return {
        "axes": axes,
        "type": auto.get("Type"),
        "objective_name": auto.get("ObjectiveName"),
        "camera_name": auto.get("CameraName"),
        "camera_adapter_magnification": _maybe_float(auto.get("CameraAdapterMagnification")),
        "reflector_magnification": _maybe_float(auto.get("ReflectorMagnification")),
        "camera_pixel_distance_um": _pair(auto.get("CameraPixelDistance")),
    }


def _channel_index(channel: dict, fallback: int) -> int:
    channel_id = channel.get("@Id")
    if isinstance(channel_id, str) and ":" in channel_id:
        parsed = _maybe_int(channel_id.rsplit(":", 1)[-1])
        if parsed is not None:
            return parsed
    return fallback


def get_czi_channels(metadata: dict) -> list[dict]:
    """Read per-channel acquisition settings from CZI XML."""
    channels = _as_list(
        _dig(
            metadata,
            "ImageDocument",
            "Metadata",
            "Information",
            "Image",
            "Dimensions",
            "Channels",
            "Channel",
        )
    )
    records = []
    for fallback, channel in enumerate(channels):
        if not isinstance(channel, dict):
            continue
        light = _dig(channel, "LightSourcesSettings", "LightSourceSettings") or {}
        records.append(
            {
                "index": _channel_index(channel, fallback),
                "id": channel.get("@Id"),
                "name": channel.get("@Name"),
                "color": channel.get("Color"),
                "fluor": channel.get("Fluor"),
                "exposure_time": _maybe_float(channel.get("ExposureTime")),
                "reflector": channel.get("Reflector"),
                "condenser_contrast": channel.get("CondenserContrast"),
                "illumination_type": channel.get("IlluminationType"),
                "contrast_method": channel.get("ContrastMethod"),
                "pixel_type": channel.get("PixelType"),
                "component_bit_count": _maybe_int(channel.get("ComponentBitCount")),
                "acquisition_mode": channel.get("AcquisitionMode"),
                "binning": _text(_dig(channel, "DetectorSettings", "Binning")),
                "lamp_intensity": _text(light.get("Intensity")),
            }
        )
    return records


def get_czi_instrument(metadata: dict) -> dict:
    """Read microscope, objective, and detector identity from CZI XML."""
    instrument = _dig(metadata, "ImageDocument", "Metadata", "Information", "Instrument") or {}
    objective_settings = (
        _dig(
            metadata,
            "ImageDocument",
            "Metadata",
            "Information",
            "Image",
            "ObjectiveSettings",
        )
        or {}
    )
    microscopes = []
    for scope in _as_list(_dig(instrument, "Microscopes", "Microscope")):
        if not isinstance(scope, dict):
            continue
        microscopes.append(
            {
                "id": scope.get("@Id"),
                "name": scope.get("@Name"),
                "type": scope.get("Type"),
                "user_defined_name": scope.get("UserDefinedName"),
            }
        )
    objectives = []
    for objective in _as_list(_dig(instrument, "Objectives", "Objective")):
        if not isinstance(objective, dict):
            continue
        objectives.append(
            {
                "id": objective.get("@Id"),
                "name": objective.get("@Name"),
                "lens_na": _maybe_float(objective.get("LensNA")),
                "nominal_magnification": _maybe_float(objective.get("NominalMagnification")),
                "working_distance": _maybe_float(objective.get("WorkingDistance")),
                "immersion": objective.get("Immersion"),
            }
        )
    detectors = []
    for detector in _as_list(_dig(instrument, "Detectors", "Detector")):
        if not isinstance(detector, dict):
            continue
        detectors.append(
            {
                "id": detector.get("@Id"),
                "name": detector.get("@Name"),
                "model": _text(_dig(detector, "Manufacturer", "Model")),
            }
        )
    return {
        "microscopes": microscopes,
        "objectives": objectives,
        "detectors": detectors,
        "objective_settings": {
            "refractive_index": _maybe_float(objective_settings.get("RefractiveIndex")),
            "medium": objective_settings.get("Medium"),
        },
    }


def _matches_recorded_detector(camera_id: str, detectors: list[dict]) -> bool:
    """True when a hardware id belongs to a detector named in the image metadata."""
    for detector in detectors:
        for token in (detector.get("model"), detector.get("name"), detector.get("id")):
            if token and str(token) in camera_id:
                return True
    return False


def get_czi_camera_settings(metadata: dict) -> dict | None:
    """Read white balance and shading for the camera that acquired the image.

    CZI hardware pools can list unused cameras. Prefer the entry whose id
    matches the detector recorded on the image.
    """
    detectors = get_czi_instrument(metadata)["detectors"]
    matches = _find_all(
        metadata,
        lambda node: isinstance(node, dict) and "WhiteBalance" in node and node.get("@Id"),
    )
    if not matches:
        return None
    camera = next(
        (node for node in matches if _matches_recorded_detector(str(node.get("@Id")), detectors)),
        None,
    )
    if camera is None:
        camera = matches[0]
    return {
        "id": camera.get("@Id"),
        "white_balance": _text(camera.get("WhiteBalance")),
        "shading_reference": _maybe_bool(camera.get("ShadingReference")),
        "image_orientation": _maybe_int(camera.get("ImageOrientation")),
    }


def get_czi_display_settings(metadata: dict) -> list[dict]:
    """Read per-channel display settings such as gamma."""
    channels = _as_list(
        _dig(metadata, "ImageDocument", "Metadata", "DisplaySetting", "Channels", "Channel")
    )
    records = []
    for fallback, channel in enumerate(channels):
        if not isinstance(channel, dict):
            continue
        records.append(
            {
                "index": _channel_index(channel, fallback),
                "id": channel.get("@Id"),
                "name": channel.get("@Name"),
                "gamma": _maybe_float(channel.get("Gamma")),
                "color_mode": channel.get("ColorMode"),
                "pixel_type": channel.get("PixelType"),
            }
        )
    return records


def get_czi_scenes(metadata: dict) -> list[dict]:
    """Read scene contour and pyramid description from CZI XML."""
    scenes = _as_list(
        _dig(
            metadata,
            "ImageDocument",
            "Metadata",
            "Information",
            "Image",
            "Dimensions",
            "S",
            "Scenes",
            "Scene",
        )
    )
    records = []
    for scene in scenes:
        if not isinstance(scene, dict):
            continue
        pyramid = scene.get("PyramidInfo")
        pyramid_info = None
        if isinstance(pyramid, dict):
            pyramid_info = {
                "is_sane": _maybe_bool(pyramid.get("IsSane")),
                "layers_count": _maybe_int(pyramid.get("PyramidLayersCount")),
                "is_minimal_coverage": _maybe_bool(pyramid.get("IsMinimalCoverage")),
                "minification_factor": _maybe_int(pyramid.get("MinificationFactor")),
                "minification_method": pyramid.get("MinificationMethod"),
            }
        records.append(
            {
                "index": _maybe_int(scene.get("@Index")),
                "name": scene.get("@Name"),
                "scan_mode": scene.get("ScanMode"),
                "center_position": scene.get("CenterPosition"),
                "center_um": _pair(scene.get("CenterPosition")),
                "contour_size": scene.get("ContourSize"),
                "contour_um": _pair(scene.get("ContourSize")),
                "contour_type": scene.get("ContourType"),
                "pyramid": pyramid_info,
            }
        )
    return records


def get_czi_tile_setup(metadata: dict) -> dict | None:
    """Read the acquisition tile plan (overlap, grid, physical tile size).

    This is the experiment plan, not the stored tile positions. Positions come
    from :func:`summarize_czi_subblocks`.
    """
    holders = _find_all(
        metadata,
        lambda node: isinstance(node, dict) and "Overlap" in node and "TileDimension" in node,
    )
    if not holders:
        return None
    holder = holders[0]
    tile_dimension = holder.get("TileDimension") or {}
    regions = []
    for region in _as_list(_dig(holder, "TileRegions", "TileRegion")):
        if not isinstance(region, dict):
            continue
        regions.append(
            {
                "name": region.get("@Name") or region.get("Name"),
                "columns": _maybe_int(region.get("Columns")),
                "rows": _maybe_int(region.get("Rows")),
            }
        )
    columns = regions[0]["columns"] if len(regions) == 1 else None
    rows = regions[0]["rows"] if len(regions) == 1 else None
    return {
        "overlap": _maybe_float(holder.get("Overlap")),
        "scan_mode": holder.get("PositionedRegionsScanMode"),
        "constant_tiles": _maybe_bool(holder.get("IsConstantTiles")),
        "covering_mode": holder.get("TileRegionCoveringMode"),
        "online_pyramid": _maybe_bool(holder.get("IsOnlinePyramidEnabled")),
        "tile_width_um": _maybe_float(tile_dimension.get("Width")),
        "tile_height_um": _maybe_float(tile_dimension.get("Height")),
        "columns": columns,
        "rows": rows,
        "regions": regions,
    }


def get_czi_pyramid_background(metadata: dict) -> str | None:
    """Return the pyramid filter background fill, such as ``FillWhite``."""
    filters = _find_all(
        metadata,
        lambda node: (
            isinstance(node, dict)
            and node.get("@Name") == "Pyramid"
            and "@BackgroundFillType" in node
        ),
    )
    if not filters:
        return None
    return filters[0].get("@BackgroundFillType")


def _empty_level() -> dict:
    return {
        "count": 0,
        "logical": Counter(),
        "physical": Counter(),
        "pixel_types": Counter(),
        "compression": Counter(),
        "mosaic_indexes": [],
        "x0": None,
        "y0": None,
        "x1": None,
        "y1": None,
    }


def _level_record(zoom: float, level: dict) -> dict:
    width = None if level["x0"] is None else level["x1"] - level["x0"]
    height = None if level["y0"] is None else level["y1"] - level["y0"]
    indexes = level["mosaic_indexes"]
    mosaic_index = None
    if indexes:
        mosaic_index = {
            "min": min(indexes),
            "max": max(indexes),
            "count": len(indexes),
            "unique": len(set(indexes)),
        }
    return {
        "zoom": zoom,
        "count": level["count"],
        "logical_sizes": _size_counts(level["logical"]),
        "physical_sizes": _size_counts(level["physical"]),
        "pixel_types": dict(level["pixel_types"]),
        "compression": dict(level["compression"]),
        "mosaic_index": mosaic_index,
        "bounds": {
            "x": level["x0"],
            "y": level["y0"],
            "width": width,
            "height": height,
        },
    }


def summarize_czi_subblocks(czidoc, nominal_overlap: float | None = None) -> dict:
    """Aggregate subblock headers into pyramid levels and a layer-0 tile grid.

    Uses ``enumerate_subblocks``, which does not decode pixel data. Pass
    ``nominal_overlap`` from :func:`get_czi_tile_setup` when the designed
    overlap is known.
    """
    levels: dict[float, dict] = {}
    layer0_tiles: list[tuple[int, int, int, int]] = []
    coordinate_dimensions: set[str] = set()

    def on_subblock(_index, info) -> bool:
        zoom = round(float(info.get_zoom()), 8)
        level = levels.setdefault(zoom, _empty_level())
        rect = info.logicalRect
        physical = info.physicalSize
        x, y = int(rect.x), int(rect.y)
        width, height = int(rect.w), int(rect.h)
        level["count"] += 1
        level["logical"][(width, height)] += 1
        level["physical"][(int(physical.w), int(physical.h))] += 1
        level["pixel_types"][_enum_name(info.pixelType)] += 1
        level["compression"][_enum_name(info.get_compression_mode())] += 1
        if info.is_mindex_valid():
            level["mosaic_indexes"].append(int(info.mIndex))
        x1 = x + width
        y1 = y + height
        level["x0"] = x if level["x0"] is None else min(level["x0"], x)
        level["y0"] = y if level["y0"] is None else min(level["y0"], y)
        level["x1"] = x1 if level["x1"] is None else max(level["x1"], x1)
        level["y1"] = y1 if level["y1"] is None else max(level["y1"], y1)
        coordinate_dimensions.update(info.coordinate.to_dict().keys())
        if zoom == 1.0:
            layer0_tiles.append((x, y, width, height))
        return True

    czidoc.enumerate_subblocks(on_subblock)
    level_records = [
        _level_record(zoom, levels[zoom]) for zoom in sorted(levels, reverse=True)
    ]
    return {
        "total_count": sum(level["count"] for level in level_records),
        "coordinate_dimensions": sorted(coordinate_dimensions),
        "levels": level_records,
        "layer0": summarize_layer0_tiles(layer0_tiles, nominal_overlap=nominal_overlap),
    }


def get_czi_metadata(path_czi) -> dict:
    """Read analysis metadata for one CZI file without loading pixel data.

    The result combines reader geometry, parsed XML, and a summary of subblock
    headers. Call the smaller helpers directly when only one of those is needed.
    ``metadata_error`` is set when the XML cannot be parsed; geometry and
    subblock headers are still returned.

    Top-level keys are ``path``, ``file_bytes``, ``metadata_error``,
    ``geometry``, ``document``, ``scaling``, ``channels``, ``instrument``,
    ``camera``, ``display``, ``scenes``, ``tile_setup``, ``pyramid_background``,
    and ``subblocks``.
    """
    from pylibCZIrw import czi as pyczi

    path_czi = os.fspath(path_czi)
    result = {
        "path": os.path.abspath(path_czi),
        "file_bytes": os.path.getsize(path_czi),
        "metadata_error": None,
        "geometry": None,
        "document": None,
        "scaling": None,
        "channels": None,
        "instrument": None,
        "camera": None,
        "display": None,
        "scenes": None,
        "tile_setup": None,
        "pyramid_background": None,
        "subblocks": None,
    }
    with pyczi.open_czi(path_czi) as czidoc:
        metadata = None
        try:
            metadata = czidoc.metadata
        except Exception as exc:
            result["metadata_error"] = str(exc)

        result["geometry"] = get_czi_geometry(czidoc)
        if metadata is not None:
            result["document"] = get_czi_document_info(metadata)
            result["scaling"] = get_czi_scaling(metadata)
            result["channels"] = get_czi_channels(metadata)
            result["instrument"] = get_czi_instrument(metadata)
            result["camera"] = get_czi_camera_settings(metadata)
            result["display"] = get_czi_display_settings(metadata)
            result["scenes"] = get_czi_scenes(metadata)
            result["tile_setup"] = get_czi_tile_setup(metadata)
            result["pyramid_background"] = get_czi_pyramid_background(metadata)

        overlap = None if result["tile_setup"] is None else result["tile_setup"].get("overlap")
        result["subblocks"] = summarize_czi_subblocks(czidoc, nominal_overlap=overlap)
    return result


def get_and_save_metadata(input_path: str, output_path: str) -> dict:
    """Read one CZI file and write ``metadata.json`` in ``output_path``."""
    metadata = get_czi_metadata(input_path)
    with open(os.path.join(output_path, "metadata.json"), "w") as handle:
        json.dump(metadata, handle, indent=4)
    return metadata


def get_czi_layer0_bounds(metadata: dict) -> dict:
    """Return the layer-0 canvas as exclusive X and Y ranges.

    ``start`` is the bounding-box origin, which is often not ``(0, 0)``.
    ``end`` is exclusive, matching ``geometry.dimensions``.
    """
    dimensions = metadata["geometry"]["dimensions"]
    x_range = dimensions["X"]
    y_range = dimensions["Y"]
    return {
        "x_start": int(x_range["start"]),
        "x_end": int(x_range["end"]),
        "y_start": int(y_range["start"]),
        "y_end": int(y_range["end"]),
    }


OVERVIEW_MAX_EDGE = 3200


def _is_pyramid_zoom(zoom: float) -> bool:
    """True for ``1/2``, ``1/4``, ``1/8``, and the other powers of one half below 1."""
    if not math.isfinite(zoom) or zoom <= 0 or zoom >= 1:
        return False
    steps = math.log2(1.0 / zoom)
    nearest = round(steps)
    return nearest >= 1 and math.isclose(steps, nearest, abs_tol=1e-6)


def choose_overview_zoom(metadata: dict, max_edge: int = OVERVIEW_MAX_EDGE) -> float:
    """Largest pyramid zoom whose long side is at most ``max_edge`` pixels.

    Zooms come from ``metadata["subblocks"]["levels"]``. Layer 0 (zoom 1) is
    never selected. When every coarser level is still larger than ``max_edge``,
    the smallest pyramid zoom is used.
    """
    bounds = get_czi_layer0_bounds(metadata)
    width = bounds["x_end"] - bounds["x_start"]
    height = bounds["y_end"] - bounds["y_start"]
    if width <= 0 or height <= 0:
        raise ValueError(f"layer-0 canvas must be positive, got {(width, height)}")
    long_side = max(width, height)
    zooms = []
    for level in metadata["subblocks"]["levels"]:
        zoom = float(level["zoom"])
        if _is_pyramid_zoom(zoom):
            zooms.append(zoom)
    if not zooms:
        raise ValueError("metadata has no pyramid zoom below 1")
    fitting = [zoom for zoom in zooms if long_side * zoom <= max_edge]
    if fitting:
        return max(fitting)
    return min(zooms)


def overview_point_to_layer0(
    overview_x: float,
    overview_y: float,
    bounds: dict,
    image_width: int,
    image_height: int,
) -> tuple[float, float]:
    """Map an overview pixel to layer-0 canvas coordinates.

    ``image_width`` and ``image_height`` are the array that was actually
    returned, so rounding inside the reader does not shift the point.
    """
    width = int(bounds["x_end"]) - int(bounds["x_start"])
    height = int(bounds["y_end"]) - int(bounds["y_start"])
    if image_width <= 0 or image_height <= 0 or width <= 0 or height <= 0:
        raise ValueError("overview mapping requires a positive canvas and image")
    image_x = int(bounds["x_start"]) + float(overview_x) * width / image_width
    image_y = int(bounds["y_start"]) + float(overview_y) * height / image_height
    return image_x, image_y


def layer0_point_to_overview(
    image_x: float,
    image_y: float,
    bounds: dict,
    image_width: int,
    image_height: int,
) -> tuple[float, float]:
    """Map a layer-0 canvas point onto the overview image."""
    width = int(bounds["x_end"]) - int(bounds["x_start"])
    height = int(bounds["y_end"]) - int(bounds["y_start"])
    if image_width <= 0 or image_height <= 0 or width <= 0 or height <= 0:
        raise ValueError("overview mapping requires a positive canvas and image")
    overview_x = (float(image_x) - int(bounds["x_start"])) * image_width / width
    overview_y = (float(image_y) - int(bounds["y_start"])) * image_height / height
    return overview_x, overview_y


def _stride_pair(stride) -> tuple[int, int] | None:
    """Return ``(x, y)`` when both components are present."""
    if not isinstance(stride, dict):
        return None
    x_step = stride.get("x")
    y_step = stride.get("y")
    if x_step is None or y_step is None:
        return None
    return int(x_step), int(y_step)


def get_czi_chunk_pitch(metadata: dict) -> dict:
    """Return the acquisition tile size and the step between chunks.

    Stride preference is the nominal stride, then the measured stride, then the
    tile size. A stride of zero is rejected. ``measured_stride_px`` is a dict
    even when a single row or column has no pitch, so missing components fall
    through the same way ``None`` does.
    """
    layer0 = metadata["subblocks"]["layer0"]
    tile = layer0["tile_size"]
    tile_width = int(tile["width"])
    tile_height = int(tile["height"])
    stride = _stride_pair(layer0.get("nominal_stride_px"))
    if stride is None:
        stride = _stride_pair(layer0.get("measured_stride_px"))
    if stride is None:
        stride = (tile_width, tile_height)
    stride_x, stride_y = stride
    if stride_x <= 0 or stride_y <= 0:
        raise ValueError(f"chunk stride must be positive, got {(stride_x, stride_y)}")
    if tile_width <= 0 or tile_height <= 0:
        raise ValueError(f"tile size must be positive, got {(tile_width, tile_height)}")
    return {
        "tile_width": tile_width,
        "tile_height": tile_height,
        "stride_x": stride_x,
        "stride_y": stride_y,
    }


def _chunk_window(pitch: dict, division: str) -> tuple[int, int]:
    """Window size for one division. The step is always the stride."""
    if division == "stride":
        return int(pitch["stride_x"]), int(pitch["stride_y"])
    if division == "tile":
        return int(pitch["tile_width"]), int(pitch["tile_height"])
    raise ValueError(f"division must be 'stride' or 'tile', got {division!r}")


def iter_image_chunks(bounds: dict, pitch: dict, division: str = "stride"):
    """Yield layer-0 chunks anchored at the canvas origin.

    The step on both axes is the stride. ``stride`` chunks are that same size,
    so they abut and cover each pixel once. ``tile`` chunks use the acquisition
    tile size, so neighbors overlap by ``tile_size - stride``. A chunk that
    would pass the exclusive end is clipped to that end.
    """
    window_w, window_h = _chunk_window(pitch, division)
    stride_x = int(pitch["stride_x"])
    stride_y = int(pitch["stride_y"])
    if stride_x <= 0 or stride_y <= 0:
        raise ValueError(f"chunk stride must be positive, got {(stride_x, stride_y)}")
    if window_w <= 0 or window_h <= 0:
        raise ValueError(f"chunk window must be positive, got {(window_w, window_h)}")

    x_start = int(bounds["x_start"])
    x_end = int(bounds["x_end"])
    y_start = int(bounds["y_start"])
    y_end = int(bounds["y_end"])

    index = 0
    row = 0
    y = y_start
    while y < y_end:
        height = min(window_h, y_end - y)
        column = 0
        x = x_start
        while x < x_end:
            width = min(window_w, x_end - x)
            yield {
                "index": index,
                "row": row,
                "column": column,
                "division": division,
                "roi": {"x": x, "y": y, "width": width, "height": height},
            }
            index += 1
            column += 1
            x += stride_x
        row += 1
        y += stride_y


def plan_czi_chunks(metadata: dict, division: str = "stride") -> list[dict]:
    """Plan layer-0 chunks from metadata. The list contains no pixel data.

    ``division`` is ``stride`` (non-overlapping) or ``tile`` (overlapping
    acquisition windows). Each record has ``index``, ``row``, ``column``,
    ``division``, and ``roi`` with ``x``, ``y``, ``width``, and ``height``.
    """
    return list(
        iter_image_chunks(
            get_czi_layer0_bounds(metadata),
            get_czi_chunk_pitch(metadata),
            division,
        )
    )


def default_czi_plane(metadata: dict) -> dict:
    """Return the first ``C``, ``Z``, and ``T`` index reported by the reader.

    These slides have a single plane. Axes absent from ``geometry.dimensions``
    are left out of the plane dict.
    """
    dimensions = metadata["geometry"]["dimensions"]
    plane = {}
    for axis in ("C", "Z", "T"):
        axis_range = dimensions.get(axis)
        if axis_range is not None:
            plane[axis] = int(axis_range["start"])
    return plane


def read_czi_region(czidoc, roi: dict, plane: dict, zoom: float = 1.0):
    """Decode one region. ``roi`` is in layer-0 coordinates and must lie inside the canvas.

    ``zoom`` defaults to full resolution. The returned array is this region only.
    """
    return czidoc.read(
        roi=(int(roi["x"]), int(roi["y"]), int(roi["width"]), int(roi["height"])),
        plane=plane,
        zoom=zoom,
    )


def _pixel_type_for_plane(metadata: dict, plane: dict) -> str | None:
    pixel_types = (metadata.get("geometry") or {}).get("pixel_types") or {}
    channel = plane.get("C", 0)
    if channel in pixel_types:
        return pixel_types[channel]
    key = str(channel)
    if key in pixel_types:
        return pixel_types[key]
    if not pixel_types:
        return None
    return next(iter(pixel_types.values()))


def image_for_display(array, pixel_type: str | None):
    """Return an array matplotlib can show as RGB or gray.

    Bgr pixel types are stored in B, G, R order. Reverse the last axis for
    those types. Gray planes and any other layout are returned unchanged.
    """
    if not (
        pixel_type
        and str(pixel_type).startswith("Bgr")
        and getattr(array, "ndim", 0) >= 3
    ):
        return array
    import numpy as np

    return np.ascontiguousarray(array[..., ::-1])


def is_background_image(array) -> bool:
    """True when every sample is 0 or every sample is 255.

    Blank canvas from the pyramid fill is one of those two constants, for a
    gray plane and for every channel of a color image. A mix of 0 and 255, or
    any other value, is tissue. An empty array is background.
    """
    import numpy as np

    values = np.asarray(array)
    if values.size == 0:
        return True
    return bool((values == 0).all() or (values == 255).all())


def next_content_index(count: int, start: int, step: int, is_background) -> int | None:
    """Return the next index that is not background, walking by ``step``.

    The search starts at ``start + step``. ``step`` is ``1`` or ``-1``.
    ``is_background`` is called only for candidate indexes, never for
    ``start``. Returns ``None`` when the walk leaves ``[0, count)``.
    """
    if step not in (1, -1):
        raise ValueError(f"step must be 1 or -1, got {step}")
    index = start + step
    while 0 <= index < count:
        if not is_background(index):
            return index
        index += step
    return None


def _chunk_title(path, chunk: dict, total: int) -> str:
    roi = chunk["roi"]
    name = os.path.basename(os.fspath(path))
    return (
        f"{name}  {chunk['division']}  "
        f"r{chunk['row']} c{chunk['column']}  "
        f"({roi['x']}, {roi['y']}, {roi['width']}x{roi['height']})  "
        f"{chunk['index'] + 1}/{total}"
    )


def present_czi_chunks(path, metadata: dict, division: str = "stride") -> bool:
    """Show each layer-0 chunk, then wait for a key or click.

    One figure is reused and one region is decoded at a time. Returns True
    after the last chunk. Returns False if the window is closed first, so the
    caller can stop opening a viewer for later files.
    """
    import matplotlib.pyplot as plt
    from pylibCZIrw import czi as pyczi

    chunks = plan_czi_chunks(metadata, division=division)
    if not chunks:
        return True

    plane = default_czi_plane(metadata)
    pixel_type = _pixel_type_for_plane(metadata, plane)
    total = len(chunks)
    closed = {"value": False}

    def on_close(_event):
        closed["value"] = True

    completed = True
    with pyczi.open_czi(os.fspath(path)) as czidoc:
        fig, ax = plt.subplots()
        fig.canvas.mpl_connect("close_event", on_close)
        manager = getattr(fig.canvas, "manager", None)
        if manager is not None:
            manager.set_window_title("Key or click advances; close the window to stop")
        plt.show(block=False)
        try:
            for chunk in chunks:
                if closed["value"] or not plt.fignum_exists(fig.number):
                    completed = False
                    break
                image = read_czi_region(czidoc, chunk["roi"], plane)
                display = image_for_display(image, pixel_type)
                ax.clear()
                imshow_kwargs = {"cmap": "gray"} if getattr(display, "ndim", 0) == 2 else {}
                ax.imshow(display, **imshow_kwargs)
                ax.set_title(_chunk_title(path, chunk, total))
                ax.axis("off")
                fig.canvas.draw_idle()
                plt.pause(0.001)
                if closed["value"] or not plt.fignum_exists(fig.number):
                    completed = False
                    break
                plt.waitforbuttonpress()
                if closed["value"] or not plt.fignum_exists(fig.number):
                    completed = False
                    break
        finally:
            if plt.fignum_exists(fig.number):
                plt.close(fig)
    return completed

