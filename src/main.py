from utils import get_czi_file_paths

from pylibCZIrw import czi as pyczi
from pylibCZIrw.czi import ReaderFileInputTypes, CacheOptions, CacheType
import json
import timeit
from matplotlib import pyplot as plt
import matplotlib.cm as cm
import numpy as np
import os, sys
from tqdm import tqdm
from tqdm.contrib import itertools as it
from matplotlib.patches import Rectangle
from IPython.display import display, JSON
import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

def scan_czi(path, patch_size=1000):
    """Scan one CZI file. Returns geometry, non-zero patch count, and any errors."""
    result = {
        "path": path,
        "metadata_error": None,
        "origin_x": None,
        "origin_y": None,
        "width": None,
        "height": None,
        "c_indices": None,
        "z_indices": None,
        "t_indices": None,
        "non_zero_patches_count": 0,
        "read_error_count": 0,
        "first_read_error": None,
    }

    with pyczi.open_czi(path) as czidoc:
        try:
            czidoc.metadata
        except Exception as e:
            result["metadata_error"] = str(e)
            return result

        total_bounding_box = czidoc.total_bounding_box
        t_values = total_bounding_box['T']
        c_values = total_bounding_box['C']
        z_values = total_bounding_box['Z']

        total_bounding_rectangle = czidoc.total_bounding_rectangle
        origin_x = total_bounding_rectangle.x
        origin_y = total_bounding_rectangle.y
        width = total_bounding_rectangle.w
        height = total_bounding_rectangle.h

        c_indices = list(range(c_values[0], c_values[0] + c_values[1]))
        z_indices = list(range(z_values[0], z_values[0] + z_values[1]))
        t_indices = list(range(t_values[0], t_values[0] + t_values[1]))

        result["origin_x"] = origin_x
        result["origin_y"] = origin_y
        result["width"] = width
        result["height"] = height
        result["c_indices"] = c_indices
        result["z_indices"] = z_indices
        result["t_indices"] = t_indices

        non_zero_patches_count = 0
        read_error_count = 0
        first_read_error = None
        c_z_t_combinations = itertools.product(c_indices, z_indices, t_indices)

        for c_z_t in c_z_t_combinations:
            for y in range(origin_y, origin_y + height, patch_size):
                for x in range(origin_x, origin_x + width, patch_size):
                    patch_h = min(patch_size, origin_y + height - y)
                    patch_w = min(patch_size, origin_x + width - x)
                    roi = (x, y, patch_w, patch_h)
                    try:
                        patch = czidoc.read(
                            plane={"C": c_z_t[0], "Z": c_z_t[1], "T": c_z_t[2]},
                            zoom=1.0,
                            roi=roi,
                        )
                    except RuntimeError as e:
                        read_error_count += 1
                        if first_read_error is None:
                            first_read_error = f"roi={roi} plane={c_z_t}: {e}"
                        continue
                    if (patch != 0).any():
                        non_zero_patches_count += 1

        result["non_zero_patches_count"] = non_zero_patches_count
        result["read_error_count"] = read_error_count
        result["first_read_error"] = first_read_error

    return result

if __name__ == "__main__":

    path_data = '../data/tmf_5_11_26'
    czi_paths = get_czi_file_paths(path_data)

    widths = []
    heights = []
    non_zero_patch_counts = []
    t_value_lists = []
    c_value_lists = []
    z_value_lists = []
    metadata_error_files = []
    read_error_patch_counts = {}

    ctx = multiprocessing.get_context("spawn")
    results = {}
    with ProcessPoolExecutor(max_workers=os.cpu_count()-2, mp_context=ctx) as executor:
        futures = {executor.submit(scan_czi, f): f for f in czi_paths}
        for future in tqdm(as_completed(futures), total=len(futures)):
            path = futures[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"Worker failed for {path}: {e}")
                metadata_error_files.append(path)
                continue

            results[path] = result
            print(path)
            if result["metadata_error"]:
                print(f"Skipping corrupted file {path}: {result['metadata_error']}")
                continue

            print(f"origin=({result['origin_x']}, {result['origin_y']}) width={result['width']} height={result['height']}")
            print(f"C={result['c_indices']} Z={result['z_indices']} T={result['t_indices']}")
            if result["first_read_error"]:
                print(f"Read error in {path} at {result['first_read_error']}")
            print(f"Found {result['non_zero_patches_count']} non-zero patches.")

    for path in czi_paths:
        result = results.get(path)
        if result is None or result["metadata_error"]:
            if result is not None:
                metadata_error_files.append(path)
            continue

        widths.append(result["width"])
        heights.append(result["height"])
        c_value_lists.append(result["c_indices"])
        z_value_lists.append(result["z_indices"])
        t_value_lists.append(result["t_indices"])
        non_zero_patch_counts.append(result["non_zero_patches_count"])
        if result["read_error_count"]:
            read_error_patch_counts[path] = result["read_error_count"]

    print("widths:", widths)
    print("heights:", heights)
    print("C indices:", c_value_lists)
    print("Z indices:", z_value_lists)
    print("T indices:", t_value_lists)
    print("non-zero patch counts:", non_zero_patch_counts)
    print("files with metadata errors:", metadata_error_files)
    print("files with read errors:", read_error_patch_counts)