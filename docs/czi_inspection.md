# CZI inspection

How to read geometry, tiling, and acquisition metadata from the Zeiss CZI files in this project without loading pixel data, plus the recorded values for one file.

Use the `adipose` conda environment. Open files with `pylibCZIrw`. Do not call `czidoc.read()` on a full slide: a layer-0 plane here is on the order of 10 GiB uncompressed.

`os.listdir` order is not stable, so `czi_paths[10]` is not a durable identifier. Record the filename.

## Safe access

From `src/`, with the `adipose` environment active:

```python
from pylibCZIrw import czi as pyczi

path = "../data/tmf_5_11_26/0822_CD68.czi"

with pyczi.open_czi(path) as czidoc:
    bbox = czidoc.total_bounding_box_no_pyramid
    rect = czidoc.total_bounding_rectangle_no_pyramid
    pixel_types = czidoc.pixel_types
    metadata = czidoc.metadata          # parsed XML, not pixels

    def on_subblock(index, info):
        # Header only: coordinates, bounds, pixel type, compression, zoom.
        # Return True to continue, False to stop.
        return True

    czidoc.enumerate_subblocks(on_subblock)
```

`enumerate_subblocks` and `enumerate_subblocks_subset` expose `SubBlockInfo` only. They do not decode tiles.

### Fields worth recording

Reader statistics. These do not load pixels.

| Key | Source | Meaning |
| --- | --- | --- |
| `total_bounding_rectangle_no_pyramid` | reader | Layer-0 origin `(x, y)` and size `(w, h)` in pixels. This is the full-resolution canvas. |
| `total_bounding_box_no_pyramid` | reader | Same canvas as half-open ranges. `X` and `Y` are `(start, end)`, so size is `end - start`. `C`, `Z`, and `T` are `(start, count)`. |
| `total_bounding_rectangle` | reader | Union of every pyramid level. Often a few pixels larger than layer 0. |
| `scenes_bounding_rectangle_no_pyramid` | reader | Per-scene layer-0 rectangle. Scene index is a filter, not a plane. |
| `pixel_types` | reader | Channel index to pixel type (`Bgr24`, `Gray8`, …). |

`T`, `Z`, and `C` are reported as size 1 even when that axis is absent. Confirm against subblock coordinates and `Information/Image` before treating them as real stacks.

XML metadata, under `ImageDocument/Metadata`:

| Key | Path | Meaning |
| --- | --- | --- |
| `SizeX`, `SizeY`, `SizeC`, `SizeS`, `SizeM` | `Information/Image` | Document sizes. `SizeM` is the mosaic-tile count, not a Z plane. |
| `PixelType`, `ComponentBitCount` | `Information/Image` | Stored pixel format. |
| `OriginalCompressionMethod`, `OriginalEncodingQuality` | `Information/Image` | Tile compression. |
| Scale | `Scaling/Items/Distance` | `Value` is meters per pixel. `DefaultUnitFormat` is the display unit (µm). |
| Channel | `Information/Image/Dimensions/Channels/Channel` | Name, illumination, contrast, exposure, pixel type. |
| Objective | `Information/Instrument/Objectives/Objective` | Name, NA, magnification, immersion, working distance. |
| Pyramid | `Information/Image/Dimensions/S/Scenes/Scene/PyramidInfo` | Layer count, minification factor, minification method. |
| Tile setup | `Experiment/.../RegionsSetup/SampleHolder` | `Overlap`, `Columns`, `Rows`, `TileDimension`, scan mode. This is the acquisition plan. Actual tile positions come from subblock headers. |

Subblock headers, from `enumerate_subblocks`. Aggregate them; do not store every rectangle unless you need the per-tile index.

| Key | `SubBlockInfo` attribute | Meaning |
| --- | --- | --- |
| Zoom | `get_zoom()` | 1.0 is layer 0. Pyramid levels are `1/2`, `1/4`, … |
| Logical rect | `logicalRect` | `(x, y, w, h)` in the layer-0 pixel coordinate system. |
| Physical size | `physicalSize` | Stored bitmap size. Equals the logical size at zoom 1. Smaller on pyramid levels. |
| Pixel type | `pixelType` | Per tile. |
| Compression | `get_compression_mode()` | Per tile. |
| Mosaic index | `mIndex`, `is_mindex_valid()` | Valid on layer-0 tiles in these slides. |
| Plane | `coordinate.to_dict()` | Which `C` and `S` (and `Z` or `T`, if present) the tile belongs to. |

Group layer-0 `logicalRect` origins to recover the grid. A gap of about 200 px separates columns and rows on this scanner. The step between column centers is the stride; `tile_size - stride` is the overlap. Per-tile origins can sit tens of pixels off a perfect grid, so compositing has to use `logicalRect` or `czidoc.read(roi=...)`, not a nominal pitch alone.

### Reading pixels later

Keep every `read()` call smaller than the whole plane.

- Overview: `czidoc.read(zoom=1/128)` or another pyramid zoom. Coarsest level here is one small tile.
- Full resolution: `czidoc.read(roi=(x, y, w, h), zoom=1.0)` with `roi` inside the layer-0 rectangle. The origin is the bounding-box origin, not `(0, 0)`.
- One raw tile is fine to decode. A 1600×1200 Bgr24 tile is about 5.8 MB uncompressed.

`czidoc.read` composites tiles and fills gaps. Pyramid background on this slide is white. Overlap is about 10%, so a grid of non-overlapping analysis patches should step by the stride, not by the tile size. Because of position jitter, the unique interior of a tile is not a perfect 160 px / 120 px crop.

## Recorded file: `0822_CD68.czi`

Resolved from `czi_paths[10]` while inspecting `src/test.py`. Values below are from reader statistics, subblock headers, and XML metadata. No pixel buffer was decoded.

### File

- `path`: `/home/marshall/mayo/adipose_analysis/data/tmf_5_11_26/0822_CD68.czi`
- `file_bytes`: 225564384 (215.1 MiB)
- `original_image_name`: `Z:\Kunz Lab\tmf 5.11.26\T1-029.czi`
- `software`: ZEN (blue edition) 3.7.97.09000
- `creation_date`: 2026-05-11T23:54:47.724551-05:00
- `acquisition_date`: 2026-05-12T04:54:46.9048568Z
- `acquisition_duration_raw`: 379769.8836 (about 6.3 min if this value is milliseconds)
- `user`: zeiss

### Image size

- `pixel_type`: Bgr24 (8 bits per component, memory order B, G, R)
- `channels`: 1, name `Bright`
- `scenes`: 1 (index 0, name `ScanRegion0`)
- `Z`: 1 (no stack; subblock coordinates have no Z)
- `T`: 1 (no time series; subblock coordinates have no T)
- `layer0_origin_xy`: (-167042, 45348)
- `layer0_size_xy`: 69271 × 47609
- `layer0_x_range`: [-167042, -97771)
- `layer0_y_range`: [45348, 92957)
- `all_pyramid_layers_size_xy`: 69378 × 47756
- `all_pyramid_layers_origin_xy`: (-167042, 45348)
- `uncompressed_layer0_bytes`: 9893769117 (about 9.21 GiB)
- `axis_orientation_xy`: -1, -1
- `session_matrix`: `1 0 0 0 0 -1 0 0 0 0 1 0 0 0 0 1` (Y flip relative to the stage)

### Pixel scale

- `scale_x_m_per_px`: 2.2008792512608787e-07
- `scale_y_m_per_px`: 2.2008792512608787e-07
- `scale_xy_um_per_px`: 0.22008792512608788
- `scale_unit`: µm
- `layer0_field_of_view_mm`: 15.246 × 10.478
- `camera_pixel_distance_um`: 4.4, 4.4
- `nominal_scale_um`: 4.4 / 20 = 0.22 (matches the calibrated scale)
- `scaling_type`: Measured

### Optics and acquisition

- `microscope`: Axio Scan.Z1, upright, name `4631000389`
- `objective`: Plan-Apochromat 20x/0.8 M27
- `nominal_magnification`: 20
- `lens_na`: 0.8
- `immersion`: Air
- `refractive_index`: 1.000293
- `working_distance_um`: 610
- `camera_adapter`: 1x
- `camera`: Hitachi HV-F202SCL
- `binning`: 1, 1
- `contrast`: brightfield, transmitted light, condenser `NA 0.80 BF`
- `reflector`: Empty Module
- `channel_color`: `#00FFFFFF`
- `exposure_time_raw`: 200000 (0.2 s if this value is microseconds)
- `lamp_intensity`: 248.92 %
- `display_gamma`: 0.45
- `white_balance_rgb`: 0.46375702197229, 0.6194301907734, 1
- `shading_correction`: false

The filename says CD68. The stored channel is brightfield RGB, not a fluorescence grayscale channel.

### Tiling

- `mosaic_index_count`: 1637 (`SizeM`), indices 0 through 1636, all unique
- `nominal_grid`: 48 columns × 44 rows = 2112 positions
- `occupied_positions`: 1637 (77.5%); one tile per grid cell. The scan region is a polygon, so the rectangle is not full.
- `scan_mode`: Comb, `FirstYThenX`
- `tile_region_covering`: `AlignedToGlobalGrid`
- `constant_tiles`: false
- `metadata_overlap`: 0.1
- `layer0_tile_size_xy`: 1600 × 1200 for every layer-0 tile (no cropped edge tiles)
- `layer0_tile_bytes`: 5760000 uncompressed
- `nominal_stride_xy`: 1440 × 1080
- `nominal_overlap_xy`: 160 × 120 pixels (10% of 1600 and 1200)
- `metadata_tile_size_um`: 352.14068 × 264.10551
- `column_pitch_px`: 1435 to 1445, mostly 1440
- `row_pitch_px`: 1054 to 1097, centered near 1080
- `position_jitter_px`: individual tiles sit up to about 65 px in X and 58 px in Y off a perfect 1440 × 1080 grid
- `scene_center_um`: -29189.965, 15208.454
- `scene_contour`: polygon, size 15048.484 × 10220.097 µm
- `compression`: JpegXR, quality 85

### Pyramid

- `minification_factor`: 2
- `minification_method`: Gaussian
- `pyramid_sane`: true
- `zoom_levels`: 1, 1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128 (8 levels; metadata `PyramidLayersCount` is 7)
- `subblock_counts`: 1637, 665, 176, 51, 15, 6, 2, 1
- `total_subblocks`: 2553
- `pyramid_tile_physical_size`: mostly 1024 × 1024, with smaller edge tiles
- `coarsest_level`: zoom 0.0078125, one Bgr24 tile, physical 542 × 373, logical 69376 × 47744
- `pyramid_background`: white (`FillWhite`)
- `m_index_on_pyramid_levels`: not set (only layer 0 has mosaic indices)
