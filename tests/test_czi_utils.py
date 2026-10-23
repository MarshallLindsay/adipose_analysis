from pathlib import Path

import pytest

from utils import (
    cluster_positions,
    get_czi_channels,
    get_czi_document_info,
    get_czi_metadata,
    get_czi_scaling,
    get_czi_tile_setup,
    summarize_layer0_tiles,
)

# Slide recorded in docs/czi_inspection.md. Absent in a checkout without data/.
KNOWN_CZI = Path(__file__).resolve().parents[1] / "data" / "tmf_5_11_26" / "0822_CD68.czi"


def _image_metadata():
    return {
        "ImageDocument": {
            "Metadata": {
                "Information": {
                    "Application": {"Name": "ZEN", "Version": "1"},
                    "Document": {"CreationDate": "2026-05-11", "UserName": "zeiss"},
                    "Image": {
                        "SizeX": "100",
                        "SizeY": "80",
                        "SizeC": "2",
                        "PixelType": "Bgr24",
                        "ComponentBitCount": "8",
                        "OriginalCompressionMethod": "JpegXr",
                        "OriginalEncodingQuality": "85",
                        "Dimensions": {
                            "Channels": {
                                "Channel": [
                                    {"@Id": "Channel:0", "@Name": "DAPI", "PixelType": "Gray16"},
                                    {"@Id": "Channel:1", "@Name": "FITC", "ExposureTime": "1500"},
                                ]
                            }
                        },
                    },
                },
                "Experiment": {"ImageName": r"Z:\slide.czi"},
                "Scaling": {
                    "AutoScaling": {"Type": "Measured", "CameraPixelDistance": "4.4,4.4"},
                    "Items": {
                        "Distance": [
                            {"@Id": "X", "Value": "2.2e-07", "DefaultUnitFormat": "µm"},
                            {"@Id": "Y", "Value": "2.2e-07", "DefaultUnitFormat": "µm"},
                        ]
                    },
                },
                "ExperimentBlocks": {
                    "SampleHolder": {
                        "Overlap": "0.1",
                        "PositionedRegionsScanMode": "FirstYThenX",
                        "IsConstantTiles": "false",
                        "TileDimension": {"Width": "10", "Height": "8"},
                        "TileRegions": {"TileRegion": {"Columns": "4", "Rows": "3"}},
                    }
                },
            }
        }
    }


def test_cluster_positions_splits_on_gaps_larger_than_jitter():
    groups = cluster_positions([0, 2, 5, 1000, 1004, 2000], gap=50)
    assert groups == [[0, 2, 5], [1000, 1004], [2000]]


def test_summarize_layer0_tiles_recovers_overlap_grid():
    tiles = [
        (col * 90, row * 72, 100, 80)
        for row in range(2)
        for col in range(3)
    ]
    summary = summarize_layer0_tiles(tiles, nominal_overlap=0.1)

    assert summary["count"] == 6
    assert summary["tile_size"] == {"width": 100, "height": 80}
    assert summary["columns"] == 3
    assert summary["rows"] == 2
    assert summary["max_tiles_per_cell"] == 1
    assert summary["occupied_fraction"] == 1
    assert summary["measured_stride_px"] == {"x": 90, "y": 72}
    assert summary["measured_overlap_px"] == {"x": 10, "y": 8}
    assert summary["nominal_stride_px"] == {"x": 90, "y": 72}
    assert summary["grid_residual_px"]["x"] == {"min": 0, "max": 0}
    assert summary["grid_residual_px"]["y"] == {"min": 0, "max": 0}


def test_summarize_layer0_tiles_keeps_jitter_inside_one_column():
    tiles = [(0, 0, 100, 80), (4, 0, 100, 80), (200, 0, 100, 80)]
    summary = summarize_layer0_tiles(tiles)

    assert summary["columns"] == 2
    assert summary["within_column_spread_px"]["max"] == 4


def test_get_czi_channels_accepts_a_list_of_channels():
    channels = get_czi_channels(_image_metadata())
    assert [channel["name"] for channel in channels] == ["DAPI", "FITC"]
    assert channels[0]["index"] == 0
    assert channels[1]["exposure_time"] == 1500


def test_get_czi_channels_accepts_a_single_channel_dict():
    metadata = _image_metadata()
    image = metadata["ImageDocument"]["Metadata"]["Information"]["Image"]
    image["Dimensions"]["Channels"]["Channel"] = {
        "@Id": "Channel:0",
        "@Name": "Bright",
        "PixelType": "Bgr24",
    }
    channels = get_czi_channels(metadata)
    assert len(channels) == 1
    assert channels[0]["name"] == "Bright"
    assert channels[0]["pixel_type"] == "Bgr24"


def test_get_czi_scaling_converts_meters_per_pixel():
    scaling = get_czi_scaling(_image_metadata())
    assert scaling["axes"]["X"]["meters_per_pixel"] == pytest.approx(2.2e-07)
    assert scaling["axes"]["X"]["micrometers_per_pixel"] == pytest.approx(0.22)
    assert scaling["axes"]["X"]["unit"] == "µm"
    assert scaling["camera_pixel_distance_um"] == {"x": 4.4, "y": 4.4}


def test_get_czi_document_info_reads_sizes_and_image_name():
    document = get_czi_document_info(_image_metadata())
    assert document["sizes"] == {"X": 100, "Y": 80, "C": 2}
    assert document["pixel_type"] == "Bgr24"
    assert document["encoding_quality"] == 85
    assert document["original_image_name"] == r"Z:\slide.czi"


def test_get_czi_tile_setup_reads_overlap_and_grid():
    setup = get_czi_tile_setup(_image_metadata())
    assert setup["overlap"] == pytest.approx(0.1)
    assert setup["constant_tiles"] is False
    assert setup["columns"] == 4
    assert setup["rows"] == 3
    assert setup["tile_width_um"] == pytest.approx(10)


@pytest.mark.skipif(not KNOWN_CZI.exists(), reason="sample CZI is not in the workspace")
def test_get_czi_metadata_matches_recorded_slide():
    metadata = get_czi_metadata(KNOWN_CZI)

    assert metadata["metadata_error"] is None
    assert metadata["file_bytes"] == 225564384
    layer0 = metadata["geometry"]["layer0"]
    assert layer0 == {"x": -167042, "y": 45348, "width": 69271, "height": 47609}
    assert metadata["geometry"]["all_layers"]["width"] == 69378
    assert metadata["geometry"]["all_layers"]["height"] == 47756
    assert metadata["geometry"]["pixel_types"] == {0: "Bgr24"}
    assert metadata["geometry"]["uncompressed_layer0_bytes"] == 9893769117

    assert metadata["document"]["pixel_type"] == "Bgr24"
    assert metadata["document"]["sizes"]["M"] == 1637
    assert metadata["document"]["original_image_name"].endswith("T1-029.czi")
    assert metadata["document"]["compression"] == "JpegXr"
    assert metadata["scaling"]["axes"]["X"]["meters_per_pixel"] == pytest.approx(
        2.2008792512608787e-07
    )
    assert metadata["channels"][0]["name"] == "Bright"
    assert metadata["channels"][0]["contrast_method"] == "Brightfield"
    assert metadata["camera"]["white_balance"] == "0.46375702197229,0.6194301907734,1"
    assert metadata["camera"]["shading_reference"] is False
    assert metadata["display"][0]["gamma"] == pytest.approx(0.45)
    assert metadata["instrument"]["objectives"][0]["nominal_magnification"] == 20
    assert metadata["tile_setup"]["overlap"] == pytest.approx(0.1)
    assert metadata["tile_setup"]["columns"] == 48
    assert metadata["tile_setup"]["rows"] == 44
    assert metadata["pyramid_background"] == "FillWhite"
    assert metadata["scenes"][0]["pyramid"]["minification_factor"] == 2
    assert metadata["scenes"][0]["pyramid"]["layers_count"] == 7

    subblocks = metadata["subblocks"]
    assert subblocks["total_count"] == 2553
    assert subblocks["coordinate_dimensions"] == ["C", "S"]
    counts = {level["zoom"]: level["count"] for level in subblocks["levels"]}
    assert counts[1.0] == 1637
    assert counts[0.0078125] == 1
    assert len(counts) == 8
    layer0_tiles = subblocks["layer0"]
    assert layer0_tiles["tile_size"] == {"width": 1600, "height": 1200}
    assert layer0_tiles["columns"] == 48
    assert layer0_tiles["rows"] == 44
    assert layer0_tiles["max_tiles_per_cell"] == 1
    assert layer0_tiles["nominal_stride_px"] == {"x": 1440, "y": 1080}
    assert layer0_tiles["pitch_px"]["x"]["mode"] == 1440
    assert layer0_tiles["grid_residual_px"]["x"]["min"] >= -80
    assert layer0_tiles["grid_residual_px"]["x"]["max"] <= 80
    assert layer0_tiles["grid_residual_px"]["y"]["min"] >= -80
    assert layer0_tiles["grid_residual_px"]["y"]["max"] <= 80
    coarsest = subblocks["levels"][-1]
    assert coarsest["physical_sizes"] == [{"width": 542, "height": 373, "count": 1}]
    assert coarsest["compression"] == {"JpgXr": 1}
