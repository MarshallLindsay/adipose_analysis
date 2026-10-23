import os

from conftest import CZI_FILENAMES, OTHER_FILENAME
from utils import (
    create_directory,
    get_file_paths,
    get_num_files_extension,
    inspect_input_data_directory,
    create_directories_for_results,
)


def test_get_file_paths_returns_matching_files(sample_data_dir):
    paths = get_file_paths(sample_data_dir, ".czi")
    assert {os.path.basename(path) for path in paths} == set(CZI_FILENAMES)


def test_get_file_paths_skips_other_extensions(sample_data_dir):
    paths = get_file_paths(sample_data_dir, ".czi")
    assert OTHER_FILENAME not in {os.path.basename(path) for path in paths}


def test_get_num_files_extension_counts_matching_files(sample_data_dir):
    assert get_num_files_extension(sample_data_dir, ".czi") == len(CZI_FILENAMES)


def test_inspect_input_data_directory_returns_count_and_paths(sample_data_dir):
    count, paths = inspect_input_data_directory(sample_data_dir, ".czi")
    assert count == len(paths) == len(CZI_FILENAMES)
    assert {os.path.basename(path) for path in paths} == set(CZI_FILENAMES)


def test_create_directory_makes_a_new_directory(sample_data_dir):
    new_dir = os.path.join(sample_data_dir, "output")
    assert create_directory(new_dir) == new_dir
    assert os.path.isdir(new_dir)


def test_create_directory_leaves_an_existing_directory(sample_data_dir):
    assert create_directory(sample_data_dir) == sample_data_dir
    assert set(os.listdir(sample_data_dir)) == set(CZI_FILENAMES) | {OTHER_FILENAME}


def test_create_directories_for_results_creates_directories_for_each_path(sample_data_dir):
    paths = get_file_paths(sample_data_dir, ".czi")
    results_dir = sample_data_dir.parent / "results"
    output_paths = create_directories_for_results(results_dir, paths)
    expected = {os.path.join(results_dir, name) for name in CZI_FILENAMES}
    assert set(output_paths) == expected
    assert all(os.path.isdir(path) for path in output_paths)
    assert set(os.listdir(sample_data_dir)) == set(CZI_FILENAMES) | {OTHER_FILENAME}