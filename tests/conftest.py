"""Shared pytest fixtures. Add them here as tests need them."""

import pytest

# Filenames the directory helpers should match, plus one they should ignore.
CZI_FILENAMES = ("0806_CD14.czi", "0806_CD68.czi", "0806_HE.czi")
OTHER_FILENAME = "notes.txt"


@pytest.fixture
def sample_data_dir(tmp_path):
    """A temporary data directory with three .czi files and one other file."""
    for name in CZI_FILENAMES:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / OTHER_FILENAME).write_text("not a czi")
    return tmp_path
