import numpy as np
import pytest

from utils import is_background_image, next_content_index


def test_solid_black_and_white_planes_are_background():
    assert is_background_image(np.zeros((4, 6), dtype=np.uint8))
    assert is_background_image(np.full((4, 6), 255, dtype=np.uint8))


def test_solid_black_and_white_color_images_are_background():
    assert is_background_image(np.zeros((4, 6, 3), dtype=np.uint8))
    assert is_background_image(np.full((4, 6, 3), 255, dtype=np.uint8))


def test_empty_array_is_background():
    assert is_background_image(np.zeros((0, 4), dtype=np.uint8))


def test_a_single_other_pixel_is_not_background():
    image = np.zeros((4, 6), dtype=np.uint8)
    image[1, 2] = 1
    assert not is_background_image(image)

    white = np.full((4, 6, 3), 255, dtype=np.uint8)
    white[0, 0, 1] = 254
    assert not is_background_image(white)


def test_a_mix_of_black_and_white_is_not_background():
    image = np.zeros((4, 6), dtype=np.uint8)
    image[0, 0] = 255
    assert not is_background_image(image)


def test_other_solid_values_are_not_background():
    assert not is_background_image(np.full((3, 3), 1, dtype=np.uint8))
    assert not is_background_image(np.full((3, 3), 254, dtype=np.uint8))


def test_next_content_index_skips_a_run_of_background_chunks():
    background = {0, 1, 2, 4}
    seen = []

    def is_background(index):
        seen.append(index)
        return index in background

    assert next_content_index(6, 0, 1, is_background) == 3
    assert seen == [1, 2, 3]


def test_next_content_index_walks_backward_and_does_not_return_start():
    background = {1, 3, 4}
    seen = []

    def is_background(index):
        seen.append(index)
        return index in background

    assert next_content_index(6, 5, -1, is_background) == 2
    assert seen == [4, 3, 2]


def test_next_content_index_returns_none_when_every_candidate_is_background():
    def is_background(_index):
        return True

    assert next_content_index(4, 1, 1, is_background) is None
    assert next_content_index(4, 1, -1, is_background) is None


def test_next_content_index_returns_none_when_the_walk_leaves_the_list():
    def is_background(_index):
        raise AssertionError("no candidate is inside the list")

    assert next_content_index(4, 3, 1, is_background) is None
    assert next_content_index(4, 0, -1, is_background) is None
    assert next_content_index(0, -1, 1, is_background) is None


def test_next_content_index_rejects_a_step_other_than_one():
    with pytest.raises(ValueError):
        next_content_index(3, 0, 2, lambda _index: False)
