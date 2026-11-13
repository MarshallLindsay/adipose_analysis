"""Initialized Lightning counter: a chunk image in, a macrophage count out."""

import lightning.pytorch as pl
import pytest
import torch

from nn.data import collate_chunks
from nn.model import available_architectures, load_model


def test_load_model_defaults_to_the_small_cnn():
    model = load_model()

    assert isinstance(model, pl.LightningModule)
    assert model.hparams.architecture == "small_cnn"
    assert model.hparams.network_kwargs == {}
    assert available_architectures() == ("small_cnn",)


def test_load_model_rejects_an_unknown_architecture():
    with pytest.raises(ValueError, match="small_cnn"):
        load_model("no-such-model")


def test_load_model_passes_network_kwargs_through():
    model = load_model(width=8)

    assert model.hparams.network_kwargs == {"width": 8}
    narrow = sum(parameter.numel() for parameter in model.parameters())
    wide = sum(parameter.numel() for parameter in load_model(width=16).parameters())
    assert narrow < wide


def test_small_cnn_maps_a_batch_of_images_to_counts():
    model = load_model()
    image = torch.rand(2, 3, 12, 10)

    with torch.no_grad():
        counts = model(image)

    assert counts.shape == (2,)
    assert counts.dtype == torch.float32
    assert torch.all(counts >= 0)


def test_one_initialization_accepts_two_spatial_sizes():
    model = load_model()

    with torch.no_grad():
        small = model(torch.rand(1, 3, 8, 8))
        large = model(torch.rand(1, 3, 24, 16))

    assert small.shape == large.shape == (1,)


def test_small_cnn_counts_a_padded_loader_batch():
    model = load_model()
    batch = collate_chunks(
        [
            {
                "image": torch.rand(3, 8, 8),
                "count": torch.tensor(1.0),
                "chunk_index": 0,
                "row": 0,
                "column": 0,
                "slide": "a",
            },
            {
                "image": torch.rand(3, 9, 12),
                "count": torch.tensor(0.0),
                "chunk_index": 1,
                "row": 0,
                "column": 1,
                "slide": "b",
            },
        ]
    )

    with torch.no_grad():
        counts = model(batch["image"])

    assert counts.shape == batch["count"].shape
    assert torch.all(counts >= 0)


def test_forward_rejects_a_tensor_that_is_not_rgb():
    model = load_model()

    with pytest.raises(ValueError):
        model(torch.rand(2, 1, 8, 8))
