"""Initialize a Lightning model that maps a chunk image to a macrophage count."""

import lightning.pytorch as pl
import torch
from torch import nn


def _group_norm(channels: int) -> nn.GroupNorm:
    """GroupNorm with at most eight groups, for any feature width."""
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _conv_stage(in_channels: int, out_channels: int) -> nn.Sequential:
    """Stride-2 convolution that halves height and width."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
        _group_norm(out_channels),
        nn.ReLU(),
    )


class SmallCounter(nn.Module):
    """Small convolutional counter for a variable-size RGB chunk.

    Four stride-2 convolutions reduce the image. Global average pooling makes
    the linear head independent of height and width, so one set of weights
    covers a stride window and a batch padded by ``collate_chunks``. Softplus
    keeps each count at or above zero. GroupNorm keeps the features on a fixed
    scale when the batch is small or padded to different heights.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        channels = (width, width * 2, width * 4, width * 4)
        stages = []
        in_channels = 3
        for out_channels in channels:
            stages.append(_conv_stage(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_channels, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(self.features(image)).flatten(1)
        return nn.functional.softplus(self.head(pooled).squeeze(-1))


_BUILDERS: dict[str, type[nn.Module]] = {
    "small_cnn": SmallCounter,
}

_LOSSES = {
    "mse": nn.functional.mse_loss,
    "mae": nn.functional.l1_loss,
}

_OPTIMIZERS = {"adam"}


def available_architectures() -> tuple[str, ...]:
    """Names accepted by ``load_model``, in sorted order."""
    return tuple(sorted(_BUILDERS))


def build_network(architecture: str, **network_kwargs) -> nn.Module:
    """Construct the named counting network."""
    try:
        builder = _BUILDERS[architecture]
    except KeyError:
        known = ", ".join(available_architectures())
        raise ValueError(f"unknown architecture {architecture!r}; choose from {known}") from None
    return builder(**network_kwargs)


def _loss_function(name: str):
    """Reduction that compares a predicted count with the click count."""
    try:
        return _LOSSES[name]
    except KeyError:
        known = ", ".join(sorted(_LOSSES))
        raise ValueError(f"unknown loss {name!r}; choose from {known}") from None


def _check_optimizer(name: str) -> str:
    if name not in _OPTIMIZERS:
        known = ", ".join(sorted(_OPTIMIZERS))
        raise ValueError(f"unknown optimizer {name!r}; choose from {known}")
    return name


class MacrophageCountModel(pl.LightningModule):
    """Image in, macrophage count out.

    ``architecture`` selects a network from :func:`build_network`. ``loss`` is
    ``mse`` or ``mae`` against the click count. ``optimizer`` is ``adam``.
    """

    def __init__(
        self,
        architecture: str = "small_cnn",
        network_kwargs: dict | None = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        loss: str = "mse",
        optimizer: str = "adam",
    ):
        super().__init__()
        network_kwargs = dict(network_kwargs or {})
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate!r}")
        if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay!r}")
        self.save_hyperparameters()
        self.network = build_network(architecture, **network_kwargs)
        self._loss_fn = _loss_function(loss)
        _check_optimizer(optimizer)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return one count per image. ``image`` is ``N × 3 × H × W``."""
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"expected an N×3×H×W image, got {tuple(image.shape)}")
        return self.network(image)

    def training_step(self, batch, batch_idx):
        loss = self._batch_loss(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch["image"].shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._batch_loss(batch)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, batch_size=batch["image"].shape[0])

    def configure_optimizers(self):
        _check_optimizer(self.hparams.optimizer)
        return torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )

    def _batch_loss(self, batch) -> torch.Tensor:
        predicted = self(batch["image"])
        return self._loss_fn(predicted, batch["count"])


def load_model(architecture: str = "small_cnn", **network_kwargs) -> MacrophageCountModel:
    """Initialize a counter for ``architecture``. Weights are newly drawn.

    Keyword arguments are the constructor arguments of that architecture.
    """
    return MacrophageCountModel(architecture, network_kwargs)
