"""Train a macrophage counter from a YAML file of training parameters."""

import argparse

import lightning.pytorch as pl
import torch
import yaml

from nn.data import MacrophageCountDataModule
from nn.model import MacrophageCountModel


_TOP_LEVEL = ("seed", "data", "model", "trainer")

_DATA_FIELDS = (
    "results_dir",
    "data_dir",
    "batch_size",
    "num_workers",
    "val_fraction",
    "include_zeros",
    "skip_background",
    "division",
    "slides",
)

_MODEL_FIELDS = (
    "architecture",
    "network",
    "learning_rate",
    "weight_decay",
    "loss",
    "optimizer",
)

_TRAINER_FIELDS = (
    "max_epochs",
    "accelerator",
    "devices",
    "precision",
    "float32_matmul_precision",
    "log_every_n_steps",
    "gradient_clip_val",
    "default_root_dir",
    "enable_progress_bar",
    "enable_checkpointing",
    "deterministic",
    "logger",
    "limit_train_batches",
    "limit_val_batches",
)

_DIVISIONS = ("stride", "tile")
_MATMUL_PRECISIONS = ("highest", "high", "medium")


def load_train_config(path) -> dict:
    """Read a training YAML file and return the checked parameter mapping."""
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return normalize_train_config(raw)


def normalize_train_config(raw) -> dict:
    """Check ``raw`` and return the mapping :func:`train` consumes.

    Every field in the training file is required. Unknown fields are rejected
    so a typo cannot silently fall back to a default.
    """
    top = _exact_keys(raw, "config", _TOP_LEVEL)
    data = _exact_keys(top["data"], "data", _DATA_FIELDS)
    model = _exact_keys(top["model"], "model", _MODEL_FIELDS)
    trainer = _exact_keys(top["trainer"], "trainer", _TRAINER_FIELDS)
    network = _mapping(model["network"], "model.network")
    if not all(isinstance(key, str) for key in network):
        raise ValueError("model.network keys must be strings")
    return {
        "seed": _int(top["seed"], "seed"),
        "data": {
            "results_dir": _text(data["results_dir"], "data.results_dir"),
            "data_dir": _text(data["data_dir"], "data.data_dir"),
            "batch_size": _int(data["batch_size"], "data.batch_size", minimum=1),
            "num_workers": _int(data["num_workers"], "data.num_workers", minimum=0),
            "val_fraction": _fraction(data["val_fraction"], "data.val_fraction"),
            "include_zeros": _bool(data["include_zeros"], "data.include_zeros"),
            "skip_background": _bool(data["skip_background"], "data.skip_background"),
            "division": _choice(data["division"], "data.division", _DIVISIONS),
            "slides": _slides(data["slides"]),
        },
        "model": {
            "architecture": _text(model["architecture"], "model.architecture"),
            "network": dict(network),
            "learning_rate": _float(model["learning_rate"], "model.learning_rate", minimum=0, positive=True),
            "weight_decay": _float(model["weight_decay"], "model.weight_decay", minimum=0),
            "loss": _text(model["loss"], "model.loss"),
            "optimizer": _text(model["optimizer"], "model.optimizer"),
        },
        "trainer": {
            "max_epochs": _int(trainer["max_epochs"], "trainer.max_epochs", minimum=1),
            "accelerator": _text(trainer["accelerator"], "trainer.accelerator"),
            "devices": _devices(trainer["devices"]),
            "precision": _precision(trainer["precision"]),
            "float32_matmul_precision": _choice(
                trainer["float32_matmul_precision"],
                "trainer.float32_matmul_precision",
                _MATMUL_PRECISIONS,
            ),
            "log_every_n_steps": _int(trainer["log_every_n_steps"], "trainer.log_every_n_steps", minimum=1),
            "gradient_clip_val": _optional_positive(trainer["gradient_clip_val"], "trainer.gradient_clip_val"),
            "default_root_dir": _text(trainer["default_root_dir"], "trainer.default_root_dir"),
            "enable_progress_bar": _bool(trainer["enable_progress_bar"], "trainer.enable_progress_bar"),
            "enable_checkpointing": _bool(trainer["enable_checkpointing"], "trainer.enable_checkpointing"),
            "deterministic": _bool(trainer["deterministic"], "trainer.deterministic"),
            "logger": _bool(trainer["logger"], "trainer.logger"),
            "limit_train_batches": _batch_limit(trainer["limit_train_batches"], "trainer.limit_train_batches"),
            "limit_val_batches": _batch_limit(trainer["limit_val_batches"], "trainer.limit_val_batches"),
        },
    }


def train(config, *, reader=None) -> pl.Trainer:
    """Fit the counter described by ``config``.

    ``config`` is a path to a YAML file or a mapping in that file's shape.
    ``reader`` replaces the CZI decoder, which is how tests supply images
    without opening a slide. Returns the fitted trainer.
    """
    if not isinstance(config, dict):
        config = load_train_config(config)
    else:
        config = normalize_train_config(config)

    pl.seed_everything(config["seed"], workers=True, verbose=False)
    data_cfg = config["data"]
    module = MacrophageCountDataModule(
        results_dir=data_cfg["results_dir"],
        data_dir=data_cfg["data_dir"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        val_fraction=data_cfg["val_fraction"],
        seed=config["seed"],
        include_zeros=data_cfg["include_zeros"],
        skip_background=data_cfg["skip_background"],
        division=data_cfg["division"],
        slides=data_cfg["slides"],
        reader=reader,
    )
    module.setup()
    try:
        if len(module.train_dataset) == 0:
            detail = ""
            if module.missing:
                detail = "; no CZI in the data directory for " + ", ".join(module.missing)
            raise RuntimeError(f"no reviewed chunks to train on{detail}")
        _report_split(module)
        model_cfg = config["model"]
        model = MacrophageCountModel(
            architecture=model_cfg["architecture"],
            network_kwargs=model_cfg["network"],
            learning_rate=model_cfg["learning_rate"],
            weight_decay=model_cfg["weight_decay"],
            loss=model_cfg["loss"],
            optimizer=model_cfg["optimizer"],
        )
        trainer_kwargs = dict(config["trainer"])
        matmul_precision = trainer_kwargs.pop("float32_matmul_precision")
        previous_matmul = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(matmul_precision)
        try:
            trainer = pl.Trainer(**trainer_kwargs)
            val_loader = module.val_dataloader() if len(module.val_dataset) else None
            trainer.fit(model, module.train_dataloader(), val_loader)
            return trainer
        finally:
            torch.set_float32_matmul_precision(previous_matmul)
    finally:
        module.train_dataset.close()
        module.val_dataset.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a macrophage counter from a YAML config.")
    parser.add_argument("config", help="YAML file of training parameters.")
    args = parser.parse_args(argv)
    train(args.config)


def _report_split(module: MacrophageCountDataModule) -> None:
    print(f"chunks: {len(module.train_dataset)} train, {len(module.val_dataset)} validation")
    if module.missing:
        print("slides with no CZI in the data directory: " + ", ".join(module.missing))


def _exact_keys(value, label: str, keys: tuple[str, ...]) -> dict:
    mapping = _mapping(value, label)
    unknown = sorted(set(mapping) - set(keys))
    missing = sorted(set(keys) - set(mapping))
    if missing or unknown:
        parts = []
        if missing:
            parts.append("missing " + ", ".join(missing))
        if unknown:
            parts.append("unknown " + ", ".join(unknown))
        raise ValueError(f"{label}: {'; '.join(parts)}")
    return mapping


def _mapping(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _int(value, label: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _float(value, label: str, minimum: float, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    number = float(value)
    if positive and number <= 0:
        raise ValueError(f"{label} must be positive")
    if number < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return number


def _bool(value, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be true or false")
    return value


def _text(value, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _choice(value, label: str, choices: tuple[str, ...]) -> str:
    if value not in choices:
        known = ", ".join(choices)
        raise ValueError(f"{label} must be one of {known}")
    return value


def _fraction(value, label: str) -> float:
    number = _float(value, label, minimum=0)
    if number > 1:
        raise ValueError(f"{label} must be between 0 and 1")
    return number


def _slides(value) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError("data.slides must be a list of slide file names, or null for every slide")
    return list(value)


def _devices(value):
    if value == "auto":
        return "auto"
    return _int(value, "trainer.devices", minimum=1)


def _precision(value):
    if value in (16, 32, 64):
        return value
    if isinstance(value, str) and value:
        return value
    raise ValueError("trainer.precision must be 16, 32, 64, or a Lightning precision name")


def _optional_positive(value, label: str) -> float | None:
    if value is None:
        return None
    number = _float(value, label, minimum=0, positive=True)
    return number


def _batch_limit(value, label: str):
    """``None`` uses every batch. An int is a batch count. A float is a fraction."""
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, int):
        return _int(value, label, minimum=1)
    if isinstance(value, float):
        if not 0 < value <= 1:
            raise ValueError(f"{label} fraction must be in (0, 1]")
        return value
    raise ValueError(f"{label} must be a positive batch count, a fraction, or null")


if __name__ == "__main__":
    main()
