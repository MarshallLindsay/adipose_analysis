"""YAML training run of the macrophage counter on the chunk loader."""

from pathlib import Path

import pytest
import torch
import yaml

from nn.model import MacrophageCountModel
from nn.train import load_train_config, train
from test_macrophage_data import _FakeReader, _tree


ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "configs" / "train.yaml"


def _config(tmp_path, **overrides):
    results, data = _tree(tmp_path)
    config = load_train_config(SHIPPED)
    config["data"]["results_dir"] = str(results)
    config["data"]["data_dir"] = str(data)
    config["data"]["batch_size"] = 8
    config["data"]["num_workers"] = 0
    config["model"]["network"] = {"width": 4}
    config["trainer"].update(
        {
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
            "logger": False,
            "enable_checkpointing": False,
            "enable_progress_bar": False,
            "default_root_dir": str(tmp_path / "runs"),
            "log_every_n_steps": 1,
        }
    )
    for section, values in overrides.items():
        config[section].update(values)
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_yaml_file_trains_one_epoch_and_validates(tmp_path):
    trainer = train(_config(tmp_path), reader=_FakeReader())

    assert trainer.global_step >= 1
    assert torch.isfinite(trainer.callback_metrics["train_loss"])
    assert torch.isfinite(trainer.callback_metrics["val_loss"])


def test_yaml_file_trains_when_no_slide_is_held_out(tmp_path):
    trainer = train(_config(tmp_path, data={"val_fraction": 0}), reader=_FakeReader())

    assert trainer.global_step >= 1
    assert torch.isfinite(trainer.callback_metrics["train_loss"])
    assert "val_loss" not in trainer.callback_metrics


def test_train_config_rejects_an_unknown_parameter(tmp_path):
    raw = yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))
    raw["trainer"]["momentum"] = 0.9
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="momentum"):
        load_train_config(path)


def test_train_config_rejects_an_unknown_matmul_precision(tmp_path):
    raw = yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))
    raw["trainer"]["float32_matmul_precision"] = "fast"
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="float32_matmul_precision"):
        load_train_config(path)


def test_train_config_rejects_a_missing_parameter(tmp_path):
    raw = yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))
    del raw["model"]["loss"]
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="loss"):
        load_train_config(path)


def test_model_rejects_an_unknown_loss():
    with pytest.raises(ValueError, match="mse"):
        MacrophageCountModel(loss="huber")
