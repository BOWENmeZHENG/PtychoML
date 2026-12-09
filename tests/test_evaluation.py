import argparse
import json

import numpy as np
import pytest
import torch
from conftest import PADDING

from ptychoml.cdtools_ext.tools import ComplexUNet, save_checkpoint
from ptychoml.evaluation import evaluate
from ptychoml.evaluation.metrics import PoissonNLLTracker, poisson_nll
from ptychoml.recon.core import iter_reconstruction


def test_poisson_nll():
    measured = torch.tensor([[2.0, 0.0]])
    predicted = torch.tensor([[1.0, 3.0]])
    # (1 - 2 log 1) + (3 - 0 log 3)
    assert poisson_nll(measured, predicted).item() == pytest.approx(4.0)


def test_tracker_returns_the_wrapped_loss_and_averages_over_batches():
    def loss(measured, predicted):
        return torch.tensor(7.0)

    tracker = PoissonNLLTracker(loss)
    ones = torch.ones(3)
    for _ in range(2):
        assert tracker(ones, ones).item() == 7.0
    assert tracker.__name__ == "loss"
    assert tracker.pop(n_batches=2) == pytest.approx(3.0)
    assert tracker.pop(n_batches=2) == 0.0


def test_reconstruction_records_the_nll_of_every_iteration(cxi, monkeypatch):
    calls = []
    original = PoissonNLLTracker.__call__

    def spy(self, measured, predicted, **kwargs):
        calls.append(poisson_nll(measured, predicted.detach()).item())
        return original(self, measured, predicted, **kwargs)

    monkeypatch.setattr(PoissonNLLTracker, "__call__", spy)
    # One batch holds the whole scan and one calculation chunk, so each iteration makes exactly one call.
    *_, (_, model) = iter_reconstruction(cxi, iterations=3, batch_size=9, obj_padding=PADDING)
    assert model.nll_history == pytest.approx(calls)
    assert len(calls) == 3


def test_summarize():
    standard = np.array([[5.0, 3.0], [5.0, 1.0]])
    ml = np.array([[5.0, 2.0], [5.0, 2.0]])
    assert evaluate.summarize(standard, ml) == {
        "scans": 2,
        "iterations": 2,
        "final_nll_standard": 2.0,
        "final_nll_ml": 2.0,
        "scans_where_ml_is_lower": 1,
    }


def test_held_out_scans_come_from_the_checkpoint(sim_dir, tmp_path):
    net = ComplexUNet(image_shape=(8, 8), depth=2, base_channels=4)
    ckpt = tmp_path / "net.pt"

    save_checkpoint(ckpt, net, scale=1.5, val_scans=["sim_00000"])
    assert evaluate.held_out_scans(sim_dir, ckpt) == [sim_dir / "simulated" / "sim_00000.cxi"]

    save_checkpoint(ckpt, net, scale=1.5, val_scans=["sim_00000", "sim_00001"])
    with pytest.raises(FileNotFoundError, match="sim_00001"):
        evaluate.held_out_scans(sim_dir, ckpt)

    save_checkpoint(ckpt, net, scale=1.5)
    with pytest.raises(ValueError, match="train the network again"):
        evaluate.held_out_scans(sim_dir, ckpt)


def test_evaluate_writes_curves_figure_and_summary(sim_dir, tmp_path):
    torch.manual_seed(0)
    ckpt = tmp_path / "net.pt"
    net = ComplexUNet(image_shape=(8, 8), depth=2, base_channels=4)
    save_checkpoint(ckpt, net, scale=1.5, val_scans=["sim_00000"])
    evaluate.main(
        [str(sim_dir), "--iterations", "3", "--batch-size", "10", "--obj-padding", str(PADDING)]
        + ["--ml-checkpoint", str(ckpt), "--ml-epochs", "2"]
        + ["--out-dir", str(tmp_path / "eval"), "--metrics", str(tmp_path / "eval.json")]
    )
    curves = np.load(tmp_path / "eval" / "nll.npz")
    assert curves["standard"].shape == curves["ml"].shape == (1, 3)
    assert np.array_equal(curves["standard"][:, :2], curves["ml"][:, :2])  # identical until the network acts
    assert curves["standard"][0, 2] != curves["ml"][0, 2]
    assert (tmp_path / "eval" / "nll.png").exists()
    assert json.loads((tmp_path / "eval.json").read_text())["scans"] == 1


def test_default_metrics_file_is_named_after_the_network_and_the_settings(tmp_path):
    args = argparse.Namespace(
        ml_checkpoint=tmp_path / "net_folder" / "tunet.pt", iterations=100, lr=0.002, batch_size=5, obj_padding=20
    )
    args.ml_epochs = [5, 10]
    path = evaluate.metrics_path_for(args, tmp_path / "step8_data")
    assert path.parent.name == "net_folder"
    assert path.name == "eval_step8_data_iter100_lr0.002_batch-size5_obj-padding20_ml-epochs5-10.json"
