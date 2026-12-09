import json
import shutil

import h5py
import numpy as np
import pytest
import torch
from conftest import OBJ_SHAPE, PADDING

from ptychoml.cdtools_ext.tools import ComplexUNet, save_checkpoint
from ptychoml.recon import batch, single
from ptychoml.recon.core import footprint_object, iter_reconstruction, load_ground_truth

ITERATIONS = 3
# Options shared by the CLI tests, and the matching keyword arguments for iter_reconstruction.
CLI_ARGS = ["--obj-padding", str(PADDING), "--batch-size", "10"]
RECON_KWARGS = {"obj_padding": PADDING, "batch_size": 10}


@pytest.fixture
def ml_ckpt(tmp_path):
    """A checkpoint of a small random network, built for a shape other than the scan's object."""
    torch.manual_seed(0)
    path = tmp_path / "net.pt"
    save_checkpoint(path, ComplexUNet(image_shape=(8, 8), depth=2, base_channels=4), scale=1.5)
    return path


class TestCore:
    def test_iter_reconstruction_yields_epochs_from_one(self, cxi):
        epochs = [e for e, _ in iter_reconstruction(cxi, iterations=ITERATIONS, **RECON_KWARGS)]
        assert epochs == [1, 2, 3]

    def test_footprint_object_has_ground_truth_shape(self, cxi):
        _, model = next(iter(iter_reconstruction(cxi, iterations=1, **RECON_KWARGS)))
        obj = footprint_object(model, PADDING)
        assert obj.shape == OBJ_SHAPE
        assert obj.dtype == np.complex64

    def test_load_ground_truth(self, cxi):
        assert load_ground_truth(cxi).shape == OBJ_SHAPE

    def test_ml_model_applies_the_network_after_the_chosen_epochs(self, cxi, ml_ckpt):
        def run(model_name):
            torch.manual_seed(0)
            objs = {}
            for epoch, model in iter_reconstruction(
                cxi, model_name, iterations=ITERATIONS, ml_checkpoint=ml_ckpt, ml_epochs=[2], **RECON_KWARGS
            ):
                objs[epoch] = footprint_object(model, PADDING)
            return model, objs

        standard, standard_objs = run("standard")
        ml, ml_objs = run("ml")
        assert ml.ml_applied == [2]
        assert np.array_equal(ml_objs[1], standard_objs[1])  # nothing before the epoch
        assert not np.array_equal(ml_objs[2], standard_objs[2])  # the epoch is yielded after the network was applied
        assert not hasattr(standard, "ml_applied")

    def test_ml_model_without_a_checkpoint_is_an_error(self, cxi):
        with pytest.raises(ValueError, match="ml_checkpoint"):
            list(iter_reconstruction(cxi, "ml", **RECON_KWARGS))

    def test_standard_model_ignores_the_ml_options(self, cxi, tmp_path):
        epochs = [e for e, _ in iter_reconstruction(cxi, ml_checkpoint=tmp_path / "missing.pt", **RECON_KWARGS)]
        assert epochs[0] == 1


class TestBatch:
    @staticmethod
    def run(sim_dir, out_dir, *extra):
        batch.main(
            [str(sim_dir), "--out-dir", str(out_dir), "--iterations", str(ITERATIONS), "--snapshot-at", "1"]
            + CLI_ARGS
            + list(extra)
        )

    def test_writes_snapshot_objects_and_meta(self, sim_dir, tmp_path):
        self.run(sim_dir, tmp_path)
        objs = np.load(tmp_path / "recon_00000.npy", mmap_mode="r")
        assert objs.shape == (2, *OBJ_SHAPE)
        assert objs.dtype == np.complex64
        assert json.loads((tmp_path / "meta.json").read_text())["iterations"] == [1, ITERATIONS]
        for epoch in (1, ITERATIONS):
            for name in ("amplitude", "phase"):
                assert (tmp_path / f"recon_00000_iter_{epoch}_obj_{name}.png").exists()
        assert not list(tmp_path.glob("*.tmp.npy"))

    def test_existing_outputs_are_skipped_unless_overwrite(self, sim_dir, tmp_path):
        out = tmp_path / "recon_00000.npy"
        self.run(sim_dir, tmp_path)
        out.write_bytes(b"keep")
        self.run(sim_dir, tmp_path)
        assert out.read_bytes() == b"keep"
        self.run(sim_dir, tmp_path, "--overwrite")
        assert out.read_bytes() != b"keep"

    def test_changed_settings_in_existing_folder_are_an_error(self, sim_dir, tmp_path):
        self.run(sim_dir, tmp_path)
        with pytest.raises(SystemExit):
            self.run(sim_dir, tmp_path, "--lr", "0.5")

    def test_snapshot_beyond_iterations_is_an_error(self, sim_dir, tmp_path):
        with pytest.raises(SystemExit):
            batch.main([str(sim_dir), "--out-dir", str(tmp_path), "--iterations", "2", "--snapshot-at", "5"])

    def test_standard_meta_has_no_ml_settings(self, sim_dir, tmp_path):
        self.run(sim_dir, tmp_path)
        assert not {"ml_checkpoint", "ml_epochs"} & json.loads((tmp_path / "meta.json").read_text()).keys()

    def test_ml_model_records_its_settings(self, sim_dir, tmp_path, ml_ckpt):
        self.run(sim_dir, tmp_path, "--model", "ml", "--ml-checkpoint", str(ml_ckpt), "--ml-epochs", "2", "1", "2")
        meta = json.loads((tmp_path / "meta.json").read_text())
        assert meta["model"] == "ml"
        assert meta["ml_epochs"] == [1, 2]
        assert meta["ml_checkpoint"] == str(ml_ckpt)
        assert np.load(tmp_path / "recon_00000.npy", mmap_mode="r").shape == (2, *OBJ_SHAPE)

    def test_changed_ml_epochs_in_existing_folder_are_an_error(self, sim_dir, tmp_path, ml_ckpt):
        args = ["--model", "ml", "--ml-checkpoint", str(ml_ckpt)]
        self.run(sim_dir, tmp_path, *args, "--ml-epochs", "2")
        with pytest.raises(SystemExit):
            self.run(sim_dir, tmp_path, *args, "--ml-epochs", "1")

    def test_ml_epochs_beyond_iterations_are_an_error(self, sim_dir, tmp_path, ml_ckpt):
        with pytest.raises(SystemExit):
            self.run(sim_dir, tmp_path, "--model", "ml", "--ml-checkpoint", str(ml_ckpt), "--ml-epochs", "9")

    def test_ml_model_without_a_checkpoint_is_an_error(self, sim_dir, tmp_path):
        with pytest.raises(SystemExit):
            self.run(sim_dir, tmp_path, "--model", "ml", "--ml-checkpoint", str(tmp_path / "missing.pt"))

    def test_ml_model_needs_a_checkpoint_to_be_named(self, sim_dir, tmp_path):
        with pytest.raises(SystemExit):
            self.run(sim_dir, tmp_path, "--model", "ml")


class TestSingle:
    def test_saves_final_and_snapshot_results(self, cxi, tmp_path):
        out = tmp_path / "final.h5"
        single.main(
            ["--cxi", str(cxi), "--out", str(out), "--iterations", str(ITERATIONS), "--snapshot-at", "2"] + CLI_ARGS
        )
        names = {p.name for p in tmp_path.iterdir()}
        assert {"final.h5", "final_obj_amplitude.png", "final_obj_phase.png", "final_summary.png"} <= names
        assert {"sim_00000_standard_iter_2.h5", "sim_00000_standard_iter_2_obj_phase.png"} <= names
        for path, iterations in ((out, ITERATIONS), (tmp_path / "sim_00000_standard_iter_2.h5", 2)):
            with h5py.File(path) as f:
                assert f["nll_history"].shape == (iterations,)

    def test_runs_with_different_settings_get_their_own_folders(self, cxi, tmp_path, monkeypatch):
        monkeypatch.setattr(single, "SINGLE_DIR", tmp_path / "out")
        for lr in ("0.01", "0.02"):  # the default, then a changed value
            single.main(["--cxi", str(cxi), "--iterations", "1", "--lr", lr])
        folders = {p.name for p in (tmp_path / "out").iterdir()}
        data = cxi.parent.parent.name  # simulated scans are named after their dataset too
        assert folders == {f"sim_00000_{data}_standard_lr{lr}_batch-size5_obj-padding20" for lr in ("0.01", "0.02")}

    def test_same_scan_name_in_different_datasets_gets_its_own_folders(self, cxi, tmp_path, monkeypatch):
        monkeypatch.setattr(single, "SINGLE_DIR", tmp_path / "out")
        other = tmp_path / "other_dataset" / "simulated" / cxi.name
        other.parent.mkdir(parents=True)
        shutil.copy(cxi, other)
        for path in (cxi, other):
            single.main(["--cxi", str(path), "--iterations", "1"] + CLI_ARGS)
        assert len(list((tmp_path / "out").iterdir())) == 2

    def test_different_networks_with_the_same_file_name_get_their_own_folders(self, cxi, tmp_path, monkeypatch):
        monkeypatch.setattr(single, "SINGLE_DIR", tmp_path / "out")
        for name in ("a", "b"):  # the same folder name and file name, as for MLflow's artifacts/tunet.pt
            torch.manual_seed(ord(name))
            path = tmp_path / name / "artifacts" / "tunet.pt"
            path.parent.mkdir(parents=True)
            save_checkpoint(path, ComplexUNet(image_shape=(8, 8), depth=2, base_channels=4), scale=1.5)
            args = ["--cxi", str(cxi), "--model", "ml", "--ml-checkpoint", str(path), "--ml-epochs", "2"]
            single.main(args + ["--iterations", str(ITERATIONS)] + CLI_ARGS)
        assert len(list((tmp_path / "out").iterdir())) == 2

    def test_ml_model_saves_results(self, cxi, tmp_path, ml_ckpt):
        out = tmp_path / "final.h5"
        single.main(
            ["--cxi", str(cxi), "--out", str(out), "--iterations", str(ITERATIONS), "--model", "ml"]
            + ["--ml-checkpoint", str(ml_ckpt), "--ml-epochs", "2"]
            + CLI_ARGS
        )
        assert {"final.h5", "final_summary.png"} <= {p.name for p in tmp_path.iterdir()}
