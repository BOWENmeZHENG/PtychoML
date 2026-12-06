import json

import numpy as np
import pytest
from conftest import OBJ_SHAPE, PADDING

from ptychoml.recon import batch, single
from ptychoml.recon.core import footprint_object, iter_reconstruction, load_ground_truth

ITERATIONS = 3
# Options shared by the CLI tests, and the matching keyword arguments for iter_reconstruction.
CLI_ARGS = ["--obj-padding", str(PADDING), "--batch-size", "10"]
RECON_KWARGS = {"obj_padding": PADDING, "batch_size": 10}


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


class TestSingle:
    def test_saves_final_and_snapshot_results(self, cxi, tmp_path):
        out = tmp_path / "final.h5"
        single.main(
            ["--cxi", str(cxi), "--out", str(out), "--iterations", str(ITERATIONS), "--snapshot-at", "2"] + CLI_ARGS
        )
        names = {p.name for p in tmp_path.iterdir()}
        assert {"final.h5", "final_obj_amplitude.png", "final_obj_phase.png", "final_summary.png"} <= names
        assert {"sim_00000_standard_iter_2.h5", "sim_00000_standard_iter_2_obj_phase.png"} <= names
