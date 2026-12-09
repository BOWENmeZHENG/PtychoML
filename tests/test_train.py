import re
from pathlib import Path

import yaml

from ptychoml.train.train import ROOT_DIR, checkpoint_path, load_params, metrics_path_for, model_name

PARAMS = load_params()


def test_checkpoint_folder_is_named_after_the_data_and_every_setting():
    name = model_name(Path("data/recon/training/BBBC002_iter_100"), {**PARAMS, "lr": 0.01, "depth": 4})
    assert name.startswith("BBBC002_iter_100_")
    assert "_lr0.01_" in name
    assert "_depth4_" in name


def test_different_settings_give_different_checkpoints(tmp_path):
    recon = Path("BBBC002_iter_100")
    paths = {checkpoint_path(recon, {**PARAMS, "seed": seed}, tmp_path) for seed in range(3)}
    assert len(paths) == 3
    assert all(path.parent.parent == tmp_path and path.name == "tunet.pt" for path in paths)


def test_dvc_stage_declares_the_checkpoint_that_train_writes():
    """The train stage writes to the default --out, so its `outs` in dvc.yaml must spell the same path."""
    everything = yaml.safe_load((ROOT_DIR / "params.yaml").read_text())

    def render(text: str) -> str:
        def lookup(match):
            value = everything
            for key in match.group(1).split("."):
                value = value[key]
            return str(value)

        return re.sub(r"\$\{([^}]+)\}", lookup, text)

    stage = yaml.safe_load((ROOT_DIR / "dvc.yaml").read_text())["stages"]["train"]
    declared = [render(out) for out in stage["outs"]]
    recon_dir = next(
        Path(render(dep)) for dep in stage["deps"] if isinstance(dep, str) and dep.startswith("data/recon/training/")
    )
    assert declared == [checkpoint_path(recon_dir, PARAMS).relative_to(ROOT_DIR).as_posix()]
    metrics = [render(next(iter(entry))) for entry in stage["metrics"]]  # each entry is {path: {cache: false}}
    assert metrics == [metrics_path_for(recon_dir, PARAMS).relative_to(ROOT_DIR).as_posix()]


def test_metrics_go_in_a_folder_named_like_the_network(tmp_path):
    recon = Path("BBBC002_iter_100")
    metrics = metrics_path_for(recon, PARAMS, tmp_path)
    assert metrics.name == "train.json"
    assert metrics.parent.name == checkpoint_path(recon, PARAMS).parent.name
