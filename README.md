# PtychoML

**A learned fast-forward operator for iterative ptychographic reconstruction**

[![CI](https://github.com/BOWENmeZHENG/PtychoML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BOWENmeZHENG/PtychoML/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Paper](https://img.shields.io/badge/IUCrJ-10.1107%2FS2052252526010419-9e0b0f)](https://doi.org/10.1107/S2052252526010419)

Iterative ptychography solvers are physically grounded but can be slow to converge. Instead of replacing the solver with a neural network, we let it warm up, apply a U-Net **once** to jump the object estimate toward convergence, and then resume the physics-based iterations. This way, we achieve faster reconstruction while maintaining physical validity. The code is built on [cdtools](https://github.com/cdtools-developers/cdtools).

> **Status:** data simulation, reconstruction and U-Net training work today. Applying the network inside a reconstruction, and measuring the speedup, are still in progress.

## About this repo

This project shares only its idea with a paper on which I am the first author: *Machine-learning-augmented acceleration of iterative ptychographic reconstruction*, IUCrJ, [doi:10.1107/S2052252526010419](https://doi.org/10.1107/S2052252526010419) (publication pending). The code here was developed from scratch, with an entirely different structure from the paper's unpublished code.

The paper trains and evaluates on private experimental data from a synchrotron beamline. This repo instead uses diffraction scans simulated from the public [BBBC002](https://bbbc.broadinstitute.org/BBBC002) microscopy images. Data, solver settings and model size differ from the paper's, so its results do not carry over to this code.

| Component | What it does | Status |
| --- | --- | --- |
| Data simulation | Turns microscopy images into complex-valued objects and simulates one scan (`.cxi`) per object | Working |
| Reconstruction | Reconstructs single scans for inspection, or whole folders as training data, with [cdtools](https://github.com/cdtools-developers/cdtools) | Working |
| Training | Trains a U-Net to map an early reconstruction to a later one, versioned with DVC and tracked with MLflow | Working |
| ML-augmented reconstruction | Applies the U-Net once inside the solver loop (`MLAugmentedPtycho`, currently identical to the standard model) | In progress |
| Evaluation | Compares convergence with and without ML, using Poisson negative log-likelihood and iterations to convergence | Planned |

## The idea

![Ptychographic reconstruction with a U-Net fast-forward step: (a) overall workflow, (b) what the network learns, (c) one solver iteration](docs/images/framework.png)

*Figure 1 of the [paper](https://doi.org/10.1107/S2052252526010419) (CC BY 4.0). The images show experimental data used in the paper, not output of this repo.*

- **(a) Workflow:** the physics-based solver warms up, the network updates the object, and the solver resumes to produce the final amplitude *A* and phase *φ*.
- **(b) What the network learns:** to map the object at an early iteration (*i* = 5) to a much later one (*i* = 100).
- **(c) Inside the loop:** each iteration compares predicted and measured diffraction amplitudes and updates the probe *P* and object *O*. The network acts on the object only once, at iteration *i*<sub>ML</sub>.

## Setup

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Large files (`data/raw`, the toy scan in `data/toy/` and the pipeline outputs) are tracked with DVC rather than git. The remote is configured per machine and is not part of the repository, so on a new clone point DVC at your copy of the storage before pulling:

```bash
uv run dvc remote add --local -d storage /path/to/dvc-storage
uv run dvc pull
```

## Pipeline

`dvc.yaml` chains three stages, with their parameters in `params.yaml`:

| Stage | Runs | Output |
| --- | --- | --- |
| `process_raw` | `ptychoml.data.prepare` | `data/processed/BBBC002_m<crops_per_image>_N<crop_size>_step<step>_seed<seed>/` |
| `generate_train_data` | `ptychoml.recon.batch` | `data/recon/training/<processed folder name>_<model>_iter_<iterations>/` |
| `train` | `ptychoml.train.train` | `models/tunet.pt` and `metrics/train.json` |

```bash
uv run dvc repro    # run the stages that are out of date
uv run dvc status   # see which ones those are
uv run dvc push     # copy new outputs to the remote
```

Edit `params.yaml` rather than passing flags if you want DVC to track a change.

`generate_train_data` keeps its output folder between runs so that an interrupted run can resume, and `batch` skips scans that already have a file. If you change the reconstruction code or the simulated data without changing the folder name, delete the output folder first, otherwise the old reconstructions are kept.

## Data preparation

`ptychoml.data.prepare` builds a simulated dataset from raw images:

1. Takes `--crops-per-image` random `--crop-size`×`--crop-size` crops from every `.tif` in the raw image directory, each rotated by a random multiple of 90°. Crops that are essentially background are dropped.
2. Converts each crop to a complex transmission function (phase and absorption both scale with image intensity).
3. Simulates a raster scan of each object with a cdtools `FancyPtycho` forward model, using the detector geometry from an existing `.cxi` and a probe from a `.npy` file.

The `process_raw` stage runs it. To run it by hand, give an output directory:

```bash
uv run python -m ptychoml.data.prepare --save-dir data/processed/my_run
```

Input paths default to the layout below; every option can be overridden (see `--help`).

| Option | Default | Description |
| --- | --- | --- |
| `--raw-data-dir` | `data/raw/BBBC002/drosophila_kc167_1_images` | Directory of raw `.tif` images |
| `--geo-cxi-path` | `data/raw/geometries/AuBalls_700ms_30nmStep_3_6SS_filter.cxi` | Geometry `.cxi` to simulate with |
| `--probe-path` | `data/raw/probes/probe_data_gen_104.npy` | Probe `.npy` file |
| `--save-dir` | required | Output directory |
| `--crops-per-image` | `prepare.crops_per_image` in `params.yaml` (`4`) | Random crops taken per image |
| `--crop-size` | `prepare.crop_size` in `params.yaml` (`200`) | Crop side length in pixels |
| `--seed` | `prepare.seed` in `params.yaml` (`123`) | Random seed |
| `--step` | `prepare.step` in `params.yaml` (`8`) | Scan step between probe positions in pixels |

DVC reruns `process_raw` when `data/raw`, `prepare.py`, `objects.py`, `simulate.py` or the `prepare` params change.

Outputs in `--save-dir`:

- `params.json`: the parameters the folder was generated with.
- `objects.npz`: complex objects (`crops`), the index of the source image for each (`source`, useful for splitting train/validation by file), and the crop parameters (`m`, `N`, `seed`).
- `simulated/sim_*.cxi`: one simulated scan per object.

The raw images come from the [BBBC002](https://bbbc.broadinstitute.org/BBBC002) Drosophila Kc167 cell dataset.

## Reconstruction

Two tools share the code in `ptychoml.recon.core`: `single` inspects one reconstruction, `batch` (see below) generates the ML training data.

`ptychoml.recon.single` reconstructs any `.cxi` scan (the toy gold-ball scan in `data/toy/` by default) with either the standard cdtools model or `MLAugmentedPtycho`:

```bash
uv run python -m ptychoml.recon.single --model standard   # or: --model ml
uv run python -m ptychoml.recon.single --cxi data/processed/BBBC002/simulated/sim_0.cxi --device mps --show
```

Options: `--cxi`, `--model`, `--iterations`, `--lr`, `--batch-size`, `--device`, `--out`, `--snapshot-at`, `--show` (see `--help`). The result is saved to `--out`, by default `data/recon/single_recon/<cxi name>_<model>/<cxi name>_<model>_iter_<iterations>.h5`, next to amplitude and phase PNGs and a `_summary.png` with the loss curve and, for simulated scans, the ground truth. `--snapshot-at` also saves earlier iterations of the same run; `--show` opens the summary in a window.

### Batch reconstruction for ML training

`ptychoml.recon.batch` reconstructs every `simulated/*.cxi` in a processed folder and saves the reconstructed complex object at chosen iterations, one `.npy` per scan:

```bash
uv run python -m ptychoml.recon.batch BBBC002_m4_N200_step8_seed123 --snapshot-at 5 50 --iterations 100 --device mps \
  --out-dir data/recon/training/my_run
```

Output goes to `--out-dir`, by default `data/recon/training/<data folder>_<model>_iter_<iterations>/`, as `recon_*.npy` (existing files are skipped, so interrupted runs resume; use `--start/--stop` to split work across processes). Each file is a complex64 array of shape (K, H, W): the object after each snapshot iteration, all from the same run (same gauge) and cropped to the full scanned footprint, so each has the same shape as the ground truth. Next to each `.npy` are amplitude and phase PNGs of every snapshot (`recon_00000_iter_5_obj_amplitude.png`, `..._obj_phase.png`) for a quick look. The folder also has a `meta.json` with the iterations and settings (a re-run with different settings into the same folder is refused). Files are uncompressed, so they load fast and can be memory-mapped with `np.load(path, mmap_mode="r")`. The ground truth is in `objects.npz` of the processed folder, and `recon_i` matches `sim_i`. To look at a single reconstruction (probe, loss, plots), use `ptychoml.recon.single`.

## Training

`ptychoml.train.train` trains a U-Net (`ComplexUNet`, real and imaginary parts as two channels) to predict the reconstructed object at `target_iter` from the object at `input_iter` of the same run, with an MSE loss. The `train` stage runs it; by hand:

```bash
uv run python -m ptychoml.train.train data/recon/training/BBBC002_m4_N200_step8_seed123_standard_iter_100 \
  --out models/experiment.pt --metrics metrics/experiment.json --device mps
```

Without `--out` and `--metrics`, a manual run overwrites the pipeline's `models/tunet.pt` and `metrics/train.json`.

Defaults come from the `train` section of `params.yaml`, and each has a command-line option (`val_fraction` is `--val-fraction`, see `--help`):

| Parameter | Value | Description |
| --- | --- | --- |
| `input_iter`, `target_iter` | `5`, `100` | Iterations used as input and target; both must have been saved by `batch` |
| `val_fraction` | `0.2` | Fraction of the source images held out for validation |
| `seed` | `0` | Seed for the split, the weights and the batch order |
| `epochs`, `patience` | `100`, `20` | Maximum epochs, and epochs without improvement before stopping |
| `batch_size`, `lr` | `8`, `0.001` | Batch size and Adam learning rate |
| `depth`, `base_channels`, `growth_rate`, `hidden_rate` | `3`, `16`, `2`, `1` | U-Net architecture |

The train/validation split is by source image, so crops of one image never land on both sides. Inputs and targets are divided by the RMS of the training inputs.

`metrics/train.json` holds the best epoch's validation loss and PSNR, next to the same numbers for the identity baseline (the input used as the prediction), which the network has to beat. It is kept in git, so `uv run dvc metrics diff` compares it with the last commit. The validation set also picks the best epoch and there is no separate test set, so these numbers are somewhat optimistic. They measure closeness to the target reconstruction, not to the ground truth.

### Experiment tracking

Each run logs its parameters, per-epoch loss and PSNR, a figure of validation examples and the checkpoint to MLflow. The store is local (`mlflow.db` and `mlruns/` in the working directory) and tracked by neither git nor DVC. `--tracking-uri` or `MLFLOW_TRACKING_URI` points it elsewhere. To browse the runs, from the repository root:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Using a checkpoint

The checkpoint stores the weights, the network configuration and the data scale:

```python
import numpy as np
import torch

from ptychoml.cdtools_ext.tools import load_checkpoint

model, scale = load_checkpoint("models/tunet.pt")
recon = np.load("data/recon/training/BBBC002_m4_N200_step8_seed123_standard_iter_100/recon_00000.npy")
x = torch.from_numpy(recon[:1])  # the first snapshot (iteration 5), shape (1, H, W)
with torch.no_grad():
    pred = model(x / scale) * scale  # complex, same shape as x
```

## Project layout

```
src/ptychoml/
  data/            # object preparation (objects.py), scan simulation (simulate.py), pipeline entry point (prepare.py)
  cdtools_ext/     # cdtools model/tool extensions
  recon/           # reconstruction: shared core (core.py), one scan (single.py), whole folder (batch.py)
  train/           # training pairs and split (data.py), training loop and MLflow tracking (train.py)
tests/             # pytest unit tests
data/              # raw, processed and toy data (large files tracked with DVC)
models/            # trained checkpoint (tracked with DVC)
metrics/           # final training metrics (tracked with git)
dvc.yaml           # DVC pipeline (process_raw, generate_train_data and train stages)
params.yaml        # parameters for the pipeline stages
```

## Development

```bash
uv run pytest      # tests
uv run ruff check  # lint
uv run ruff format # format
```
