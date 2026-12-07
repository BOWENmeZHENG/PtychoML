# PtychoML

**A learned fast-forward operator for iterative ptychographic reconstruction**

[![CI](https://github.com/BOWENmeZHENG/PtychoML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BOWENmeZHENG/PtychoML/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Paper](https://img.shields.io/badge/IUCrJ-10.1107%2FS2052252526010419-9e0b0f)](https://doi.org/10.1107/S2052252526010419)

Iterative ptychography solvers are physically grounded but can be slow to converge. Instead of replacing the solver with a neural network, we let it warm up, apply a U-Net **once** to jump the object estimate toward convergence, and then resume the physics-based iterations. This way, we achieve faster reconstruction while maintaining physical validity. The code is built on [cdtools](https://github.com/cdtools-developers/cdtools), a PyTorch library for ptychography reconstruction using automatic differentiation.

## About this repo

This project shares only its idea with my first-author paper, [*Machine-learning-augmented acceleration of iterative ptychographic reconstruction*](https://doi.org/10.1107/S2052252526010419) (IUCrJ, publication pending). The code was developed from scratch, with an entirely different structure from the paper's unpublished code. It uses scans simulated from public [BBBC002](https://bbbc.broadinstitute.org/BBBC002) microscopy images instead of the paper's private beamline data.

## The idea

![Ptychographic reconstruction with a U-Net fast-forward step: (a) overall workflow, (b) what the network learns, (c) one solver iteration](docs/images/framework.png)

*Figure 1 of the paper (CC BY 4.0), showing its experimental data. (a) Overall workflow. (b) The network learns to map the object at iteration 5 to the object at iteration 100. (c) Inside the solver loop, it updates the object only once, at iteration i<sub>ML</sub>.*

## Pipeline

| Stage | What it does |
| --- | --- |
| `process_raw` | Turns microscopy images into complex-valued objects and simulates one scan per object |
| `generate_train_data` | Reconstructs every scan and saves the object at iterations 5 and 100 |
| `train` | Trains a U-Net to map the first snapshot to the second |

![The process_raw stage: a raw microscopy image is processed into objects with amplitude and phase, and each object is simulated with a probe into diffraction patterns](docs/images/process_raw.png)

*The `process_raw` stage. Random crops of each raw image, rotated by multiples of 90°, become complex objects with amplitude A and phase ϕ. Each object is then scanned with the probe P to simulate its diffraction patterns I (one per scan position, one example shown).*

![The generate_train_data and train stages: standard reconstruction takes each object from iteration 5 to iteration 100, and a U-Net learns to map the first to the second](docs/images/train.png)

*The `generate_train_data` and `train` stages, with the object phase of three scans. Standard reconstruction (orange) saves each object at iterations 5 and 100. The U-Net (green) learns to map the first to the second, taking the real and imaginary parts of the complex object as two channels.*

Running it needs Python ≥ 3.12, [uv](https://docs.astral.sh/uv/) and a copy of the DVC storage, which is not part of the repository:

```bash
uv sync
uv run dvc remote add --local -d storage /path/to/dvc-storage   # once per clone
uv run dvc pull                                                 # fetch data and outputs
uv run dvc repro                                                # run out-of-date stages
```

## Reconstruct a single scan

`ptychoml.recon.single` reconstructs one `.cxi` scan. It saves the cdtools `.h5`, amplitude and phase PNGs, and a summary figure with the loss curve under `data/recon/single_recon/`.

```bash
# standard cdtools reconstruction, also saving the object after iteration 5
uv run python -m ptychoml.recon.single \
    --cxi path/to/scan.cxi \
    --model standard --iterations 100 --snapshot-at 5 6 20

# the same run with the trained U-Net applied to the object after iteration 5
uv run python -m ptychoml.recon.single \
    --cxi path/to/scan.cxi \
    --model ml --ml-checkpoint models/tunet.pt --ml-epochs 5 --iterations 100 --snapshot-at 5 6 20
```

`--model ml` needs the trained network, which the `train` stage writes to `models/tunet.pt`. `--ml-epochs` takes several iterations, e.g. `--ml-epochs 5 10 20`. The network is applied before the iteration is saved, so the iteration 5 snapshot of the `ml` run already includes it. Run `--help` for all options.

## Engineering

- **Reproducible pipeline:** DVC versions data and models and reruns only out-of-date stages. Change settings in [`params.yaml`](params.yaml) so that DVC tracks them.
- **Experiment tracking:** MLflow logs parameters, metrics, validation figures and checkpoints, and tags runs on pipeline data with its DVC hash.
- **Leakage-aware validation:** the train/validation split is by source image, and the network is compared with an identity baseline.
- **CI:** GitHub Actions runs Ruff and pytest on pull requests and pushes to `main`.

```
src/ptychoml/
  data/          # object preparation and scan simulation
  recon/         # single and batch reconstruction
  train/         # training pairs, training loop and tracking
  cdtools_ext/   # U-Net wrapper and cdtools model extensions
tests/           # unit tests
docs/            # figures and project status
```

```bash
uv run pytest        # tests
uv run ruff check    # lint
uv run ruff format   # format
```
