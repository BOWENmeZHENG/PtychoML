# PtychoML

**A learned fast-forward operator for iterative ptychographic reconstruction**

[![CI](https://github.com/BOWENmeZHENG/PtychoML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BOWENmeZHENG/PtychoML/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Paper](https://img.shields.io/badge/IUCrJ-10.1107%2FS2052252526010419-9e0b0f)](https://doi.org/10.1107/S2052252526010419)

Iterative ptychography solvers are physically grounded but can be slow to converge. Instead of replacing the solver with a neural network, we let it warm up, apply a U-Net **once** to jump the object estimate toward convergence, and then resume the physics-based iterations. This way, we achieve faster reconstruction while maintaining physical validity.

![Ptychographic reconstruction with a U-Net fast-forward step: (a) overall workflow, (b) what the network learns, (c) one solver iteration](docs/images/framework.png)

*Figure 1 of [the paper](https://doi.org/10.1107/S2052252526010419) (CC BY 4.0), showing its experimental data. (a) Overall workflow. (b) The network learns to map the object at iteration 5 to the object at iteration 100. (c) Inside the solver loop, it updates the object only once, at iteration i<sub>ML</sub>.*

This project shares only its idea with my first-author paper, [*Machine-learning-augmented acceleration of iterative ptychographic reconstruction*](https://doi.org/10.1107/S2052252526010419) (IUCrJ). The code was developed from scratch, with an entirely different structure from the paper's unpublished code. It is built on [cdtools](https://github.com/cdtools-developers/cdtools), a PyTorch library for ptychography reconstruction using automatic differentiation, and uses scans simulated from public [BBBC002](https://bbbc.broadinstitute.org/BBBC002) microscopy images instead of the paper's private beamline data.

## Pipeline

Three DVC stages, defined in [`dvc.yaml`](dvc.yaml), train the network: `process_raw`, `generate_train_data` and `train`. The trained network is then applied at inference.

### Simulate scans

`process_raw` takes random crops of each microscopy image, rotates them by multiples of 90° and drops those that are only background. Each remaining crop becomes a complex object with amplitude *A* and phase *ϕ*, which is scanned with a probe *P* to simulate one diffraction pattern *I* per scan position.

![A raw microscopy image is processed into objects with amplitude and phase, and each object is simulated with a probe into diffraction patterns](docs/images/process_raw.png)

### Learn the fast-forward step

`generate_train_data` runs a standard reconstruction on every scan and saves the object at iterations 5 and 100. `train` then trains a U-Net to map the first snapshot to the second, with the real and imaginary parts of the object as two channels. The figure shows the object phase for three scans.

![Standard reconstruction takes each object from iteration 5 to iteration 100, and a U-Net learns to map the first to the second](docs/images/train.png)

### Inference

A new scan is reconstructed as usual for 5 iterations, the trained U-Net updates the object once, and the iterations resume. As in the paper, the result is compared with a standard reconstruction of the same scan using the Poisson negative log-likelihood (NLL):

```math
\mathcal{L} = \sum_k \left( I_k - I_k^{\mathrm{exp}} \log I_k \right)
```

Here *I<sub>k</sub>* and *I<sub>k</sub>*<sup>exp</sup> are the predicted and measured diffraction intensities. Lower is better, and no ground-truth object is needed.

The figure compares the two on `sim_00128` and `sim_00171`, simulated scans from the validation set, which the network did not train on. After the U-Net step, the NLL of the ML-augmented run drops faster than that of the standard run, and the two are about level from iteration 20 on.

![Standard and ML-augmented reconstructions of two scans next to the ground truth, in amplitude and phase, each scan next to its Poisson NLL curves](docs/images/inference.png)

*Amplitude and phase after 5 and 10 iterations, next to the Poisson NLL of the first 25 iterations. The diagonal gradient in the reconstructed phase images is a linear phase ramp, which ptychography cannot determine when the probe is also reconstructed. Made with [`scripts/make_readme_inference.py`](scripts/make_readme_inference.py).*

## Setup

You need git, [uv](https://docs.astral.sh/uv/) and a copy of the project's DVC storage, which holds the data and trained model and is not part of the repository. uv installs Python 3.12 and all dependencies.

```bash
git clone https://github.com/BOWENmeZHENG/PtychoML.git
cd PtychoML
uv sync                                                         # create the environment
uv run dvc remote add --local -d storage /path/to/dvc-storage   # your copy of the storage
uv run dvc pull                                                 # fetch data, model and outputs
```

## Train the network

Settings are in [`params.yaml`](params.yaml). Edit them there, so that DVC tracks the change, then run:

```bash
uv run dvc repro   # run out-of-date stages
```

Each trained network gets its own folder under `models/`, named after the training data and every `train` setting, so networks trained with different settings sit side by side and nothing is overwritten:

```
models/BBBC002_m4_N200_step4_seed123_standard_iter_100_in5_tgt100_val0.2_seed0_ep100_bs8_lr0.001_pat20_depth3_ch16_gr2_hr1/tunet.pt
```

Read it as the data (`BBBC002_..._iter_100`), then `in`/`tgt` (input and target iteration), `val` (validation fraction), `seed`, `ep` (epochs), `bs` (batch size), `lr`, `pat` (patience), `depth`, `ch` (base channels), `gr` (growth rate) and `hr` (hidden rate). The MLflow run has the same name and a `checkpoint` tag with the path, so a run in the MLflow UI leads straight to its weights. List them with `ls -t models/`. The final numbers of each training go to `metrics/<same folder name>/train.json`, and `ptychoml.evaluation.evaluate` writes its summary next to them as `eval_<data and settings>.json`, so a network and its results pair up. Compare setups with `uv run dvc metrics show`.

## Reconstruct new scans

`ptychoml.recon.single` reconstructs one `.cxi` scan:

```bash
# with the trained U-Net applied to the object after iteration 5
uv run python -m ptychoml.recon.single \
    --cxi path/to/scan.cxi \
    --model ml --ml-checkpoint models/<model folder>/tunet.pt --ml-epochs 5 --iterations 100 --snapshot-at 5 6 20

# standard cdtools reconstruction of the same scan, for comparison
uv run python -m ptychoml.recon.single \
    --cxi path/to/scan.cxi \
    --model standard --iterations 100 --snapshot-at 5 6 20
```

It saves the cdtools `.h5` (with the Poisson NLL of every iteration as `nll_history`), amplitude and phase PNGs, and a summary figure with the loss and NLL curves under `data/recon/single_recon/`. Each run's folder is named after the scan (for a simulated scan, with its dataset folder, since `step4` and `step8` both have a `sim_00132`), the model and the settings (e.g. `sim_00132_BBBC002_m4_N200_step8_seed123_standard_lr0.002_batch-size5_obj-padding20`), so runs with different data or settings are kept apart. An `ml` run's name also ends with its checkpoint and a short hash of the weights. `--model ml` needs `--ml-checkpoint`, the `tunet.pt` of one of the trained networks under `models/` (see above); without it the error lists the ones it finds. `--ml-epochs` takes several iterations, e.g. `--ml-epochs 5 10 20`. The network is applied before the iteration is saved, so the iteration 5 snapshot of the `ml` run already includes it. Run `--help` for all options.

## Engineering

- **Reproducibility:** DVC records which code, settings and data produced each output, including the trained model.
- **Experiment tracking:** MLflow logs each training run's settings, metrics, validation figure and checkpoint. Browse runs with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
- **Continuous integration:** GitHub Actions runs Ruff and pytest on pull requests and pushes to `main`.

### Project layout

```
src/ptychoml/
  data/          # object preparation and scan simulation
  recon/         # single and batch reconstruction
  train/         # training pairs, training loop and tracking
  cdtools_ext/   # U-Net wrapper and cdtools model extensions
tests/           # unit tests
docs/            # figures and project status
```

### Development

```bash
uv run pytest        # tests
uv run ruff check    # lint
uv run ruff format   # format
```
