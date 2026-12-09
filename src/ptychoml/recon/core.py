"""Shared pieces of the reconstruction command-line tools: models, defaults, the optimizer loop and state extraction."""

import argparse
import math
from collections.abc import Iterator
from pathlib import Path

import cdtools
import h5py
import numpy as np
import torch

from ptychoml.cdtools_ext import MLAugmentedPtycho
from ptychoml.cdtools_ext.tools import load_checkpoint
from ptychoml.evaluation.metrics import PoissonNLLTracker

__all__ = [
    "BS",
    "GT_OBJ",
    "ITERATIONS",
    "LR",
    "ML_EPOCHS",
    "MODELS",
    "OBJ_PADDING",
    "OUT_DIR",
    "PROCESSED_DIR",
    "add_recon_args",
    "footprint_object",
    "iter_reconstruction",
    "load_ground_truth",
    "probe_array",
    "validate_recon_args",
]

ROOT_DIR = Path(__file__).parents[3]
PROCESSED_DIR = ROOT_DIR / "data/processed"
OUT_DIR = ROOT_DIR / "data/recon"
MODELS = {
    "standard": cdtools.models.FancyPtycho,
    "ml": MLAugmentedPtycho,
}
ITERATIONS = 100
LR = 0.002
BS = 5
OBJ_PADDING = 20
ML_EPOCHS = [5]  # the network maps iteration 5 to iteration 100 (params.yaml, train.input_iter)
MODELS_DIR = ROOT_DIR / "models"  # one folder per trained network, written by ptychoml.train.train
GT_OBJ = "entry_1/image_1/data"  # ground-truth object written by ptychoml.data.simulate


def add_recon_args(parser: argparse.ArgumentParser) -> None:
    """Add the options that configure one reconstruction run."""
    parser.add_argument("--model", choices=MODELS, default="standard", help="Model to use, either 'standard' or 'ml'")
    parser.add_argument("--iterations", type=int, default=ITERATIONS, help="Number of optimization iterations")
    parser.add_argument("--lr", type=float, default=LR, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=BS, help="Batch size")
    parser.add_argument(
        "--obj-padding", type=int, default=OBJ_PADDING, help="Object padding in pixels around the scanned area"
    )
    parser.add_argument("--device", default=None, help="Torch device, e.g. 'cuda' or 'mps' (default: CPU)")
    parser.add_argument(
        "--ml-checkpoint",
        type=Path,
        default=None,
        help="Network checkpoint from ptychoml.train.train, e.g. models/<data and settings>/tunet.pt. "
        "Required by --model ml",
    )
    parser.add_argument(
        "--ml-epochs",
        type=int,
        nargs="+",
        default=ML_EPOCHS,
        metavar="ITER",
        help="Apply the network after these iterations, e.g. '--ml-epochs 5 10 20'. Used by --model ml",
    )


def available_checkpoints() -> str:
    """The trained networks under models/, newest first, as text for an error message."""
    found = sorted(MODELS_DIR.glob("*/*.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
    return "\n  ".join(["found:", *(str(p.relative_to(ROOT_DIR)) for p in found)]) if found else "train a network first"


def validate_recon_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit with a usage error if ``--model ml`` was given without a checkpoint or with epochs outside the run."""
    if args.model != "ml":
        return
    if args.ml_checkpoint is None:
        parser.error(f"--model ml needs --ml-checkpoint, one of the trained networks: {available_checkpoints()}")
    if not args.ml_checkpoint.is_file():
        parser.error(f"--ml-checkpoint {args.ml_checkpoint} does not exist; {available_checkpoints()}")
    if any(not 1 <= n <= args.iterations for n in args.ml_epochs):
        parser.error(f"--ml-epochs values must be between 1 and --iterations ({args.iterations})")


def iter_reconstruction(
    cxi: str | Path,
    model_name: str = "standard",
    iterations: int = ITERATIONS,
    lr: float = LR,
    batch_size: int = BS,
    obj_padding: int = OBJ_PADDING,
    device: str | None = None,
    ml_checkpoint: str | Path | None = None,
    ml_epochs: list[int] | tuple[int, ...] = ML_EPOCHS,
) -> Iterator[tuple[int, cdtools.models.CDIModel]]:
    """Reconstruct ``cxi`` and yield ``(epoch, model)`` after each iteration, with epochs counted from 1.

    With ``model_name="ml"``, the network in ``ml_checkpoint`` is applied to the object after each epoch in
    ``ml_epochs``, before that epoch is yielded. It is rebuilt for the shape of the (padded) object, with the trained
    weights. ``ml_checkpoint`` and ``ml_epochs`` are ignored by the standard model.

    ``model.nll_history`` holds the Poisson NLL of every iteration so far (see ``ptychoml.evaluation.metrics``). The
    network's effect on it shows from the iteration after the one it is applied at.

    The same model object is yielded every time, so copy whatever you need before advancing.
    """
    dataset = cdtools.datasets.Ptycho2DDataset.from_cxi(str(cxi))
    model = MODELS[model_name].from_dataset(dataset, obj_padding=obj_padding)
    if model_name == "ml":
        if ml_checkpoint is None:
            raise ValueError("model_name='ml' needs ml_checkpoint, a network saved by ptychoml.train.train")
        # Building the network draws random initial weights. Without this, the batch order of the run would differ
        # from the standard model's with the same seed, and the two could not be compared before the network is applied.
        with torch.random.fork_rng(devices=[]):
            net, scale = load_checkpoint(ml_checkpoint, image_shape=tuple(model.obj.shape[-2:]))
        model.set_ml(net, ml_epochs, scale=scale)
    if device:
        dataset.get_as(device=device)
        model.to(device=device)
    model.loss = tracker = PoissonNLLTracker(model.loss)
    model.nll_history = []
    n_batches = math.ceil(len(dataset) / batch_size)
    # One Adam_optimize call for the whole run: calling it twice would reset the optimizer state.
    for epoch, _loss in enumerate(model.Adam_optimize(iterations, dataset, lr=lr, batch_size=batch_size), start=1):
        model.nll_history.append(tracker.pop(n_batches))
        yield epoch, model


def footprint_object(model: cdtools.models.CDIModel, obj_padding: int) -> np.ndarray:
    """Complex64 (H, W) first object mode, cropped to the full scanned footprint (positions plus probe size).

    Removing the padding gives the same shape as the ground truth. ``model.obj_view_slice`` is smaller: it only spans
    the probe centres.
    """
    obj = model.obj.detach().cpu()
    if obj.dim() > 2:
        obj = obj[0]
    if obj_padding:
        obj = obj[obj_padding:-obj_padding, obj_padding:-obj_padding]
    return obj.numpy().astype(np.complex64)


def probe_array(model: cdtools.models.CDIModel) -> np.ndarray:
    """Complex64 (modes, h, w) probe of the model."""
    return model.probe.detach().cpu().numpy().astype(np.complex64)


def load_ground_truth(cxi: str | Path) -> np.ndarray | None:
    """Complex64 ground-truth object stored in a simulated .cxi, or ``None`` for real data."""
    with h5py.File(cxi) as f:
        return f[GT_OBJ][()].astype(np.complex64) if GT_OBJ in f else None
