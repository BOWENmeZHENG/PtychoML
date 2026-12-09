"""Compare standard and ML-augmented reconstruction by Poisson NLL on the scans held out from training.

The held-out scans are the validation scans that ``ptychoml.train.train`` lists in the ``--ml-checkpoint``, so
``data_dir`` has to be the processed folder the network was trained from. Each scan is reconstructed twice with the same
seed, so the two runs are identical up to the iteration at which the network is applied.

Writes ``nll.npz`` (the NLL of every scan and iteration for both models) and ``nll.png`` to ``--out-dir``, and a summary
to ``--metrics``.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from tqdm import tqdm

from ptychoml.cdtools_ext.tools import load_val_scans
from ptychoml.recon.core import (
    MODELS,
    PROCESSED_DIR,
    ROOT_DIR,
    add_recon_args,
    iter_reconstruction,
    validate_recon_args,
)

logger = logging.getLogger(__name__)

OUT_DIR = ROOT_DIR / "data/eval"
METRICS_DIR = ROOT_DIR / "metrics"


def metrics_path_for(args: argparse.Namespace, data_dir: Path) -> Path:
    """Default summary file: ``metrics/<network folder>/eval_<data and settings>.json``.

    The folder is the one of the checkpoint (a ``models/<name>/tunet.pt`` shares its name with the folder of its
    training metrics). The file name has what else changes the result: the scans' data and the reconstruction settings.
    """
    settings = [
        data_dir.name,
        f"iter{args.iterations}",
        f"lr{args.lr}",
        f"batch-size{args.batch_size}",
        f"obj-padding{args.obj_padding}",
        f"ml-epochs{'-'.join(map(str, args.ml_epochs))}",
    ]
    return METRICS_DIR / args.ml_checkpoint.resolve().parent.name / f"eval_{'_'.join(settings)}.json"


def held_out_scans(data_dir: Path, checkpoint: Path) -> list[Path]:
    """The simulated scans of ``data_dir`` that ``checkpoint`` lists as its validation scans."""
    cxis = [data_dir / "simulated" / f"{name}.cxi" for name in load_val_scans(checkpoint)]
    if missing := [cxi.name for cxi in cxis if not cxi.is_file()]:
        raise FileNotFoundError(f"{data_dir} lacks {len(missing)} validation scans, e.g. {missing[0]}")
    return cxis


def nll_curve(cxi: Path, **kwargs) -> list[float]:
    """Reconstruct ``cxi`` and return the NLL of every iteration. kwargs are passed to ``iter_reconstruction``."""
    torch.manual_seed(0)
    *_, (_, model) = iter_reconstruction(cxi, **kwargs)
    return model.nll_history


def summarize(standard: np.ndarray, ml: np.ndarray) -> dict:
    """Summary of two (scans, iterations) NLL arrays at the last iteration. Lower NLL is better."""
    return {
        "scans": len(standard),
        "iterations": standard.shape[1],
        "final_nll_standard": float(standard[:, -1].mean()),
        "final_nll_ml": float(ml[:, -1].mean()),
        "scans_where_ml_is_lower": int((ml[:, -1] < standard[:, -1]).sum()),
    }


def save_figure(curves: dict[str, np.ndarray], path: Path) -> None:
    """Plot the NLL averaged over the scans against the iteration, one line per model."""
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    for name, nll in curves.items():
        ax.plot(np.arange(1, nll.shape[1] + 1), nll.mean(axis=0), label=name)
    ax.set(xlabel="iteration", ylabel="Poisson NLL", title=f"mean of {len(next(iter(curves.values())))} scans")
    ax.legend()
    fig.savefig(path, dpi=150)


def main(argv: list[str] | None = None) -> None:
    """Run the evaluation; argv defaults to ``sys.argv[1:]`` when ``None``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help=f"Folder under {PROCESSED_DIR.name}/ with a simulated/ subfolder")
    add_recon_args(parser)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N held-out scans")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Folder for the curves and the figure")
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Where to write the summary JSON (default: metrics/<network folder>/eval_<data and settings>.json)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.model = "ml"  # both models are run, so check the ML options whatever --model says
    validate_recon_args(parser, args)

    data_dir = args.data_dir if args.data_dir.exists() else PROCESSED_DIR / args.data_dir
    metrics_path = args.metrics or metrics_path_for(args, data_dir)
    cxis = held_out_scans(data_dir, args.ml_checkpoint)[: args.limit]
    logger.info("Evaluating %d held-out scans from %s", len(cxis), data_dir)

    curves = {name: [] for name in MODELS}
    for cxi in tqdm(cxis, desc="Evaluating", unit="scan"):
        for name in MODELS:
            curves[name].append(
                nll_curve(
                    cxi,
                    model_name=name,
                    iterations=args.iterations,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    obj_padding=args.obj_padding,
                    device=args.device,
                    ml_checkpoint=args.ml_checkpoint,
                    ml_epochs=args.ml_epochs,
                )
            )
    curves = {name: np.array(values) for name, values in curves.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "nll.npz", scans=[cxi.stem for cxi in cxis], **curves)
    save_figure(curves, args.out_dir / "nll.png")
    summary = summarize(curves["standard"], curves["ml"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Summary: %s, written to %s", summary, metrics_path)


if __name__ == "__main__":
    main()
