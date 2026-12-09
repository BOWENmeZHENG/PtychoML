"""Compare the standard and ML reconstructions of one scan side by side.

Run both models with ptychoml.recon.single first, then pass the two run folders, standard first:

    uv run python scripts/compare_recon.py \
        data/recon/single_recon/sim_00132_<data>_standard_lr0.002_batch-size5_obj-padding20 \
        data/recon/single_recon/sim_00132_<data>_ml_lr0.002_batch-size5_obj-padding20_ml-epochs5_ml-checkpoint-<model>

Saves data/recon/single_recon/<scan>_<data>_compare_<ML settings>_ckpt-<hash>.png, e.g.
sim_00132_BBBC002_m4_N200_step8_seed123_compare_lr0.002_batch-size5_obj-padding20_ml-epochs5_ckpt-005d4b.png, with
amplitude and phase at every iteration both runs saved (next to the ground truth, for simulated scans) above the
Poisson NLL curves, up to --max-iteration. The <data> part is left out for runs whose folder names lack it.
"""

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
from matplotlib.figure import Figure

from ptychoml.recon.core import PROCESSED_DIR, load_ground_truth
from ptychoml.recon.single import SINGLE_DIR

MODELS = ("standard", "ml")


def run_dataset(scan: str, *run_dirs: Path) -> str | None:
    """The processed-data folder that the runs reconstructed ``scan`` from, or ``None`` if their names do not say.

    ``ptychoml.recon.single`` puts it into the run folder's name (``<scan>_<folder>_<model>_...``), but folders of
    earlier runs lack it.
    """
    datasets = {
        d.name for d in PROCESSED_DIR.glob("*") if any(f"{scan}_{d.name}_" in run.resolve().name for run in run_dirs)
    }
    if len(datasets) > 1:
        raise ValueError(f"the two folders were reconstructed from different datasets: {sorted(datasets)}")
    return datasets.pop() if datasets else None


def find_scan(scan: str, dataset: str | None) -> Path | None:
    """The simulated scan file, or ``None`` if there is none. Without a ``dataset``, the first dataset with it wins."""
    if dataset:
        return PROCESSED_DIR / dataset / "simulated" / f"{scan}.cxi"
    return next(PROCESSED_DIR.glob(f"*/simulated/{scan}.cxi"), None)


def output_name(scan: str, dataset: str | None, ml_dir: Path) -> str:
    """File name of the figure: the scan, its dataset and the ML run's settings, so comparisons do not overwrite.

    The ML run folder's long checkpoint name is cut to the hash of the weights at its end.
    """
    prefix = f"{scan}_{dataset}" if dataset else scan
    settings = re.search(r"_ml_(.+)", ml_dir.resolve().name)
    if not settings:
        return f"{prefix}_compare.png"
    return f"{prefix}_compare_{re.sub(r'ml-checkpoint-.*-([0-9a-f]{6})$', r'ckpt-\1', settings[1])}.png"


def main(argv: list[str] | None = None) -> None:
    """Make the comparison figure; argv defaults to ``sys.argv[1:]`` when ``None``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("standard_dir", type=Path, help="Run folder of the standard reconstruction")
    parser.add_argument("ml_dir", type=Path, help="Run folder of the ML reconstruction")
    parser.add_argument("--max-iteration", type=int, default=100, help="Last iteration to plot (default: 100)")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Figure file; a bare file name goes in the single_recon folder (default: named after the scan, dataset "
        "and ML settings)",
    )
    args = parser.parse_args(argv)

    runs, crops, scans = {}, {}, set()  # runs: model -> {iteration: h5 path}
    for model, run_dir in zip(MODELS, (args.standard_dir, args.ml_dir), strict=True):
        paths = list(run_dir.glob(f"*_{model}_iter_*.h5"))
        padding = re.search(r"_obj-padding(\d+)", run_dir.resolve().name)
        if not paths or not padding:
            parser.error(f"{run_dir} is not a run folder of the {model} model")
        runs[model] = {int(path.stem.rsplit("_", 1)[1]): path for path in paths}
        scans.update(path.stem.rsplit(f"_{model}_iter_", 1)[0] for path in paths)
        p = int(padding[1])
        crops[model] = slice(p, -p or None)  # removes the padding, also when it is 0
    if len(scans) != 1:
        parser.error(f"the two folders must hold one and the same scan, found {sorted(scans)}")
    scan = scans.pop()
    iterations = sorted(n for n in runs["standard"].keys() & runs["ml"].keys() if n <= args.max_iteration)
    if not iterations:
        parser.error(f"no iteration up to {args.max_iteration} is saved by both runs")

    objects, nll = {}, {}
    for model in MODELS:
        for n in iterations:
            with h5py.File(runs[model][n]) as f:
                objects[model, n] = f["obj"][crops[model], crops[model]]
                nll[model] = f["nll_history"][()]  # the last iteration's history is the longest, and stays

    try:
        dataset = run_dataset(scan, args.standard_dir, args.ml_dir)
    except ValueError as error:
        parser.error(str(error))
    cxi = find_scan(scan, dataset)
    ground_truth = load_ground_truth(cxi) if cxi else None

    # The object is only determined up to a constant phase, so rotate each one onto a common reference.
    reference = ground_truth if ground_truth is not None else objects["standard", iterations[-1]]
    objects = {key: obj * np.exp(1j * np.angle(np.vdot(obj, reference))) for key, obj in objects.items()}

    titles = ["standard", "ML"] + (["ground truth"] if ground_truth is not None else [])
    height = 3 * len(iterations)
    fig = Figure(figsize=(6 * len(titles), height + 4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[height, 4])
    quantities = (("amplitude", np.abs, "viridis"), ("phase", np.angle, "twilight"))
    for half, (name, view, cmap) in zip(top.subfigures(1, 2), quantities, strict=True):
        half.suptitle(name)
        for row, n in zip(half.subplots(len(iterations), len(titles), squeeze=False), iterations, strict=True):
            images = [view(objects[model, n]) for model in MODELS]
            if ground_truth is not None:
                images.append(view(ground_truth))
            vmin, vmax = np.percentile(images, (0.5, 99.5))  # one color scale per row
            for ax, title, image in zip(row, titles, images, strict=True):
                shown = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_title(title if title == "ground truth" else f"{title}, iteration {n}")
                ax.set_xticks([])
                ax.set_yticks([])
            half.colorbar(shown, ax=row, shrink=0.8)

    curve_ax, diff_ax = bottom.subplots(1, 2)
    x = np.arange(1, len(nll["standard"]) + 1)
    curve_ax.plot(x, nll["standard"], label="standard")
    curve_ax.plot(x, nll["ml"], label="ML")
    curve_ax.set(xlabel="iteration", ylabel="Poisson NLL", title="Poisson NLL (lower is better)")
    curve_ax.legend()
    difference = nll["ml"] - nll["standard"]
    diff_ax.plot(x, difference)
    diff_ax.axhline(0, color="gray", linewidth=0.8)
    diff_ax.set(xlabel="iteration", ylabel="ML − standard", title="difference (below 0: ML is better)")

    out_path = SINGLE_DIR / (args.out or output_name(scan, dataset, args.ml_dir))  # an absolute --out stays as given
    fig.savefig(out_path, dpi=100)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
