"""Compare the standard and ML reconstructions of one scan side by side.

Run both models with ptychoml.recon.single first, with default settings (--iterations and --snapshot-at are free), then:

    uv run python scripts/compare_recon.py sim_00132

Saves data/recon/single_recon/<scan>_compare.png with amplitude and phase at every iteration both runs saved (next to
the ground truth, for simulated scans) above the Poisson NLL curves.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from matplotlib.figure import Figure

from ptychoml.recon.core import OBJ_PADDING, PROCESSED_DIR, add_recon_args, load_ground_truth
from ptychoml.recon.single import SINGLE_DIR, run_name

MODELS = ("standard", "ml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan", help="Scan name, e.g. sim_00132")
    scan = parser.parse_args().scan

    defaults = argparse.ArgumentParser()
    add_recon_args(defaults)

    runs = {}  # model -> {iteration: h5 path}
    for model in MODELS:
        prefix = f"{scan}_{model}"
        settings = defaults.parse_args(["--model", model])
        settings.cxi = Path(f"{scan}.cxi")
        paths = (SINGLE_DIR / run_name(settings)).glob(f"{prefix}_iter_*.h5")
        runs[model] = {int(path.stem.rsplit("_", 1)[1]): path for path in paths}
    iterations = sorted(runs["standard"].keys() & runs["ml"].keys())
    if not iterations:
        parser.error(f"no iteration of {scan} is saved by both models under {SINGLE_DIR}")

    objects, nll = {}, {}
    for model in MODELS:
        for n in iterations:
            with h5py.File(runs[model][n]) as f:
                objects[model, n] = f["obj"][OBJ_PADDING:-OBJ_PADDING, OBJ_PADDING:-OBJ_PADDING]
                nll[model] = f["nll_history"][()]  # the last iteration's history is the longest, and stays

    cxi = next(PROCESSED_DIR.glob(f"*/simulated/{scan}.cxi"), None)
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

    out_path = SINGLE_DIR / f"{scan}_compare.png"
    fig.savefig(out_path, dpi=100)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
