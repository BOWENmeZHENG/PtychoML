"""One-off script for the README's Inference figure, docs/images/inference.png.

Shows two validation scans at iterations 5 and 10, each next to its Poisson NLL curves up to iteration 25. It reads
the runs that ``scripts/run_val_recon.py`` saved under data/recon/single_recon/.

    uv run python scripts/make_readme_inference.py
"""

from pathlib import Path

import h5py
import numpy as np
from matplotlib.figure import Figure

from ptychoml.recon.core import PROCESSED_DIR, load_ground_truth
from ptychoml.recon.single import SINGLE_DIR

SCANS = ("sim_00128", "sim_00171")
ITERATIONS = (5, 10)  # shown as images
NLL_END = 25  # where the NLL curves end
DATA = "BBBC002_m4_N200_step4_seed123"
SETTINGS = "lr0.002_batch-size5_obj-padding20"
CROP = slice(20, -20)  # removes the object padding
MODELS = {"standard": "standard", "ml": "ML"}  # model -> label
HEADING_SIZE, TITLE_SIZE = 22, 16  # font sizes of the group headings, and of the panel titles and legends
OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "inference.png"


def run_dir(scan: str, model: str) -> Path:
    """The folder of one reconstruction run. An ML run's name goes on with its checkpoint, hence the glob."""
    suffix = "_ml-epochs5_*-a09da5" if model == "ml" else ""
    (found,) = SINGLE_DIR.glob(f"{scan}_{DATA}_{model}_{SETTINGS}{suffix}")
    return found


def load_scan(scan: str) -> tuple[dict, dict, np.ndarray]:
    """The objects by (model, iteration), the NLL history by model, and the ground truth of one scan."""
    ground_truth = load_ground_truth(PROCESSED_DIR / DATA / "simulated" / f"{scan}.cxi")
    objects, nll = {}, {}
    for model in MODELS:
        folder = run_dir(scan, model)
        with h5py.File(folder / f"{scan}_{model}_iter_100.h5") as f:  # no snapshot at NLL_END, so cut a longer history
            nll[model] = f["nll_history"][:NLL_END]
        for n in ITERATIONS:
            with h5py.File(folder / f"{scan}_{model}_iter_{n}.h5") as f:
                obj = f["obj"][CROP, CROP]
            # The object is only determined up to a constant phase, so rotate each one onto the ground truth.
            objects[model, n] = obj * np.exp(1j * np.angle(np.vdot(obj, ground_truth)))
    return objects, nll, ground_truth


def main() -> None:
    data = {scan: load_scan(scan) for scan in SCANS}

    fig = Figure(figsize=(24, 3 * len(ITERATIONS) * len(SCANS)), layout="constrained")
    blocks = fig.subfigures(len(SCANS), 1)  # one per scan: amplitude, phase and NLL side by side

    quantities = (("amplitude", np.abs, "viridis"), ("phase", np.angle, "twilight"))
    for block, (scan, (objects, nll, ground_truth)) in zip(blocks, data.items(), strict=True):
        *halves, curve = block.subfigures(1, 3, width_ratios=[3, 3, 2])
        for half, (name, view, cmap) in zip(halves, quantities, strict=True):
            half.suptitle(f"{scan}: {name}", fontsize=HEADING_SIZE)
            for row, n in zip(half.subplots(len(ITERATIONS), len(MODELS) + 1), ITERATIONS, strict=True):
                images = [view(objects[model, n]) for model in MODELS] + [view(ground_truth)]
                titles = [f"{label}, iteration {n}" for label in MODELS.values()] + ["ground truth"]
                vmin, vmax = np.percentile(images, (0.5, 99.5))  # one color scale per row
                for ax, title, image in zip(row, titles, images, strict=True):
                    shown = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
                    ax.set_title(title, fontsize=TITLE_SIZE)
                    ax.set_xticks([])
                    ax.set_yticks([])
                half.colorbar(shown, ax=row, shrink=0.8)

        curve.suptitle(f"{scan}: Poisson NLL\n(lower is better)", fontsize=HEADING_SIZE)
        ax = curve.subplots()
        for model, label in MODELS.items():
            ax.plot(np.arange(1, len(nll[model]) + 1), nll[model], label=label, linewidth=3)
        ax.set(xlabel="iteration", ylabel="Poisson NLL")
        ax.legend(fontsize=TITLE_SIZE)

    fig.savefig(OUT, dpi=100)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
