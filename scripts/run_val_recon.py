"""Run the standard and the ML single reconstruction on every validation scan of a trained network.

The validation scans are the ones the checkpoint lists, i.e. the scans the network did not train on. Each one is
reconstructed with ``ptychoml.recon.single``, first with the standard model and then with the ML model, both seeded
alike so they match until the network is applied. Runs whose output exists are skipped, so an interrupted batch resumes.

    uv run python scripts/run_val_recon.py

With --compare, each scan's two runs are then combined into a figure with scripts/compare_recon.py (also for runs that
were skipped because they existed). Without it, run that script yourself with the run folders logged as each one ends.
"""

import argparse
import logging
from argparse import Namespace
from pathlib import Path

import compare_recon  # the script next to this one
import torch

from ptychoml.cdtools_ext.tools import load_val_scans
from ptychoml.recon import single
from ptychoml.recon.core import BS, ITERATIONS, LR, ML_EPOCHS, MODELS_DIR, OBJ_PADDING, PROCESSED_DIR

logger = logging.getLogger("run_val_recon")

DATA = "BBBC002_m4_N200_step4_seed123"
NETWORK = f"{DATA}_standard_iter_100_in5_tgt100_val0.2_seed0_ep100_bs8_lr0.001_pat20_depth3_ch16_gr2_hr1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR / DATA, help="Processed folder with simulated/")
    parser.add_argument(
        "--ml-checkpoint", type=Path, default=MODELS_DIR / NETWORK / "tunet.pt", help="Network that defines the scans"
    )
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--ml-epochs", type=int, nargs="+", default=ML_EPOCHS, metavar="ITER")
    parser.add_argument("--snapshot-at", type=int, nargs="+", default=[5, 10, 20, 50], metavar="ITER")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N validation scans")
    parser.add_argument("--device", default=None, help="Torch device, e.g. 'cuda' or 'mps' (default: CPU)")
    parser.add_argument("--overwrite", action="store_true", help="Redo runs whose output already exists")
    parser.add_argument(
        "--compare", action="store_true", help="Also save a standard-vs-ML figure per scan (scripts/compare_recon.py)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not args.ml_checkpoint.is_file():
        parser.error(f"--ml-checkpoint {args.ml_checkpoint} does not exist")
    cxis = [args.data_dir / "simulated" / f"{name}.cxi" for name in load_val_scans(args.ml_checkpoint)[: args.limit]]
    if missing := [cxi.name for cxi in cxis if not cxi.is_file()]:
        parser.error(f"{args.data_dir} lacks {len(missing)} validation scans, e.g. {missing[0]}")
    logger.info("Reconstructing %d validation scans from %s", len(cxis), args.data_dir)

    for i, cxi in enumerate(cxis, start=1):
        run_dirs = []
        for model in ("standard", "ml"):
            # The folder and file that single.main will write, from the same naming function it uses.
            run_dir = single.SINGLE_DIR / single.run_name(
                Namespace(
                    cxi=cxi,
                    model=model,
                    lr=LR,
                    batch_size=BS,
                    obj_padding=OBJ_PADDING,
                    ml_epochs=args.ml_epochs,
                    ml_checkpoint=args.ml_checkpoint,
                )
            )
            run_dirs.append(run_dir)
            final = run_dir / f"{cxi.stem}_{model}_iter_{args.iterations}.h5"
            if final.exists() and not args.overwrite:
                logger.info("[%d/%d] %s %s: exists, skipping", i, len(cxis), cxi.stem, model)
                continue

            argv = ["--cxi", str(cxi), "--model", model, "--iterations", str(args.iterations)]
            argv += ["--snapshot-at", *map(str, args.snapshot_at)]
            if args.device:
                argv += ["--device", args.device]
            if model == "ml":
                argv += ["--ml-checkpoint", str(args.ml_checkpoint), "--ml-epochs", *map(str, args.ml_epochs)]

            logger.info("[%d/%d] %s %s", i, len(cxis), cxi.stem, model)
            torch.manual_seed(0)  # as ptychoml.evaluation does, so both models share their batch order
            single.main(argv)
            logger.info("Run folder: %s", run_dir)

        if args.compare:
            compare_recon.main([*map(str, run_dirs), "--max-iteration", str(args.iterations)])


if __name__ == "__main__":
    main()
