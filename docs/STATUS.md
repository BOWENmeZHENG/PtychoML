# Project status

Last updated: 2026-12-07

Data simulation, U-Net training and both standard and ML-augmented reconstruction work today. Measuring the speedup is still to do.

| Component | What it does | Status |
| --- | --- | --- |
| Data simulation | Turns microscopy images into complex-valued objects and simulates one scan (`.cxi`) per object | Working |
| Reconstruction | Reconstructs single scans for inspection, or whole folders as training data, with [cdtools](https://github.com/cdtools-developers/cdtools) | Working |
| Training | Trains a U-Net to map an early reconstruction to a later one, versioned with DVC and tracked with MLflow | Working |
| ML-augmented reconstruction | Applies the U-Net after chosen iterations of the solver loop, for single scans or whole folders (`--model ml`) | Working |
| Evaluation | Compares convergence with and without ML on the scans held out from training, using Poisson negative log-likelihood | Working |

The reconstruction and U-Net code has changed since the last recorded pipeline run, so `dvc status` reports `generate_train_data` and `train` as out of date.
