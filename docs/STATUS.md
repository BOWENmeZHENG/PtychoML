# Project status

Last updated: 2026-12-09

The whole pipeline works, from data simulation to evaluation, and a first measurement shows that the U-Net step speeds up the early iterations.

| Component | What it does | Status |
| --- | --- | --- |
| Data simulation | Turns microscopy images into complex-valued objects and simulates one scan (`.cxi`) per object | Working |
| Reconstruction | Reconstructs single scans for inspection, or whole folders as training data, with [cdtools](https://github.com/cdtools-developers/cdtools) | Working |
| Training | Trains a U-Net to map an early reconstruction to a later one, versioned with DVC and tracked with MLflow | Working |
| ML-augmented reconstruction | Applies the U-Net after chosen iterations of the solver loop, for single scans or whole folders (`--model ml`) | Working |
| Evaluation | Compares convergence with and without ML on the scans held out from training, using Poisson negative log-likelihood | Working |
