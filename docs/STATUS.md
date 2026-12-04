# Project status

Last updated: 2026-12-04

Data simulation, reconstruction and U-Net training work today. Applying the network inside a reconstruction, and measuring the speedup, are still in progress.

| Component | What it does | Status |
| --- | --- | --- |
| Data simulation | Turns microscopy images into complex-valued objects and simulates one scan (`.cxi`) per object | Working |
| Reconstruction | Reconstructs single scans for inspection, or whole folders as training data, with [cdtools](https://github.com/cdtools-developers/cdtools) | Working |
| Training | Trains a U-Net to map an early reconstruction to a later one, versioned with DVC and tracked with MLflow | Working |
| ML-augmented reconstruction | Applies the U-Net once inside the solver loop (`MLAugmentedPtycho`, currently identical to the standard model) | In progress |
| Evaluation | Compares convergence with and without ML, using Poisson negative log-likelihood and iterations to convergence | Planned |
