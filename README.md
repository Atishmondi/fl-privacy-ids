# FL-Privacy-IDS

**Exploring collaborative attack detection with federated learning.**

[![Watch the FL-Privacy-IDS demo](docs/demo-preview.jpg)](https://github.com/user-attachments/assets/f11108d5-841f-4d28-b001-1c22955056af)

*38-second walkthrough: simulated local training, four algorithm variants, and recorded experiment curves. The training animation is illustrative; the charts use saved experiment data from before the December 2026 reruns, so they differ from the results below.*

## About the project

FL-Privacy-IDS is a Python research project for binary intrusion detection using UNSW-NB15 network traffic records. It explores federated learning across simulated clients, data heterogeneity, and experimental differential privacy integration.

The project combines training scripts, round-by-round metric tracking, and a Streamlit results explorer. It is a single-machine research simulation, with validation still in progress.

## How it works

1. **Prepare network traffic records** for normal-versus-attack classification.
2. **Partition training data** across simulated clients using IID or Dirichlet-based non-IID splits.
3. **Train and aggregate models** using FedAvg, FedProx, FedOpt, or FedNova variants.
4. **Record and inspect results** using metric logs, summary files, and dashboard charts.

## Features

- Four federated algorithm implementations.
- IID and non-IID experiment tracks.
- Experimental Opacus integration for clipping and noise during local training.
- Accuracy, precision, recall, and F1 tracking.
- Interactive exploration of saved runs.

**Stack:** Python · PyTorch · Opacus · scikit-learn · pandas · Streamlit · Plotly

## Results

150 rounds, 10 of 20 clients per round, 5 local epochs, binary labels (normal / attack). One run per setting, seed 42.

Scores below are **mean test accuracy over the last 10 logged checkpoints (rounds 105 to 150)**, not the best round. The best round would be picked on the test set, which flatters unstable runs.

**Uneven data** (Dirichlet α, smaller = more uneven; range over those checkpoints in brackets)

| | Even data | α = 1.0 | α = 0.5 | α = 0.3 |
|---|---|---|---|---|
| FedAvg | 88.7 | 89.0 (88.1–89.9) | 89.5 (87.6–90.9) | 88.9 (85.8–92.5) |
| FedProx | 88.9 | 88.9 (87.8–90.0) | 89.4 (85.7–91.2) | 91.0 (85.3–93.0) |
| FedOpt | 88.7 | 89.0 (87.9–90.2) | 89.1 (87.5–90.3) | 90.4 (88.0–92.4) |
| FedNova | 88.9 | 88.6 (86.0–90.9) | 86.6 (78.1–93.1) | 88.8 (82.7–92.6) |

Uneven data mainly makes training less stable from round to round.

**Differential privacy** (even data, δ = 1e-5, clipping norm 1.0)

| Per-round ε | none | 10 | 1 | 0.5 | 0.1 |
|---|---|---|---|---|---|
| Approx. total ε per client | – | 106 | 11 | 5.6 | 0.92 |
| FedAvg | 88.8 | 87.6 | 87.1 | 87.6 | 88.3 |
| FedProx | 89.0 | 87.0 | 87.2 | 87.3 | 86.4 |
| FedOpt | 88.9 | 87.2 | 87.3 | 87.2 | 86.9 |
| FedNova | 88.9 | 87.3 | 87.9 | 87.6 | 87.4 |

Turning DP on costs about 0.5 to 2.6 points. Stricter settings show no steady extra cost; the cause is not established.

Centralized references: Random Forest 90.09, XGBoost 90.12.

## Repository guide

| Path | Purpose |
| --- | --- |
| `src/preprocess.py` | Loads, prepares, and partitions data. |
| `src/models.py` | Defines the intrusion detection model. |
| `src/fl_algorithms/` | Implements the federated training variants. |
| `src/dp_wrapper.py` | Integrates Opacus into local training. |
| `experiments/` | Runs baseline, non-IID, and privacy experiments. |
| `dashboard/app.py` | Explores saved experiment results. |

## Running the project

The experiment entry points are `experiments/run_baseline.py`, `experiments/run_noniid.py`, and `experiments/run_dp.py`. Run them from the repository root in an environment containing the project dependencies.

The preprocessing pipeline expects the UNSW-NB15 CSV files under `data/unsw_nb15/`. Obtain the dataset separately under its usage terms. Generated CSVs and the `results/` directory are excluded from version control, so a fresh clone does not include the recorded runs shown in the video.

Once result files are available, launch the explorer with:

```bash
streamlit run dashboard/app.py
```

Dependency pinning and a verified fresh-install workflow remain to be completed.

## Status and limitations

**Research prototype. The saved results are exploratory and do not establish a validated privacy guarantee or a definitive algorithm ranking.**

- **ε is per round, not a whole-run budget.** The accountant restarts each time a client trains. The totals above are RDP upper bounds for a client that joins 75 of the 150 rounds.
- One seed per setting, so small gaps and algorithm rankings may be chance.
- **With DP on, FedProx currently trains the same way as FedAvg.** Opacus uses per-sample gradients, which do not include the proximal term, so the term has no effect. The gaps between those two rows (up to 1.9 points) are therefore run-to-run variation, about as large as the differences between privacy settings.
- The even-data baseline and non-IID runs used AdamW; the DP runs, including "none", used Adam. FedNova used SGD throughout.
- Non-IID splits now require at least 64 samples per client with no overlap. α = 0.1 was dropped because no split met that.
- Preprocessing and checkpoint selection need an independent validation protocol, followed by repeated-seed experiments.
- Algorithm implementations and experiment settings need further consistency checks before comparison with published benchmarks.

The project does not currently provide live packet ingestion or a production multi-machine federation.

## Author

[Atish Mondi](https://github.com/Atishmondi)
