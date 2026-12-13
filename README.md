# FL-Privacy-IDS: Privacy-Preserving Federated Intrusion Detection

Twenty simulated clients train one network-intrusion detector on UNSW-NB15 without pooling their data. The project compares FedAvg, FedProx, FedOpt and FedNova on even data, on uneven (non-IID) data, and with differential privacy (DP-SGD via Opacus).

## Setup

150 rounds, 10 of 20 clients per round, 5 local epochs, binary labels (normal / attack). One run per setting, seed 42.

Scores below are **mean test accuracy over the last 10 logged checkpoints (rounds 105 to 150)**, not the best round. The best round would be picked on the test set, which flatters unstable runs.

## Results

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

## Limits

- **ε is per round.** The privacy accountant restarts each time a client trains. The totals above are RDP upper bounds for a client that joins 75 of the 150 rounds.
- One seed per setting, so small gaps and algorithm rankings may be chance.
- The even-data baseline and non-IID runs used AdamW; the DP runs, including "none", used Adam. FedNova used SGD throughout.
- α = 0.1 was dropped: no split gave every client at least 64 samples.
- Clients are simulated on one machine.

## Run it

```bash
pip install -r requirements.txt
python experiments/run_noniid.py   # 12 runs, hours on CPU
python experiments/run_dp.py       # 20 runs, about 2 days on CPU
python analyze_results.py
streamlit run dashboard/app.py
```
