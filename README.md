# Leakage-Free Intrusion Detection on CIC-IDS2017

DLC Assignment 1 (Deep Learning in Cybersecurity, Astana IT University, 2026-2027).
Binary detection of attack flows with Logistic Regression, gradient-boosted trees and a PyTorch residual MLP,
evaluated on splits that share no session and no minute of capture.

**Start here:** [notebooks/assignment1.ipynb](notebooks/assignment1.ipynb) (executed, with all tables, figures and explanations).

## Results

Test set of the session-aware 70/15/15 split. Mean ± std over seeds 42, 1024, 2026; Logistic Regression is deterministic.

| Model | PR-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR | Train time (s) | CPU ms / 1,000 flows | Parameters |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8442 | 0.9058 | 0.6130 | 0.8458 | 0.9254 | 0.0115 | 56.5 | 0.07 | - |
| HistGradientBoosting | 0.9612 ± 0.0004 | 0.9200 ± 0.0005 | 0.8536 ± 0.0053 | 0.9329 ± 0.0017 | 0.9657 ± 0.0009 | 0.0134 ± 0.0000 | 17.3 ± 0.5 | 2.96 ± 0.02 | - |
| Residual MLP | 0.9567 ± 0.0031 | 0.9146 ± 0.0028 | 0.8266 ± 0.0203 | 0.9229 ± 0.0072 | 0.9609 ± 0.0035 | 0.0139 ± 0.0002 | 21.5 ± 4.2 (GPU) | 1.30 ± 0.08 | 115,393 |

| What if... | Trees | MLP | LogReg |
|---|---|---|---|
| rows were shuffled (leaky) - PR-AUC | 0.996 | 0.995 | 0.950 |
| host fingerprints were kept (leaky) - PR-AUC | 0.985 | 0.975 | 0.879 |
| Friday (Bot, PortScan, DDoS) was never seen - recall | 0.22 ± 0.04 | 0.09 ± 0.01 | 0.28 |

- Trees and MLP are close on known campaigns; neither reliably detects an attack family that was absent from training.
- 43% of the trees' false alarms come from one feature vector that Train contains with both labels, and 21% are a real
  port scan that the dataset labels BENIGN.

![Split timeline](reports/figures/split_timeline.png)

## Where each requirement is covered

| Assignment part | Notebook section | Code |
|---|---|---|
| A. Audit, leakage, split, preprocessing | A1-A4 | `data.py`, `dataset.py`, `leakage.py`, `features.py`, `splits.py` |
| B. Baselines, tuning, timing | Part B, D1 | `experiments.py`, `evaluate.py` |
| C. MLP, loss, early stopping, threshold | C1-C3 | `mlp.py`, `evaluate.py` |
| D. Seeds, shift, error analysis | D1-D3 | `experiments.py`, `errors.py` |

Every dropped and retained column, with the reason: [reports/feature_decisions.csv](reports/feature_decisions.csv).

## Reproduce

Tested on Windows 11, Python 3.13, 16 GB RAM, RTX 4060 Laptop GPU (8 GB). A GPU is optional. About 6 GB of free RAM and 7 GB of disk (mostly the GPU build of PyTorch) are needed.

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows Git Bash:    source .venv/Scripts/activate
# Linux/macOS:         source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or: pip install torch
pip install -r requirements.txt
pip install -e . --no-deps
python tools/download_data.py                       # 284 MB, SHA-256 is verified
python -m dlc_a1.experiments all --force            # every stage, about one hour
python tools/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/assignment1.ipynb
pytest
```

The notebook reads the stored stage results from `reports/results/`. It also needs `artifacts/` (dataset cache and trained models),
which the `experiments` command creates. No environment variables or secrets are used.

## How it works

1. `data.py` reads the original CSVs, repairs 12-hour timestamps and label encoding.
2. `dataset.py` counts every defect, drops blank and duplicated rows, and caches the clean matrix.
3. `splits.py` cuts each day at campaign boundaries, orders minutes in time (70/15/15) and purges sessions that cross a boundary.
4. `features.py` documents each column; imputer and scaler are fitted on Train only.
5. `experiments.py` runs tuning, the 3-seed benchmark, held-out days, stress tests and ablations as separate stages.
6. `notebooks/assignment1.cells.py` is the text source of the notebook.

## Data and references

Sharafaldin, Lashkari, Ghorbani (ICISSP 2018), [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), version *GeneratedLabelledFlows*.
The dataset is not redistributed here. The full reference list is at the end of the notebook.

## Generative AI disclosure

The code, tests and text were produced with Claude Code (Anthropic) from the assignment brief. All reported numbers come from running
this repository on the dataset above. No external code was copied.
