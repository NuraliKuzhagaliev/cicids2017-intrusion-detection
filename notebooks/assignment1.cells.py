# %% [markdown]
# # DLC Assignment 1: Leakage-Free Intrusion Detection on CIC-IDS2017
#
# **Course:** Deep Learning in Cybersecurity, Astana IT University, 2026-2027
#
# **Task.** Binary detection of malicious network flows (BENIGN vs attack) with Logistic Regression,
# gradient-boosted trees and a PyTorch residual MLP, on splits that share no session and no minute of capture.
#
# **Main results** (details in Part D)
#
# | Protocol | HistGradientBoosting | Residual MLP | Logistic Regression |
# |---|---|---|---|
# | Session-aware split, Test PR-AUC | **0.961** | 0.957 ± 0.003 | 0.844 |
# | Shuffled rows (leaky, for comparison) | 0.996 | 0.995 | 0.950 |
# | Unseen Friday (Bot, PortScan, DDoS), recall | 0.22 ± 0.04 | 0.09 ± 0.01 | 0.28 |
#
# Trees and MLP are close on known attack campaigns, and neither reliably detects unknown attack families.
#
# The code lives in `src/dlc_a1/`; the notebook prints the source of the functions that matter.
# Every experiment is a *stage* whose result is stored in `reports/results/*.json`.
# `python -m dlc_a1.experiments all --force` recomputes everything from the raw archive.

# %%
import inspect
import sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from IPython.display import Code, Markdown, display

from dlc_a1 import config, data, dataset, errors, evaluate, experiments, features, leakage, mlp, plots, splits
from dlc_a1.experiments import NAMES, stage
from dlc_a1.splits import PURGED, SPLIT_NAMES, TEST, TRAIN, VAL

plots.use_style()
pd.set_option("display.max_colwidth", 120, "display.max_rows", 120, "display.precision", 4)


def show_source(*objects):
    """Display the source code of project functions inside the notebook."""
    for item in objects:
        display(Code(inspect.getsource(item), language="python"))


def results(name):
    """Stored result of an experiment stage (computed when it is missing)."""
    return stage(name)


# %% [markdown]
# ## 0. Data source and hardware
#
# I use the **GeneratedLabelledFlows** version of the dataset (Sharafaldin et al., 2018), not the more common
# `MachineLearningCSV`, because only this version keeps IP addresses, ports and timestamps. They are needed to
# build the split and to prove that it does not leak; they are never given to a model.
# The full dataset is used: no subsampling.

# %%
print("archive SHA-256:", data.verify_archive())
hardware = results("final")["hardware"]
memory = psutil.virtual_memory()
display(pd.Series({**hardware, "RAM (GB)": round(memory.total / 2**30, 1)}, name="value").to_frame())

# %% [markdown]
# # Part A. Data engineering and split audit
# ## A1. Raw data audit

# %%
ds = dataset.load_dataset()
audit = ds.audit
display(pd.Series(audit["rows_per_file"], name="rows").to_frame())
display(
    pd.Series(
        {
            "raw rows x columns": f"{audit['raw_rows']:,} x {audit['raw_columns']}",
            "completely blank rows (Thursday morning file)": f"{audit['blank_rows']:,}",
            "labelled flows": f"{audit['labelled_rows']:,}",
            "fully duplicated records (dropped)": f"{audit['duplicate_records']:,}",
            "flows whose feature vector repeats an earlier one": f"{audit['duplicate_feature_vectors']:,}",
            "feature vectors that occur with both labels": f"{audit['ambiguous_vectors']:,}",
            "flows carrying such an ambiguous vector": f"{audit['ambiguous_rows']:,}",
            "ambiguous vectors after dropping columns (model input)": f"{audit['ambiguous_model_vectors']:,}",
            "flows carrying them": f"{audit['ambiguous_model_rows']:,}",
        },
        name="value",
    ).to_frame()
)

# %%
counts = pd.Series(audit["label_counts"], name="flows")
display(pd.DataFrame({"flows": counts, "share": (counts / counts.sum()).map("{:.4%}".format)}))
plots.save(plots.class_counts(counts), "class_counts")
plt.show()

# %%
bad = pd.DataFrame({k: audit[k] for k in ("nan", "pos_inf", "neg_inf", "negative")}).fillna(0).astype(int)
bad.columns = ["NaN", "+Inf", "-Inf", "negative"]
display(bad)
display(pd.DataFrame(audit["constant"]))

# %% [markdown]
# **What the audit shows**
#
# * 288,602 of the 3,119,345 rows are completely blank (a defect of one Thursday file). 2,830,743 labelled flows remain.
# * 80.3% of them are BENIGN. DoS Hulk alone has 231,073 flows while Heartbleed has 11: a factor of about 21,000.
# * `Flow Bytes/s` and `Flow Packets/s` hold all NaN and +Inf values. They come from a division by a zero duration.
# * Negative durations, rates and header lengths are physically impossible (extraction errors). They are treated as missing.
#   In the `Init_Win_*` columns, -1 is a code for "no TCP window".
# * 8 columns are constant and 4 more hold one value in over 99.9% of flows.
# * Many flows share one feature vector, and some vectors occur **with both labels**: 82,865 flows on all raw columns, and 326,856
#   flows on the columns the models see after the leakage audit below. No classifier can separate those flows.
#   Section D3 shows that this is the main source of false alarms.


# %% [markdown]
# ## A2. Leakage audit of the features
#
# An identifier is easy to spot. A *behavioural* column that secretly identifies the attacking machine or the capture
# burst is not. For every numeric column I fit three one-feature trees on Train rows and measure
#
# 1. how well the column alone separates attacks (average precision),
# 2. how well it names the **capture day** using BENIGN flows only,
# 3. how well it names the **source host** using BENIGN flows only.
#
# Columns that score high on 3 carry identity even when no attack is present.

# %%
audit_table = results("feature_audit")
print("chance levels:", {k: round(v, 3) for k, v in audit_table["chance"].items()})
per_feature = pd.DataFrame(audit_table["rows"]).set_index("feature")
display(per_feature.head(12))
display(per_feature.loc[list(features.FINGERPRINTS)])
display(per_feature.loc[["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Packets/s"]])

# %%
train_rows = ds.rows(TRAIN)
window = pd.Series(ds.extra[train_rows, 0])
is_attack = ds.y[train_rows] == 1
plots.save(plots.fingerprint_values(window, is_attack), "fingerprint_window")
plt.show()

# %% [markdown]
# **Decisions**
#
# * **Identifiers** (Flow ID, IPs, ports, timestamp, file name) are dropped. One attacker address sends almost every attack,
#   and the destination port names the scenario (21 = FTP-Patator, 22 = SSH-Patator).
# * **Host fingerprints** are dropped too. `Init_Win_bytes_forward` is the column that best names the *host inside benign
#   traffic*. Window sizes 251 and 274 belong almost only to attacks: they describe the attacker's TCP stack, not the attack.
#   The audit score alone justifies only this column. The other four are dropped because of their meaning: the
#   responder's window, the minimum TCP header size, and the two header lengths, which give the mean header size once
#   divided by the packet count.
# * **Duration and packet counters** were audited as requested. On benign flows they predict the capture day at
#   a balanced accuracy of 0.23-0.24 (chance 0.20), so they are not a day marker. They are kept and stress-tested in D2.
# * **Duplicates and constants** carry no information of their own.
#
# The table below documents every column.

# %%
decisions = ds.decisions
display(decisions.groupby(["decision", "category"]).size().rename("columns").to_frame())
display(decisions[decisions["decision"] == "dropped"].reset_index(drop=True))
display(decisions[decisions["decision"] == "kept"].reset_index(drop=True))
decisions.to_csv(config.ROOT / "reports" / "feature_decisions.csv", index=False)

# %% [markdown]
# ## A3. Leak-free 70/15/15 split
#
# **Why not split by whole days?** Every attack family occurs on a single day, so a day split would leave Validation and
# Test without most families. That setting is valuable as a stress test and is used in Part D, not as the main split.
#
# **Main split: chronological inside each campaign segment.**
#
# 1. A day is cut at the start and end of every attack campaign. The result is a list of contiguous segments.
# 2. Inside each segment the *minutes* are ordered in time: the first 70% of flows go to Train, the next 15% to
#    Validation, the last 15% to Test. A minute is never shared and nothing is shuffled.
# 3. **Session purge.** One TCP connection is often exported as several flows. Flows with the same bidirectional 5-tuple
#    and at most one minute between them form one session. If a session crosses a boundary, only one side is kept.
# 4. **Boundary purge.** A flow that is still open when the next block starts is removed.
#
# Labels are used only to find campaign start and end times, never to choose individual rows.

# %%
show_source(splits.session_ids, splits.cut_segment, splits.make_split)

# %%
sizes = ds.meta["split"].value_counts()
kept = sizes.drop(PURGED)
display(
    pd.DataFrame({"flows": kept, "share": (kept / kept.sum()).map("{:.2%}".format)}).rename(index=SPLIT_NAMES)
)
print(f"purged flows: {sizes[PURGED]:,} ({sizes[PURGED] / sizes.sum():.2%})")
display(ds.meta.loc[ds.meta["split"] == PURGED, "purge_reason"].value_counts().to_frame("flows"))
display(ds.overlap)

group_keys = ds.overlap.loc[["minute block", "session id"], ["train & val", "train & test", "val & test"]]
assert (group_keys == 0).all().all(), "a session or a minute is shared between splits"
print("Zero overlap of minute blocks and session ids: verified")

# %%
blocks = pd.read_parquet(config.ARTIFACTS / "minute_blocks.parquet")
attack_meta = ds.meta[ds.meta["Label"] != "BENIGN"].assign(date=lambda t: t["minute"].dt.normalize())
campaigns = (
    attack_meta.groupby(["date", "Label"])["minute"].quantile([0.01, 0.99]).unstack().reset_index()
)
campaigns.columns = ["date", "Label", "start", "end"]
plots.save(plots.split_timeline(blocks, campaigns), "split_timeline")
plt.show()

# %%
by_class = pd.crosstab(ds.meta["Label"], ds.meta["split"]).rename(columns=SPLIT_NAMES)
by_class = by_class.loc[counts.index, ["train", "val", "test", "purged"]]
share = by_class[["train", "val", "test"]].div(by_class[["train", "val", "test"]].sum()).mul(100)
shift = by_class.join(share.round(4).add_suffix(" %"))
shift["test / train share"] = (share["test"] / share["train"]).round(2)
display(shift)
attack_share = 1 - by_class.loc["BENIGN"] / by_class.sum()
print("attack prevalence:", attack_share.round(4).to_dict())

# %% [markdown]
# **Reading the split**
#
# * The shares after purging are 71.1 / 14.4 / 14.5%. Minutes and session ids never overlap (asserted in code).
# * The raw 5-tuple does repeat across splits. DoS Hulk opens connections so fast that the tool cycles through the whole
#   ephemeral port range within minutes, so the same 5-tuple later belongs to a *new* connection. Removing all repeated
#   5-tuples would delete every DoS class from Validation and Test. I therefore report this number openly, and D2 scores
#   the 5-tuples that never occur in Train separately.
# * **Heartbleed is not evaluable here.** Its 11 flows are one TCP connection that the exporter cut every 120 s. A
#   session-aware split must keep it in one place, so Validation and Test have none. It is tested on the held-out Wednesday.
# * **Class shift.** Attack prevalence falls from 20.8% in Train to 12.7% in Validation and 15.3% in Test. Infiltration (2 test
#   flows) and SQL Injection (5) are too rare for a reliable recall estimate.
# * **Limits.** This is not a pure "past to future" split: Train blocks of a late segment come after Test blocks of an early
#   one. The main Test set measures generalisation to *later traffic of known campaigns*. New campaigns are tested in D2.

# %% [markdown]
# ## A4. Preprocessing fitted on Train only
#
# Negative or infinite values become missing (a stateless rule). Then: median imputation, `log1p` for the heavy-tailed
# counters and times, and `StandardScaler`. Medians, means and deviations come from Train only.

# %%
show_source(features.to_model_matrix, features.make_preprocessor, experiments.make_arrays)
arrays = experiments.main_arrays(ds)
check = pd.DataFrame(
    {
        "Train": [arrays.x_train.mean(), arrays.x_train.std(axis=0).mean()],
        "Validation": [arrays.x_val.mean(), arrays.x_val.std(axis=0).mean()],
    },
    index=["mean of features", "average std"],
)
display(check)
assert np.isfinite(arrays.x_train).all() and np.isfinite(arrays.x_val).all()

# %% [markdown]
# # Part B. Classical baselines
#
# Both baselines and the MLP receive exactly the same matrices. Hyper-parameters are chosen by validation PR-AUC.

# %%
show_source(experiments.fit_lr, experiments.fit_hgb)
tuning = {name: results(f"tune_{name}") for name in NAMES}
for name in ("lr", "hgb"):
    table = pd.DataFrame([{**t["params"], **t} for t in tuning[name]["trials"]])
    table["class_weight"] = table.get("class_weight", pd.Series("balanced", table.index)).fillna("none")
    columns = [*tuning[name]["best"], "PR-AUC", "Precision", "Recall", "FPR", "train_seconds"]
    display(Markdown(f"**{NAMES[name]}**, validation metrics, best: `{tuning[name]['best']}`"))
    display(table[columns].sort_values("PR-AUC", ascending=False).reset_index(drop=True))

# %% [markdown]
# **Baselines.** For Logistic Regression the validation PR-AUC is flat between C = 1 and C = 100, so regularisation is not
# the bottleneck: a linear boundary is. `class_weight="balanced"` is slightly worse than no weighting. The reason is that
# the threshold is tuned afterwards anyway, so weighting only changes the slope of the boundary. For the trees, depth 3 is slightly weaker, and
# depth 6 is as good as unlimited depth. The differences among the best configurations are below 0.0005 and are not meaningful.
# Training times in the tuning tables are only indicative, because the searches ran in parallel; D1 has the clean measurements.

# %% [markdown]
# # Part C. PyTorch MLP
# ## C1. Architecture

# %%
show_source(mlp.MLPConfig, mlp.BottleneckBlock, mlp.FlowMLP)
chosen = mlp.MLPConfig(**experiments.best_params("mlp"))
network = mlp.FlowMLP(len(ds.features), chosen)
print(network)
print("trainable parameters:", f"{mlp.count_parameters(network):,}")

# %% [markdown]
# ## C2. Class imbalance, loss and training

# %%
show_source(mlp.FocalLoss, mlp.make_loss, mlp.train_mlp)

# %%
table = pd.DataFrame([{**t["params"], **t} for t in tuning["mlp"]["trials"]])
display(
    table[["loss", "lr", "weight_decay", "PR-AUC", "Precision", "Recall", "FPR", "train_seconds"]]
    .sort_values("PR-AUC", ascending=False)
    .reset_index(drop=True)
)
plots.save(plots.tuning_chart({k: v["trials"] for k, v in tuning.items()}), "tuning")
plt.show()

# %%
final = results("final")
plots.save(plots.learning_curves(final["histories"]), "learning_curves")
plt.show()
ablation = pd.DataFrame(results("mlp_ablation")["rows"])
display(ablation.groupby("variant", sort=False)["val_pr_auc"].agg(["mean", "std", "min", "max"]))

# %% [markdown]
# **Design choices**
#
# * **Residual bottleneck blocks** (256 - 64 - 256, pre-norm). The skip connection keeps a direct gradient path, and the
#   bottleneck keeps the network small (about 115 thousand parameters), which matters for inline detection.
# * **BatchNorm + GELU + dropout 0.1**, **AdamW** with gradient clipping, and **cosine annealing**, which lowers the learning rate smoothly.
# * **Imbalance.** Weighted BCE (`pos_weight` = negatives / positives in Train) and focal loss were both tuned. Focal loss won by
#   only 0.0001, a tie: the problem is not that attacks are ignored, but that some flows are identical in both classes.
# * **Early stopping** on validation PR-AUC with patience 8; the best checkpoint is restored (black dots).
#
# **Honest reading of the ablation.** The residual + cosine variant has the best mean (0.9893), but the variants without the skip
# connection (0.9889) and without cosine decay (0.9891) are within one standard deviation. At this depth these
# choices are safe defaults, not the source of the performance.

# %% [markdown]
# ## C3. Operating threshold
#
# Rule, fixed in advance and applied to every model: among thresholds with **validation FPR of at most 1%**, take the one
# with the highest F1. The threshold is then locked. Test is never used to choose it.

# %%
show_source(evaluate.select_threshold)
SEED = config.SEEDS[0]
first_run = {run["model"]: run for run in final["runs"] if run["seed"] == SEED}
y_val, y_test = ds.y[ds.rows(VAL)], ds.y[ds.rows(TEST)]
val_scores = {m: np.load(experiments.MODELS / f"val_{m}_{SEED}.npy") for m in NAMES}
test_scores = {m: np.load(experiments.MODELS / f"test_{m}_{SEED}.npy") for m in NAMES}
thresholds = {m: first_run[m]["test"]["threshold"] for m in NAMES}
sweeps = {m: evaluate.threshold_sweep(y_val, val_scores[m]) for m in NAMES}
plots.save(plots.threshold_chart(sweeps, thresholds, config.MAX_VAL_FPR), "threshold")
plt.show()

rows = []
for run in final["runs"]:
    for label, part in (("locked threshold", run["test"]), ("0.5 cutoff", run["test_at_0.5"])):
        rows.append({"model": NAMES[run["model"]], "cutoff": label, **part})
comparison = pd.DataFrame(rows).groupby(["model", "cutoff"])[["threshold", "Precision", "Recall", "Macro F1", "FPR"]]
display(comparison.mean())

# %% [markdown]
# **Locked thresholds.** A fixed 0.5 cutoff would find more attacks but raise the Test FPR to 1.6-1.8%.
# The chosen points sit at 0.7-0.9% FPR on Validation. On Test the FPR rises to 1.2-1.4%: a threshold calibrated on one
# period does not hold exactly in the next one. Section D3 shows that a fifth of these alarms are real scans with a wrong label.
#
# On Test the 0.5 cutoff also gives a higher Macro F1 for every model. I keep the locked threshold because it was fixed on Validation
# under the 1% FPR budget; choosing 0.5 now would mean tuning on Test.

# %% [markdown]
# # Part D. Multi-seed benchmark, shift and errors
# ## D1. Test results
#
# Logistic Regression is deterministic (lbfgs), so it has one run. The trees and the MLP use seeds 42, 1024 and 2026.

# %%
METRICS = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR"]


def mean_std(values, digits=4):
    values = pd.Series(values, dtype=float)
    if len(values) == 1:
        return f"{values.iloc[0]:.{digits}f}"
    return f"{values.mean():.{digits}f} ± {values.std():.{digits}f}"


def benchmark(runs, key="test"):
    table = {}
    for name in NAMES:
        part = [run for run in runs if run["model"] == name]
        table[NAMES[name]] = {m: mean_std([run[key][m] for run in part]) for m in METRICS}
    return pd.DataFrame(table).T


main_table = benchmark(final["runs"])
cost = {}
for name in NAMES:
    part = [run for run in final["runs"] if run["model"] == name]
    cost[NAMES[name]] = {
        "Train time (s)": mean_std([run["train_seconds"] for run in part], 1),
        "trained on": "GPU" if name == "mlp" and hardware["gpu"] else "CPU",
        "CPU inference (ms / 1,000 flows, batch of 1,000)": mean_std([r["cpu_latency"]["batch_1000"] for r in part], 2),
        "CPU inference (ms / 1,000 flows, bulk)": mean_std([r["cpu_latency"]["bulk"] for r in part], 2),
        "GPU inference (ms / 1,000 flows, batch of 1,000)": mean_std([r["gpu_latency"]["batch_1000"] for r in part], 2) if name == "mlp" else "-",
        "Trainable parameters": f"{part[0]['parameters']:,}" if name == "mlp" else "-",
    }
display(main_table)
display(pd.DataFrame(cost).T)
print(f"one MLP training epoch on the CPU: {final['mlp_cpu_seconds_per_epoch']:.1f} s")
print("epochs run per seed:", [h["epochs_run"] for h in final["histories"]])
config.TABLES.mkdir(parents=True, exist_ok=True)
main_table.join(pd.DataFrame(cost).T).to_csv(config.TABLES / "benchmark.csv")

# %%
plots.save(plots.pr_curves(y_test, test_scores, {m: first_run[m]["test"] for m in NAMES}), "pr_curves")
plt.show()
plots.save(plots.confusion_matrices({m: first_run[m]["test"] for m in NAMES}), "confusion_matrices")
plt.show()

# %%
recall = pd.DataFrame({name: pd.DataFrame([r["recall_by_class"] for r in final["runs"] if r["model"] == name]).mean() for name in NAMES})
support = ds.meta["Label"].iloc[ds.rows(TEST)].value_counts()
attack_recall = recall.drop("BENIGN").loc[support.drop("BENIGN").index]
plots.save(plots.class_recall_heatmap(attack_recall, support, "Test recall per attack class (mean over seeds)"), "class_recall")
plt.show()

# %% [markdown]
# **Reading the benchmark**
#
# * **The trees win, narrowly.** HistGradientBoosting reaches PR-AUC 0.961, the MLP 0.957 ± 0.003. The gap is about one to two
#   standard deviations of the MLP. The MLP also varies more between seeds (recall 0.827 ± 0.020 vs 0.854 ± 0.005).
# * **Logistic Regression is far behind** (0.844). It misses almost every brute-force, web and Bot attack: these are not
#   linearly separable from benign traffic.
# * **Validation was optimistic** (PR-AUC 0.99). The main loss is DoS Hulk: at the end of its campaign recall falls to
#   about 0.6-0.7 (case 4 in D3).
# * **Cost.** Logistic Regression is the fastest at inference. On the CPU, the MLP needs less than half the time of the 200-tree ensemble
#   per 1,000 flows. The trees train on the CPU in about 17 s; the MLP needs about as long on the GPU, but 15 s for *one* epoch on the CPU.
#   Latency excludes preprocessing, which is the same for all models.

# %% [markdown]
# ## D2. Regime shift
#
# Three questions, from mild to severe:
#
# 1. **Unusual slices of Test**, scored by the trained models: very high packet rate, feature vectors never seen in Train,
#    5-tuples never seen in Train.
# 2. **Attacker changes the pace.** All times of the attack flows are multiplied by a factor and all rates are divided by
#    it; packet counts and sizes stay. This keeps the flow physically consistent.
# 3. **Held-out day.** One day is removed from Train and Validation, the models are retrained with the same
#    hyper-parameters, a new threshold is locked on the remaining Validation, and the whole unseen day is the test.

# %%
stress = results("stress")
slices = pd.DataFrame(stress["slices"])
order = list(dict.fromkeys(slices["slice"]))
summary = slices.groupby(["slice", "model"])[["PR-AUC", "Recall", "Precision", "FPR"]].mean().unstack("model").loc[order]
summary = summary.rename(columns=NAMES, level=1)
display(slices.groupby("slice")[["flows", "attacks"]].first().loc[order])
display(summary)

# %%
# What did Train contain for the feature vectors that raise a false alarm?
vector_attack_share = pd.Series(ds.y[ds.rows(TRAIN)]).groupby(ds.meta["feature_hash"].iloc[ds.rows(TRAIN)].to_numpy()).mean()
test_vectors = ds.meta["feature_hash"].iloc[ds.rows(TEST)].map(vector_attack_share).to_numpy()
kind = np.select(
    [np.isnan(test_vectors), test_vectors == 1, test_vectors == 0], ["never seen", "only as attack", "only as BENIGN"], "with both labels"
)
origin = {NAMES[m]: pd.Series(kind[(test_scores[m] >= thresholds[m]) & (y_test == 0)]).value_counts(normalize=True) for m in NAMES}
display(pd.DataFrame(origin).fillna(0).round(3).rename_axis("false alarms: vector in Train"))

# %%
show_source(experiments.stretch_time)
stretched = pd.DataFrame(stress["time_stretch"])
plots.save(plots.stretch_lines(stretched), "time_stretch")
plt.show()
display(stretched.groupby(["factor", "model"])[["Recall", "PR-AUC"]].mean().unstack().rename(columns=NAMES, level=1))

# %%
held_out = {day: results(f"held_out_{day.lower()}")["runs"] for day in experiments.HELD_OUT_DAYS}
rows = [{"day": d, "model": r["model"], **r["test"]} for d, runs in held_out.items() for r in runs]
rows += [{"day": "Main test split", "model": r["model"], **r["test"]} for r in final["runs"]]
days = pd.DataFrame(rows)
order = ["Main test split", *experiments.HELD_OUT_DAYS]
for metric in ("PR-AUC", "Recall", "FPR"):
    grouped = days.groupby(["day", "model"])[metric]
    mean, spread = (g.unstack().loc[order, list(NAMES)] for g in (grouped.mean(), grouped.std()))
    display(Markdown(f"**{metric}**"), mean.rename(columns=NAMES))
    if metric != "FPR":
        title = f"{metric} when a whole day is unseen (mean, whisker = std over seeds)"
        plots.save(plots.grouped_dots(mean, spread, metric, title), f"held_out_{metric.lower().replace('-', '_')}")
        plt.show()
prevalence = ds.meta.assign(attack=ds.y).groupby("day")["attack"].mean().loc[list(experiments.HELD_OUT_DAYS)]
display(prevalence.rename("attack prevalence = PR-AUC of a random classifier").to_frame())

# %%
unseen = pd.concat(
    {d: pd.DataFrame({n: pd.DataFrame([r["recall_by_class"] for r in runs if r["model"] == n]).mean() for n in NAMES}) for d, runs in held_out.items()},
    names=["held-out day", "class"],
).rename(columns=NAMES)
display(unseen)
alarms = {
    f"{NAMES[r['model']]}, seed {r['seed']}": r["false_positive_sources"].get("192.168.10.8", 0) / r["test"]["FP"]
    for r in held_out["Thursday"]
}
display(pd.Series(alarms, name="share of Thursday false alarms sent by 192.168.10.8").round(3).to_frame())

# %% [markdown]
# **Findings**
#
# 1. **Slices.** On feature vectors that never occur in Train, the FPR of the trees and the MLP falls to about 0.1%. Nearly all false alarms
#    are thus vectors already seen in Train: for the trees, about 75% were seen with both labels and 21% only as attacks. Among very fast flows the FPR is about 12%: this is where benign and attack
#    flows collide. On new 5-tuples recall is higher (0.95), but the class mix differs, so PR-AUC values of slices should not be
#    compared with each other directly.
# 2. **Pace.** Only flows whose record would keep its structure are stretched (the exporter marks idle time after 5 s and cuts
#    flows at 120 s). Logistic Regression loses little, but from a low level. The trees fall from 0.78 recall to 0.65 at 2x, while the
#    MLP falls from 0.74 to 0.71 at 2x and 0.65 at 4x. At the locked threshold the MLP **degrades more gracefully**: a likely
#    reason is that its function is smooth, whereas tree splits are hard cuts on absolute times. In PR-AUC the two stay within one standard deviation of each other
#    once the pace changes, and at the original pace the trees are better.
# 3. **Unseen day.** This is the decisive result. **No model reliably detects an attack family it has never seen.** FTP and SSH brute
#    force, Bot and PortScan have recall near zero. DDoS is partly found, probably because it resembles the DoS attacks of Wednesday. The ranking
#    of the models changes from day to day, and the MLP varies strongly between seeds (Thursday recall 0.55 ± 0.44), so no model is
#    reliably better here.
# 4. **Why PortScan is missed.** On Thursday afternoon the compromised host 192.168.10.8 scans the internal network, but the dataset
#    labels those flows BENIGN. Without Friday, the models therefore probably *learn that scanning is benign*. The same host causes most
#    of the false alarms on the held-out Thursday (table above).
#
# Limitation: the hyper-parameters were tuned on the main Validation set, which contains all days. Preprocessing, training and thresholds
# of this test exclude the held-out day completely.

# %% [markdown]
# ### What leakage would have looked like
#
# The same models with the same settings under two common mistakes: a shuffled row split, and keeping the TCP-window
# fingerprints.

# %%
leaky = {"main protocol": final["runs"], "shuffled rows": results("random_split")["runs"], "with fingerprints": results("with_fingerprints")["runs"]}
display(pd.concat({k: benchmark(v)[["PR-AUC", "Precision", "Recall", "Macro F1", "FPR"]] for k, v in leaky.items()}))

# %% [markdown]
# **Leakage would have hidden all of this.** With shuffled rows the same models reach PR-AUC 0.995-0.996 and recall 0.95, and the gap between
# trees and MLP disappears. Keeping the five fingerprint columns raises the trees from 0.961 to 0.985. Both numbers look better and
# both are misleading: the first lets the model see neighbours of the test flows, the second lets it recognise the attacker's computer.

# %% [markdown]
# ## D3. Error analysis
#
# All cases use the models of seed 42 and their locked thresholds. For each group I look at the raw feature medians and at the
# 25 nearest Train flows in the standardised feature space (exact search), i.e. at what the model could have learned there.

# %%
test_rows = ds.rows(TEST)
x_test_raw = np.array(ds.x[test_rows])
test_meta = ds.meta.iloc[test_rows].reset_index(drop=True)
train_meta = ds.meta.iloc[train_rows]
train_labels = train_meta["Label"].to_numpy()
z_test = arrays.transform(x_test_raw)
label = test_meta["Label"].to_numpy()
benign = label == "BENIGN"
flag = {m: test_scores[m] >= thresholds[m] for m in NAMES}


def neighbourhood(groups, limit=300):
    """Median score and nearest Train flows for each named group of Test rows."""
    rows = {}
    for name, mask in groups.items():
        index = np.random.default_rng(0).permutation(np.flatnonzero(mask))[:limit]
        near = errors.nearest_train_neighbours(z_test[index], arrays.x_train, train_labels)
        rows[name] = {
            "flows": int(mask.sum()),
            "median distance to nearest Train flow": near["nearest distance"].median(),
            "attack share among 25 neighbours": near["attack share"].mean(),
            "most common neighbour": near["top label"].mode()[0],
            "median score, trees": np.median(test_scores["hgb"][index]),
            "median score, MLP": np.median(test_scores["mlp"][index]),
        }
    return pd.DataFrame(rows).T


# %% [markdown]
# ### Case 1. False positives: one empty flow, two labels, and an unlabelled scan

# %%
false_alarm = flag["hgb"] & benign
vectors = test_meta.loc[false_alarm, "feature_hash"].value_counts()
top_vector = vectors.index[0]
example = x_test_raw[np.flatnonzero(test_meta["feature_hash"] == top_vector)[0]]
print(f"false alarms of the trees: {false_alarm.sum():,}; caused by one single feature vector: {vectors.iloc[0]:,}")
display(pd.Series(example, ds.features, name="value").loc[lambda v: v > 0].to_frame().T)
display(train_meta.loc[train_meta["feature_hash"] == top_vector, "Label"].value_counts().rename("same vector in Train").to_frame())

same = np.flatnonzero((train_meta["feature_hash"] == top_vector).to_numpy())
removed = pd.DataFrame(ds.extra[train_rows[same]], columns=list(features.FINGERPRINTS)).fillna(-9).assign(attack=ds.y[train_rows[same]])
mixed = removed.groupby(list(features.FINGERPRINTS))["attack"].nunique().gt(1).sum()
print(f"combinations of the dropped fingerprint columns that still occur with both labels: {mixed}")
position = np.flatnonzero(test_meta["feature_hash"] == top_vector)[0]
print("score of this vector:", {NAMES[m]: round(float(test_scores[m][position]), 3) for m in NAMES}, "| thresholds:", {NAMES[m]: round(thresholds[m], 3) for m in NAMES})

from_attacker = benign & (test_meta["Source IP"] == "172.16.0.1").to_numpy()
burst = test_meta[from_attacker & (test_meta["minute"] == pd.Timestamp("2017-07-06 14:00")).to_numpy()]
print(f"flows labelled BENIGN, sent by the attacker address on Thursday at 14:00: {len(burst)}")
print(burst["Destination IP"].value_counts().to_dict(), "| distinct destination ports:", burst["Destination Port"].nunique())
print("flagged by:", {NAMES[m]: int(flag[m][burst.index].sum()) for m in NAMES})

# %% [markdown]
# **Why.** Two very different things are counted as false positives.
#
# * **A collision in the retained features.** The most frequent false alarm is a flow of two empty TCP packets within 3 microseconds.
#   In Train this exact vector belongs to 10,675 DoS Hulk flows and 9,383 benign flows. In feature space both classes are the *same
#   point*, so any model gives them one score. The trees were trained with balanced class weights, which pushes this score above their
#   threshold. The dropped TCP-window columns would separate these flows, but only by naming the attacker's machine: this is the
#   price of removing the fingerprints.
# * **A label error.** At 14:00 on Thursday the attacker address contacts 956 different ports, almost all on 192.168.10.51, within one minute. This is a
#   port scan that the dataset labels BENIGN. The models are right, and the metric counts 973 false positives.
#   That is 21% of all false alarms of the trees.

# %% [markdown]
# ### Case 2. A rare attack missed as BENIGN: Bot

# %%
bot = label == "Bot"
missed, caught = bot & ~flag["hgb"], bot & flag["hgb"]
print(f"Bot in Train: {(train_labels == 'Bot').sum():,} of {len(train_labels):,} flows; Test: {bot.sum()}, missed by trees: {missed.sum()}, by MLP: {(bot & ~flag['mlp']).sum()}")
display(neighbourhood({"Bot, missed": missed}))
groups = {"Bot, missed": np.flatnonzero(missed), "Bot, caught": np.flatnonzero(caught), "BENIGN": np.flatnonzero(benign)}
display(errors.feature_medians(x_test_raw, ds.features, groups))

# %% [markdown]
# **Why.** The bot keeps short, quiet connections to its controller: no forward payload and six bytes back. For every missed flow
# most of the 25 nearest Train flows are benign; about 21% are attacks. The score of both models is about 0.5, i.e. *undecided*, although Bot is only
# 0.08% of Train. The threshold of 0.6-0.7, chosen on a Validation set
# dominated by DoS and scans, then cuts the whole class off. Bot is lost by **imbalance inside the attack class**: the binary
# loss and the global threshold are tuned for the large families. A per-family threshold or a separate Bot detector would
# help; lowering the global threshold would exceed the alert budget.

# %% [markdown]
# ### Case 3. About half of SSH-Patator is missed

# %%
ssh = label == "SSH-Patator"
part = test_meta[ssh].assign(caught=flag["hgb"][ssh], duration=x_test_raw[ssh, 0], packets=x_test_raw[ssh, 1])
print(f"recall per flow: {part['caught'].mean():.3f}")
print(f"recall per connection (any record flagged): {part.groupby('session')['caught'].any().mean():.3f}")
display(part.groupby("session")["caught"].agg(records="size", flagged="sum").value_counts().rename("connections").to_frame())
display(part.groupby("caught")[["duration", "packets"]].median().rename(columns={"duration": "duration (us)", "packets": "forward packets"}))
display(neighbourhood({"SSH, caught": ssh & flag["hgb"], "SSH, missed": ssh & ~flag["hgb"]}))

# %% [markdown]
# **Why.** CICFlowMeter exports most SSH login attempts as *two* records: the real conversation (about 12 s, 21 forward packets) and a tail of one
# packet after the connection was closed (the "TCP appendix" described by Engelen et al., 2021). The label is copied to both. The
# conversation is caught; the tail has no content and lies at distance zero from benign tails. So the detector finds about 95% of
# the *connections*, although the flow-level recall says 50%. The unit of evaluation matters as much as the model.

# %% [markdown]
# ### Case 4. The trees and the MLP disagree: the end of DoS Hulk

# %%
hulk = label == "DoS Hulk"
cases = {
    "caught by both": hulk & flag["hgb"] & flag["mlp"],
    "trees only": hulk & flag["hgb"] & ~flag["mlp"],
    "MLP only": hulk & ~flag["hgb"] & flag["mlp"],
    "missed by both": hulk & ~flag["hgb"] & ~flag["mlp"],
}
print("thresholds:", {NAMES[m]: round(thresholds[m], 3) for m in NAMES})
display(neighbourhood(cases))
groups = {"trees only": np.flatnonzero(cases["trees only"]), "caught by both": np.flatnonzero(cases["caught by both"]), "BENIGN": np.flatnonzero(benign)}
display(errors.feature_medians(x_test_raw, ds.features, groups))

payload = ds.features.index("Total Length of Fwd Packets")
hulk_rows = {SPLIT_NAMES[s]: np.flatnonzero((ds.meta["Label"] == "DoS Hulk") & (ds.meta["split"] == s)) for s in (TRAIN, VAL, TEST)}
by_payload = {}
for split, score_of in ((VAL, val_scores), (TEST, test_scores)):
    rows_of_split = ds.rows(split)
    is_hulk = (ds.meta["Label"].iloc[rows_of_split] == "DoS Hulk").to_numpy()
    empty = np.array(ds.x[rows_of_split, payload]) == 0
    for text, mask in (("without payload", is_hulk & empty), ("with payload", is_hulk & ~empty)):
        by_payload[SPLIT_NAMES[split], text] = {NAMES[m]: (score_of[m][mask] >= thresholds[m]).mean() for m in NAMES}
display(pd.DataFrame(by_payload).T.rename_axis(["split", "Hulk flows"]))
print("share of Hulk flows without forward payload:", {k: round(float((ds.x[v, payload] == 0).mean()), 3) for k, v in hulk_rows.items()})

# %% [markdown]
# **Why.** The disputed flows are mostly Hulk connections without payload, from the last minutes of the campaign. For the "trees only" group
# about 65% of the Train neighbours are attacks, so these flows lie *inside the overlap* of the two classes. The trees give them a score of
# 0.85. The MLP gives 0.55 and stays just below its threshold of 0.62. A likely reason is the shape of the two functions: trees cut the
# overlap into narrow boxes, while the MLP averages over the benign flows nearby. The same smoothness may help the MLP on the
# "MLP only" flows, which lie farther from Train (distance 0.26 instead of 0.01).
#
# The share of empty flows grows from 26% of Hulk in Train to 54% in Test. This alone does **not** explain the loss from Validation to
# Test: recall also falls for Hulk flows *with* payload (table above). The end of the campaign differs in more than one feature,
# which is exactly the kind of drift a shuffled split would hide.

# %% [markdown]
# # Conclusions
#
# * A strict split changes the story: PR-AUC is 0.961 (trees) and 0.957 (MLP), not 0.996.
# * For this tabular problem, gradient-boosted trees are the better default. The MLP is close, faster per flow on the CPU,
#   and slightly more tolerant when the attacker changes the pace, but it is less stable between seeds.
# * With the fingerprints removed, the main limits are in the data: identical feature vectors with both labels, connection fragments and unlabelled scans.
# * Neither model reliably detects unseen attack families. In practice such a classifier complements signatures and anomaly detection; it does not replace them.
# * Next steps: features computed over several flows (for example distinct ports per source and minute), and the corrected
#   labels of Liu et al. (2022).
#
# # References and disclosure
#
# 1. I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
#    Characterization. ICISSP 2018, pp. 108-116. doi:10.5220/0006639801080116. Dataset: https://www.unb.ca/cic/datasets/ids-2017.html
#    (archive obtained from the mirror https://huggingface.co/datasets/bencorn/CICIDS2017; SHA-256 printed above).
# 2. G. Engelen, V. Rimmer, W. Joosen. Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.
#    IEEE SPW 2021, pp. 7-12. doi:10.1109/SPW53761.2021.00009.
# 3. L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen. Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and
#    CSE-CIC-IDS-2018. IEEE CNS 2022, pp. 254-262.
# 4. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollar. Focal Loss for Dense Object Detection. ICCV 2017. arXiv:1708.02002.
# 5. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016. arXiv:1512.03385.
# 6. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019. arXiv:1711.05101.
# 7. I. Loshchilov, F. Hutter. SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR 2017. arXiv:1608.03983.
#
# **Generative AI disclosure.** The code, the tests, this notebook and its text were produced with Claude Code (Anthropic) working from
# the assignment brief. All numbers come from running the code in this repository on the dataset above. No external code was copied.
