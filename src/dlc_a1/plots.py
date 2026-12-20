"""Figures of the notebook. Colours are fixed per entity across all charts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import precision_recall_curve

from .config import FIGURES
from .experiments import NAMES
from .splits import PURGED, SPLIT_NAMES, TEST, TRAIN, VAL

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {"lr": "#257de0", "hgb": "#f47230", "mlp": "#00b894"}
MODEL_MARKERS = {"lr": "o", "hgb": "s", "mlp": "D"}
SPLIT_COLORS = {TRAIN: "#9c9c9c", VAL: "#f2a600", TEST: "#6a4ce2", PURGED: "#ffffff"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#257de0", "#0b3a70"])


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    return path


def class_counts(counts: pd.Series) -> plt.Figure:
    counts = counts.sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = ["#9c9c9c" if c == "BENIGN" else "#257de0" for c in counts.index]
    ax.barh(counts.index, counts.to_numpy(), color=colors, height=0.65)
    for i, value in enumerate(counts):
        ax.text(value * 1.15, i, f"{value:,}", va="center", fontsize=9)
    ax.set(
        xscale="log",
        xlim=(5, counts.max() * 12),
        xlabel="flows (log scale)",
        title="Class counts span five orders of magnitude",
    )
    ax.grid(axis="y", visible=False)
    return fig


def split_timeline(blocks: pd.DataFrame, campaigns: pd.DataFrame) -> plt.Figure:
    """Flows per minute coloured by split; attack windows drawn above."""
    dates = sorted(blocks["date"].unique())
    fig, axes = plt.subplots(len(dates), 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    for ax, date in zip(axes, dates, strict=True):
        part = blocks[blocks["date"] == date]
        hour = (part["minute"] - date).dt.total_seconds() / 3600
        for split in (TRAIN, VAL, TEST):
            mask = part["split"] == split
            ax.bar(hour[mask], part.loc[mask, "flows"], width=1 / 60, color=SPLIT_COLORS[split])
        ax.set(yscale="log", ylim=(10, 1e7), ylabel="flows / min", title=pd.Timestamp(date).day_name())
        ax.set_yticks([1e2, 1e4])
        rows = campaigns[campaigns["date"] == date].sort_values("start")
        for level, (_, row) in enumerate(rows.iterrows()):
            start, end = ((row[k] - date).total_seconds() / 3600 for k in ("start", "end"))
            height = 10 ** (6.75 - 0.62 * (level % 4))
            ax.plot(
                [start, max(end, start + 0.03)], [height] * 2, color=INK, linewidth=3, solid_capstyle="butt"
            )
            ax.text(max(end, start + 0.03) + 0.04, height, row["Label"], va="center", fontsize=7.5)
    axes[-1].set(xlabel="local time (h)", xlim=(8.6, 17.4))
    handles = [Patch(color=SPLIT_COLORS[s], label=SPLIT_NAMES[s]) for s in (TRAIN, VAL, TEST)]
    handles.append(Line2D([], [], color=INK, linewidth=3, label="attack campaign (1st-99th percentile)"))
    fig.legend(handles=handles, loc="outside upper right", ncols=4)
    return fig


def fingerprint_values(window: pd.Series, is_attack: np.ndarray, top: int = 12) -> plt.Figure:
    """Distribution of the initial TCP window for BENIGN and attack flows."""
    values = window.astype(int)
    share = pd.DataFrame(
        {
            "BENIGN": values[~is_attack].value_counts(normalize=True),
            "attack": values[is_attack].value_counts(normalize=True),
        }
    ).fillna(0)
    share = share.loc[share.max(axis=1).nlargest(top).index].sort_index()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    at = np.arange(len(share))
    ax.bar(at - 0.2, share["BENIGN"], 0.36, color="#9c9c9c", label="BENIGN")
    ax.bar(at + 0.2, share["attack"], 0.36, color="#257de0", label="attack")
    ax.set_xticks(at, share.index)
    ax.set(
        xlabel="Init_Win_bytes_forward (exact value; -1 = no TCP window)",
        ylabel="share of class",
        title="Some window sizes appear almost only in attacks: a fingerprint of the attacking machine",
    )
    ax.grid(axis="x", visible=False)
    ax.legend()
    return fig


def tuning_chart(trials: dict[str, list[dict]]) -> plt.Figure:
    """Validation PR-AUC of every tried configuration."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, (name, rows) in zip(axes, trials.items(), strict=True):
        rows = sorted(rows, key=lambda r: r["PR-AUC"])
        labels = [", ".join(str(v) for v in r["params"].values()) for r in rows]
        scores = [r["PR-AUC"] for r in rows]
        ax.plot(scores, range(len(rows)), MODEL_MARKERS[name], color=MODEL_COLORS[name], linestyle="none")
        ax.set_yticks(range(len(rows)), labels, fontsize=8)
        ax.annotate(
            f"{scores[-1]:.4f}",
            (scores[-1], len(rows) - 1),
            textcoords="offset points",
            xytext=(-8, 0),
            ha="right",
            va="center",
            fontsize=9,
        )
        ax.set(title=f"{NAMES[name]}\n({', '.join(rows[0]['params'])})", xlabel="validation PR-AUC")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    return fig


def learning_curves(histories: list[dict]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    styles = ["-", "--", ":"]
    for history, style in zip(histories, styles, strict=False):
        table = pd.DataFrame(history["history"])
        label = f"seed {history['seed']}"
        axes[0].plot(table["epoch"], table["train_loss"], style, color=MUTED, label=f"train, {label}")
        axes[0].plot(
            table["epoch"], table["val_loss"], style, color=MODEL_COLORS["mlp"], label=f"validation, {label}"
        )
        axes[1].plot(table["epoch"], table["val_pr_auc"], style, color=MODEL_COLORS["mlp"], label=label)
        axes[1].plot(history["best_epoch"], history["val_pr_auc"], "o", color=INK, markersize=7)
    axes[1].plot([], [], "o", color=INK, label="restored checkpoint")
    axes[0].set(xlabel="epoch", ylabel="class-balanced loss", title="Loss (dropout is active on train only)")
    axes[1].set(xlabel="epoch", ylabel="validation PR-AUC", title="Early-stopping criterion")
    axes[0].legend(fontsize=8, ncols=2)
    axes[1].legend(fontsize=8)
    return fig


def threshold_chart(sweeps: dict[str, pd.DataFrame], chosen: dict[str, float], budget: float) -> plt.Figure:
    """Validation recall and precision against FPR with the locked points."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name, sweep in sweeps.items():
        point = sweep.iloc[(sweep["threshold"] - chosen[name]).abs().argmin()]
        # Several thresholds can share one FPR; keep the best value of each metric.
        sweep = sweep[sweep["fpr"] > 0].groupby("fpr", as_index=False).max()
        for ax, metric in zip(axes, ("recall", "precision"), strict=True):
            ax.plot(sweep["fpr"], sweep[metric], color=MODEL_COLORS[name], label=NAMES[name])
            ax.plot(
                point["fpr"],
                point[metric],
                MODEL_MARKERS[name],
                color=MODEL_COLORS[name],
                markeredgecolor="white",
                markersize=10,
            )
    for ax, metric in zip(axes, ("recall", "precision"), strict=True):
        ax.axvline(budget, color=INK, linewidth=1, linestyle="--")
        ax.set(
            xscale="log",
            xlim=(1e-5, 0.3),
            ylim=(0, 1.03),
            xlabel="false positive rate on Validation",
            ylabel=metric,
            title=f"{metric.capitalize()} vs FPR",
        )
    axes[0].text(budget * 1.1, 0.05, "FPR budget", fontsize=9)
    axes[1].legend(loc="lower left")
    return fig


def pr_curves(y: np.ndarray, scores: dict[str, np.ndarray], points: dict[str, dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for name, score in scores.items():
        precision, recall, _ = precision_recall_curve(y, score)
        step = max(len(recall) // 4000, 1)
        ax.plot(
            recall[::step],
            precision[::step],
            color=MODEL_COLORS[name],
            label=f"{NAMES[name]} (PR-AUC {points[name]['PR-AUC']:.3f})",
        )
        ax.plot(
            points[name]["Recall"],
            points[name]["Precision"],
            MODEL_MARKERS[name],
            color=MODEL_COLORS[name],
            markeredgecolor="white",
            markersize=10,
        )
    ax.axhline(y.mean(), color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.01, y.mean() + 0.015, "random classifier", color=MUTED, fontsize=9)
    ax.set(
        xlabel="recall",
        ylabel="precision",
        xlim=(0, 1.02),
        ylim=(0, 1.03),
        title="Test PR curves; markers: thresholds locked on Validation",
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.2))
    return fig


def confusion_matrices(runs: dict[str, dict]) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for ax, (name, run) in zip(axes, runs.items(), strict=True):
        matrix = np.array([[run["TN"], run["FP"]], [run["FN"], run["TP"]]])
        share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{value:,}\n{share[i, j]:.2%}",
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.4 else INK,
            )
        ax.set_xticks([0, 1], ["BENIGN", "attack"])
        ax.set_yticks([0, 1], ["BENIGN", "attack"])
        ax.set(xlabel="predicted", ylabel="actual", title=NAMES[name])
        ax.grid(visible=False)
    return fig


def class_recall_heatmap(table: pd.DataFrame, support: pd.Series, title: str) -> plt.Figure:
    """Rows are attack classes, columns are models, values are recall."""
    fig, ax = plt.subplots(figsize=(6.6, 0.36 * len(table) + 1.4))
    ax.imshow(table, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(
            j, i, f"{value:.3f}", ha="center", va="center", color="white" if value > 0.5 else INK, fontsize=9
        )
    ax.set_xticks(range(table.shape[1]), [NAMES[c] for c in table.columns])
    ax.set_yticks(range(len(table)), [f"{c} (n={support[c]:,})" for c in table.index])
    ax.grid(visible=False)
    ax.set_title(title)
    return fig


def grouped_dots(table: pd.DataFrame, spread: pd.DataFrame, xlabel: str, title: str) -> plt.Figure:
    """One row per scenario, one marker per model (mean, whisker = std)."""
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * len(table) + 1.6))
    offsets = dict(zip(table.columns, np.linspace(-0.2, 0.2, table.shape[1]), strict=True))
    for name in table.columns:
        at = np.arange(len(table)) + offsets[name]
        ax.errorbar(
            table[name],
            at,
            xerr=spread[name].fillna(0),
            fmt=MODEL_MARKERS[name],
            color=MODEL_COLORS[name],
            markersize=8,
            capsize=3,
            label=NAMES[name],
        )
        for x, gap, y in zip(table[name], spread[name].fillna(0), at, strict=True):
            ax.text(x + gap + 0.018, y, f"{x:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(table)), table.index)
    ax.invert_yaxis()
    ax.set(xlabel=xlabel, xlim=(-0.02, 1.1), title=title)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.9 / len(table) if len(table) < 5 else -0.14), ncols=3
    )
    return fig


def stretch_lines(table: pd.DataFrame) -> plt.Figure:
    """Recall and PR-AUC of every model as the attacker changes the pace."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    for ax, metric in zip(axes, ("Recall", "PR-AUC"), strict=True):
        for name in NAMES:
            part = table[table["model"] == name]
            stats = part.groupby("factor")[metric].agg(["mean", "std"]).fillna(0)
            ax.plot(
                stats.index,
                stats["mean"],
                marker=MODEL_MARKERS[name],
                color=MODEL_COLORS[name],
                label=NAMES[name],
            )
            ax.fill_between(
                stats.index,
                stats["mean"] - stats["std"],
                stats["mean"] + stats["std"],
                color=MODEL_COLORS[name],
                alpha=0.15,
                linewidth=0,
            )
        ticks = sorted(table["factor"].unique())
        ax.set(
            xscale="log",
            ylim=(0, 1.03),
            xlabel="time-stretch factor of attack flows (1 = original)",
            ylabel=metric,
            title=f"Test {metric}",
        )
        ax.set_xticks(ticks, [f"{t:g}x" for t in ticks])
        ax.minorticks_off()
    axes[0].legend(loc="lower center")
    return fig
