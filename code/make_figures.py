"""Generate presentation figures from results/results.csv.

Usage (from code/):
    python make_figures.py

Writes PNGs (dark theme, matching the final slide deck brief) to
../presentation/figures/. No models are trained.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_CSV = Path(__file__).parent / "results" / "results.csv"
OUT_DIR = Path(__file__).parent.parent / "presentation" / "figures"

BG = "#0f172a"
FG = "#e2e8f0"
GRID = "#334155"
C_GCN = "#64748b"
C_SEMI = "#38bdf8"
C_OURS = "#a78bfa"
C_ABL = "#f472b6"
C_CE = "#38bdf8"
C_FOCAL = "#fb923c"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.edgecolor": GRID, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG, "axes.grid": True,
    "grid.color": GRID, "grid.alpha": 0.4, "font.size": 13,
    "font.family": "DejaVu Sans",
})


def load():
    with RESULTS_CSV.open() as f:
        return list(csv.DictReader(f))


def select(rows, dataset, model, cw="1", rho=None, loss="ce", seed=None):
    selected = [
        r for r in rows
        if r["dataset"] == dataset
        and r["model"] == model
        and r.get("class_weight", "1") == cw
        and r.get("loss", "ce") == loss
        and (rho is None or r.get("rho", "0.5") == rho)
        and (seed is None or r["seed"] == str(seed))
    ]
    if not selected:
        raise ValueError(
            f"no rows for {dataset=}, {model=}, {cw=}, {rho=}, {loss=}, {seed=}"
        )
    return selected


def stats(rows, dataset, model, cw="1", rho=None, loss="ce", seed=None):
    selected = select(rows, dataset, model, cw, rho, loss, seed)
    out = {}
    for metric in ["test_auroc", "test_auprc", "test_f1_macro", "test_recall@100"]:
        values = [float(r[metric]) for r in selected]
        out[metric] = (
            np.mean(values),
            np.std(values, ddof=1) if len(values) > 1 else 0.0,
        )
    return out


def finish_figure(fig, filename, legend_handles, legend_labels, title, legend_cols=3):
    fig.suptitle(title, fontsize=15, y=0.99)
    fig.legend(
        legend_handles,
        legend_labels,
        frameon=False,
        loc="upper center",
        ncol=legend_cols,
        bbox_to_anchor=(0.5, 0.93),
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    fig.savefig(OUT_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_main(rows):
    models = [
        ("gcn", "GCN", C_GCN),
        ("semignn", "SemiGNN", C_SEMI),
        ("ours_v2", "Ours-v2", C_OURS),
    ]
    metrics = [
        ("test_auroc", "AUROC"),
        ("test_auprc", "AUPRC"),
        ("test_f1_macro", "F1-macro"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, dataset, title in zip(axes, ["yelp", "amazon"], ["YelpChi", "Amazon"]):
        x = np.arange(len(metrics))
        width = 0.26
        for i, (model, label, color) in enumerate(models):
            summary = stats(rows, dataset, model, rho="0.5" if model == "ours_v2" else None)
            means = [summary[metric][0] for metric, _ in metrics]
            stds = [summary[metric][1] for metric, _ in metrics]
            bars = ax.bar(
                x + (i - 1) * width,
                means,
                width,
                label=label,
                color=color,
                yerr=stds,
                capsize=4,
                error_kw={"ecolor": FG, "lw": 1.2},
            )
            for bar, value in zip(bars, means):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.02,
                    f"{value:.3f}",
                    ha="center",
                    fontsize=9,
                    color=FG,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in metrics])
        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
        ax.set_ylim(0, 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    finish_figure(fig, "fig1_main_results.png", handles, labels, "Final main results (mean ± std, 3 seeds)")


def fig_ablation(rows):
    variants = [
        ("ours", "Original", C_OURS),
        ("ours_nofilter", "− similarity", C_ABL),
        ("ours_nosampler", "− fraud sampler", C_GCN),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, dataset, title in zip(axes, ["yelp", "amazon"], ["YelpChi", "Amazon"]):
        x = np.arange(2)
        width = 0.26
        for i, (model, label, color) in enumerate(variants):
            summary = stats(rows, dataset, model)
            values = [summary["test_auroc"][0], summary["test_f1_macro"][0]]
            errors = [summary["test_auroc"][1], summary["test_f1_macro"][1]]
            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=label,
                color=color,
                yerr=errors,
                capsize=4,
                error_kw={"ecolor": FG, "lw": 1.2},
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.02,
                    f"{value:.3f}",
                    ha="center",
                    fontsize=9,
                    color=FG,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["AUROC", "F1-macro"])
        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
        ax.set_ylim(0, 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    finish_figure(fig, "fig2_ablation.png", handles, labels, "Multi-seed ablation (mean ± std, 3 seeds)")


def fig_imbalance(rows):
    fraud = {"YelpChi": 14.5, "Amazon": 9.5}
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (name, pct) in zip(axes, fraud.items()):
        ax.pie(
            [pct, 100 - pct],
            labels=["fraud", "genuine"],
            colors=[C_OURS, GRID],
            autopct="%.1f%%",
            startangle=90,
            wedgeprops={"width": 0.42, "edgecolor": BG},
            textprops={"color": FG, "fontsize": 12},
        )
        ax.set_title(name, fontsize=16, fontweight="bold")
    fig.suptitle("Class imbalance in the benchmarks", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_imbalance_donuts.png", dpi=200)
    plt.close(fig)


def fig_interaction(rows):
    cells = [
        ("1", "ours", "weights ON\nsampler ON"),
        ("1", "ours_nosampler", "weights ON\nsampler OFF"),
        ("0", "ours", "weights OFF\nsampler ON"),
        ("0", "ours_nosampler", "weights OFF\nsampler OFF"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, dataset, title in zip(axes, ["yelp", "amazon"], ["YelpChi", "Amazon"]):
        x = np.arange(len(cells))
        auroc = [stats(rows, dataset, model, cw, seed=42)["test_auroc"][0] for cw, model, _ in cells]
        f1 = [stats(rows, dataset, model, cw, seed=42)["test_f1_macro"][0] for cw, model, _ in cells]
        width = 0.38
        ax.bar(x - width / 2, auroc, width, label="AUROC", color=C_SEMI)
        ax.bar(x + width / 2, f1, width, label="F1-macro", color=C_OURS)
        for xi, value in zip(x - width / 2, auroc):
            ax.text(xi, value + 0.02, f"{value:.3f}", ha="center", fontsize=9, color=FG)
        for xi, value in zip(x + width / 2, f1):
            ax.text(xi, value + 0.02, f"{value:.3f}", ha="center", fontsize=9, color=FG)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, _, label in cells], fontsize=10)
        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
        ax.set_ylim(0, 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    finish_figure(
        fig,
        "fig4_interaction.png",
        handles,
        labels,
        "Imbalance mechanisms: 2×2 interaction (seed 42)",
        legend_cols=2,
    )


def fig_rho(rows):
    rhos = ["0.25", "0.5", "0.75", "1.0"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, dataset, title in zip(axes, ["yelp", "amazon"], ["YelpChi", "Amazon"]):
        auroc = [stats(rows, dataset, "ours_v2", rho=rho, seed=42)["test_auroc"][0] for rho in rhos]
        f1 = [stats(rows, dataset, "ours_v2", rho=rho, seed=42)["test_f1_macro"][0] for rho in rhos]
        ax.plot(rhos, auroc, marker="o", linewidth=2.5, markersize=8, label="AUROC", color=C_SEMI)
        ax.plot(rhos, f1, marker="o", linewidth=2.5, markersize=8, label="F1-macro", color=C_OURS)
        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
        ax.set_xlabel("Keep ratio ρ")
        ax.set_ylim(0.64, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    finish_figure(
        fig,
        "fig5_rho_sensitivity.png",
        handles,
        labels,
        "Ours-v2 keep-ratio sensitivity (seed 42)",
        legend_cols=2,
    )


def fig_loss(rows):
    losses = [("ce", "Weighted CE", C_CE), ("focal", "Focal loss", C_FOCAL)]
    metrics = [
        ("test_auroc", "AUROC"),
        ("test_auprc", "AUPRC"),
        ("test_f1_macro", "F1-macro"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, dataset, title in zip(axes, ["yelp", "amazon"], ["YelpChi", "Amazon"]):
        x = np.arange(len(metrics))
        width = 0.34
        for i, (loss, label, color) in enumerate(losses):
            summary = stats(rows, dataset, "ours_v2", rho="0.5", loss=loss)
            means = [summary[metric][0] for metric, _ in metrics]
            stds = [summary[metric][1] for metric, _ in metrics]
            bars = ax.bar(
                x + (i - 0.5) * width,
                means,
                width,
                label=label,
                color=color,
                yerr=stds,
                capsize=4,
                error_kw={"ecolor": FG, "lw": 1.2},
            )
            for bar, value in zip(bars, means):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.02,
                    f"{value:.3f}",
                    ha="center",
                    fontsize=9,
                    color=FG,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in metrics])
        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
        ax.set_ylim(0, 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    finish_figure(
        fig,
        "fig6_loss_comparison.png",
        handles,
        labels,
        "Ours-v2 loss comparison (mean ± std, 3 seeds)",
        legend_cols=2,
    )


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load()
    fig_main(rows)
    fig_ablation(rows)
    fig_imbalance(rows)
    fig_interaction(rows)
    fig_rho(rows)
    fig_loss(rows)
    print("wrote figures to", OUT_DIR)
    for path in sorted(OUT_DIR.glob("*.png")):
        print(" -", path.name)
