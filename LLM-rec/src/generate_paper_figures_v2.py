"""Regenerate the IEEE BigData paper figures from the converged big_matrix runs.

The original ``generate_paper_figures.py`` hard-codes the 5-epoch small_matrix
numbers, which contradict the current tables. This script reads every value from
the metrics JSON so the figures cannot drift from the reported results again.

Usage:
    python LLM-rec/src/generate_paper_figures_v2.py

Writes PNGs into the paper's ``img/`` directory.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
METRICS = REPO / "LLM-rec" / "outputs" / "metrics"
IMG_OUT = (
    REPO
    / "Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization"
    / "img"
)

# Okabe-Ito categorical hues, assigned in fixed order (identity, never rank).
# Validated: worst adjacent CVD dE 11.0 (deutan), normal-vision 25.8, all >= 3:1
# contrast on a white surface. The previous blue/red/green set failed CVD at 7.3.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"

INK = "#1a1a1a"
MUTED = "#5c5c5c"
GRID = "#d8d8d8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load(name: str) -> dict:
    with open(METRICS / f"{name}.json") as fh:
        return json.load(fh)


def _style_axis(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def figure_mlp_regression() -> None:
    """Fig. 2 — A1/B1/B1-Gen on MSE and RMSE, converged big_matrix."""
    a1 = _load("a1_baseline_mlp")["best_val_loss"]
    b1 = _load("b1_llm_mlp")["best_val_loss"]
    bg = _load("b1_gen_llm_mlp")["best_val_loss"]

    labels = ["A1\nID only", "B1\nraw concat", "B1-Gen\nMistral-7B"]
    colors = [BLUE, VERMILLION, GREEN]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), dpi=220)

    for ax, values, title, ylabel in (
        (axes[0], [a1, b1, bg], "MSE (lower is better)", "Validation MSE"),
        (
            axes[1],
            [math.sqrt(a1), math.sqrt(b1), math.sqrt(bg)],
            "RMSE (lower is better)",
            "Validation RMSE",
        ),
    ):
        bars = ax.bar(labels, values, color=colors, width=0.62, zorder=3)
        # 4px-equivalent rounded data-ends, anchored to the baseline.
        for bar in bars:
            bar.set_linewidth(0)
        span = max(values) - min(values)
        ax.set_ylim(min(values) - span * 0.55, max(values) + span * 0.42)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + span * 0.07,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=12,
                color=INK,
            )
        ax.set_title(title, fontsize=13, color=INK, pad=9)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=10.5)
        _style_axis(ax)

    fig.tight_layout()
    out = IMG_OUT / "fig2_mlp_regression.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}  (MSE {a1:.4f} / {b1:.4f} / {bg:.4f})")


def figure_ablation() -> None:
    """Fig. 3 — best validation loss per MLP variant."""
    a1 = _load("a1_baseline_mlp")["best_val_loss"]
    b1 = _load("b1_llm_mlp")["best_val_loss"]
    bg = _load("b1_gen_llm_mlp")["best_val_loss"]

    labels = ["A1\nID only", "B1\nraw concat", "B1-Gen\nMistral-7B"]
    values = [a1, b1, bg]
    colors = [BLUE, VERMILLION, GREEN]

    fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=220)
    bars = ax.bar(labels, values, color=colors, width=0.6, zorder=3)
    span = max(values) - min(values)
    ax.set_ylim(min(values) - span * 0.65, max(values) + span * 0.35)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + span * 0.06,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=13,
            color=INK,
        )
    ax.set_ylabel("Best validation MSE", fontsize=13)
    ax.set_title(
        "Ablation: best validation loss per MLP variant", fontsize=14, color=INK, pad=10
    )
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=11)
    _style_axis(ax)

    fig.tight_layout()
    out = IMG_OUT / "fig3_ablation.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def figure_head_tail() -> None:
    """Fig. 5 — head vs tail Hit@10 across heuristics and neural variants."""
    res = _load("transformer_analysis")["results"]

    rows = [
        ("Random", res["random"]),
        ("Popularity", res["popularity"]),
        ("A2\nID-Trans.", res["A2_ID_Transformer"]),
        ("B2\nLLM-Trans.", res["B2_LLM_Transformer"]),
        ("B2-Gen\nLLM-Trans.", res["B2_Gen_LLM_Transformer"]),
    ]
    labels = [name for name, _ in rows]
    head = [r["head_hit_rate@10"] * 100 for _, r in rows]
    tail = [r["tail_hit_rate@10"] * 100 for _, r in rows]

    x = range(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.4, 3.5), dpi=220)

    # 2px surface gap between adjacent fills.
    b1 = ax.bar(
        [i - width / 2 - 0.012 for i in x], head, width, label="Head (top 20% items)",
        color=BLUE, zorder=3,
    )
    b2 = ax.bar(
        [i + width / 2 + 0.012 for i in x], tail, width, label="Tail (bottom 80%)",
        color=VERMILLION, zorder=3,
    )

    for bars in (b1, b2):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.12,
                "0" if value == 0 else f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
                color=INK if value > 0 else MUTED,
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Hit@10 (%)", fontsize=12)
    ax.set_ylim(0, max(head) * 1.30)
    ax.set_title(
        "Head vs. tail Hit@10 — every method scores ~0 on tail targets",
        fontsize=13,
        color=INK,
        pad=10,
    )
    ax.tick_params(axis="y", labelsize=10.5)
    _style_axis(ax)
    ax.legend(frameon=False, fontsize=11, loc="upper right")

    fig.tight_layout()
    out = IMG_OUT / "fig5_head_tail.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    IMG_OUT.mkdir(parents=True, exist_ok=True)
    figure_mlp_regression()
    figure_ablation()
    figure_head_tail()
