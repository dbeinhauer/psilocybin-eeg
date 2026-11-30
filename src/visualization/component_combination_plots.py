"""
Stage-09 figures: how the equal-weight component mixes rank, and how far the pick holds.

The TF maps, topographies and SNR courses of the chosen mixes are drawn with the stage
06/06b plotters (``iva_condition_plots``, ``corrca_plots``, ``assr_snr_plots``); this
module draws only what those have no counterpart for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization.iva_quality_plots import save_fig

_PLUS_COLOR = "#0072B2"
_MINUS_COLOR = "#D55E00"
_BEST_COLOR = "#B8860B"


def plot_mix_landscape(
    table: pd.DataFrame,
    best: Mapping[float, int],
    *,
    title: str,
    save_path: Optional[Path] = None,
):
    """Every mix as a point: Placebo response (x) against the condition separation (y).

    The single components are ringed and named; the best mix at each ``λ`` is a star.
    A score ``separation + λ · SNR_Placebo`` is constant along a line of slope ``−λ``,
    so the best mix at ``λ`` is where such a line last touches the cloud.

    :param table: One ``λ``'s rows of :func:`~src.analysis.component_combination.mix_table`
        (the coordinates do not depend on ``λ``).
    :param best: ``λ`` → the ``mix`` index chosen at it.
    """
    by_mix = table.drop_duplicates("mix").set_index("mix")
    fig, ax = plt.subplots(figsize=(7.2, 5.6), layout="constrained")
    sizes = by_mix["n_members"].to_numpy()
    points = ax.scatter(
        by_mix["snr_placebo"],
        by_mix["separation"],
        c=sizes,
        cmap="viridis",
        s=14,
        alpha=0.75,
        lw=0,
    )
    fig.colorbar(points, ax=ax, label="components in the mix")
    singles = by_mix[by_mix["n_members"] == 1]
    ax.scatter(
        singles["snr_placebo"],
        singles["separation"],
        facecolor="none",
        edgecolor="black",
        s=70,
        lw=1.1,
    )
    for _, row in singles.iterrows():
        ax.annotate(
            row["members"],
            (row["snr_placebo"], row["separation"]),
            xytext=(5, -9),
            textcoords="offset points",
            fontsize=8,
        )
    # One star and one label per chosen mix, naming every λ that picked it.
    lambdas_of: dict[int, list[float]] = {}
    for lam, mix in best.items():
        lambdas_of.setdefault(mix, []).append(lam)
    for mix, lams in lambdas_of.items():
        row = by_mix.loc[mix]
        ax.scatter(
            row["snr_placebo"],
            row["separation"],
            marker="*",
            s=220,
            color=_BEST_COLOR,
            edgecolor="black",
            lw=0.8,
            zorder=5,
        )
        ax.annotate(
            f"λ={', '.join(f'{lam:g}' for lam in lams)}: {row['members']}",
            (row["snr_placebo"], row["separation"]),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.axvline(0.0, color="0.5", lw=0.8)
    ax.set_xlabel("mean Placebo 40 Hz value (pre-stimulus SD)")
    ax.set_ylabel("mean Placebo − Psilocybin (pre-stimulus SD)")
    ax.set_title(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_mix_membership(
    sign_vectors: np.ndarray,
    mix_names: Sequence[str],
    component_names: Sequence[str],
    scores: np.ndarray,
    *,
    title: str,
    save_path: Optional[Path] = None,
):
    """Which components, with which sign, make up each drawn mix.

    :param sign_vectors: ``(n, K)`` in ``{−1, 0, +1}``.
    :param scores: ``(n,)`` each mix's score, shown beside its row.
    """
    sign_vectors = np.asarray(sign_vectors, dtype=float)
    n_mix, n_comp = sign_vectors.shape
    fig, ax = plt.subplots(
        figsize=(1.0 + 0.62 * n_comp + 1.6, 0.8 + 0.42 * n_mix), layout="constrained"
    )
    ax.imshow(sign_vectors, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
    for i in range(n_mix):
        for k in range(n_comp):
            if sign_vectors[i, k]:
                ax.text(
                    k,
                    i,
                    "+" if sign_vectors[i, k] > 0 else "−",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                )
    ax.set_xticks(range(n_comp), component_names, rotation=45, ha="right")
    ax.set_yticks(
        range(n_mix), [f"{name}  ({s:+.3f})" for name, s in zip(mix_names, scores)]
    )
    ax.set_title(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_selection_null(
    null: np.ndarray,
    p_value: float,
    *,
    title: str,
    save_path: Optional[Path] = None,
):
    """The best score under every condition relabelling, the observed one marked.

    :param null: ``(N,)`` max score per relabelling, row 0 the observed labelling.
    """
    null = np.asarray(null, dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.hist(null, bins=min(60, max(10, null.size // 40)), color="0.65", lw=0)
    ax.axvline(null[0], color=_BEST_COLOR, lw=2.2, label="observed")
    ax.set_xlabel("best score over all mixes")
    ax.set_ylabel("relabellings")
    ax.legend(loc="upper right", fontsize=9, title=f"p = {p_value:.4f}")
    ax.set_title(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_leave_one_out(
    picks: pd.DataFrame,
    held_out: np.ndarray,
    in_sample: np.ndarray,
    participants: Sequence[str],
    p_value: float,
    *,
    component_prefix: str = "CC",
    title: str,
    save_path: Optional[Path] = None,
):
    """How stable the pick is without each participant, and what it reads held out.

    Left, per component, how many of the leave-one-out picks hold it (``+`` / ``−``).
    Right, per participant, the Placebo − Psilocybin through the mix picked without
    them (filled) beside the same through the mix picked on everyone (open).

    :param picks: :func:`~src.analysis.component_combination.component_pick_counts`.
    :param held_out: ``(P,)`` held-out differences.
    :param in_sample: ``(P,)`` differences through the all-participant pick.
    :param p_value: Wilcoxon on *held_out*.
    """
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11.5, 3.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.6]},
    )
    names = [f"{component_prefix} {c}" for c in picks["component"]]
    left.bar(names, picks["plus"], color=_PLUS_COLOR, label="+")
    left.bar(names, picks["minus"], bottom=picks["plus"], color=_MINUS_COLOR, label="−")
    left.axhline(len(participants), color="0.4", lw=0.8, ls="--")
    left.set_ylabel("leave-one-out picks holding it")
    left.legend(fontsize=9)
    left.tick_params(axis="x", rotation=45)

    x = np.arange(len(participants))
    right.axhline(0.0, color="0.5", lw=0.8)
    right.scatter(
        x, in_sample, facecolor="none", edgecolor="0.3", s=46, label="in-sample"
    )
    right.scatter(x, held_out, color=_BEST_COLOR, s=34, label="held out", zorder=3)
    right.set_xticks(x, participants, rotation=45, ha="right")
    right.set_ylabel("Placebo − Psilocybin")
    right.legend(fontsize=9, title=f"held-out Wilcoxon p = {p_value:.4f}")
    fig.suptitle(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig
