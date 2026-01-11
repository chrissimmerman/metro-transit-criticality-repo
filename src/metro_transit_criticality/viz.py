"""Small plotting/statistics helpers used in notebooks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def band_stats(frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
    g = frame.groupby(["scenario", "k_removed"])[value_col]
    out = g.agg(
        mean="mean",
        p10=lambda s: float(np.nanpercentile(s.astype(float), 10)),
        p90=lambda s: float(np.nanpercentile(s.astype(float), 90)),
    ).reset_index()
    return out

def plot_with_random_band(
    scen: str,
    metric_col: str,
    rand_stats: pd.DataFrame,
    ylabel: str,
    title: str,
    *,
    logy: bool = False,
    filename: str | None = None,
):
    plt.figure(figsize=(9.5, 5.5))
    ax = plt.gca()

    # random band
    r = rand_stats[rand_stats["scenario"] == scen].sort_values("k_removed")
    x = r["k_removed"].to_numpy(dtype=float)
    y_mean = r["mean"].to_numpy(dtype=float)
    y_p10 = r["p10"].to_numpy(dtype=float)
    y_p90 = r["p90"].to_numpy(dtype=float)

    ax.plot(x, y_mean, label="random (mean)")
    ax.fill_between(x, y_p10, y_p90, alpha=0.2, label="random (p10–p90)")

    # targeted lines
    for strat in targeted_strats:
        t = targeted[(targeted["scenario"] == scen) & (targeted["strategy"] == strat)].sort_values("k_removed")
        ax.plot(
            t["k_removed"].to_numpy(dtype=float),
            t[metric_col].to_numpy(dtype=float),
            marker="o",
            linewidth=2,
            label=strat,
        )

    ax.set_title(title)
    ax.set_xlabel("k_removed (edges removed)")
    ax.set_ylabel(ylabel + (" (log scale)" if logy else ""))
    ax.set_xscale("symlog", linthresh=50)  # spreads 0/10/25/50 nicely
    ax.set_xticks(K_LEVELS)
    ax.set_xticklabels([str(k) for k in K_LEVELS], rotation=0)

    if logy:
        ax.set_yscale("log")

    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=200)
    plt.show()

def grouped_bar_by_scenario(
    df_values: pd.DataFrame,
    value_col: str,
    title: str,
    ylabel: str,
    *,
    logy: bool = False,
    filename: str | None = None,
):
    d = df_values.copy()
    d = d[d["scenario"].isin(SCENARIOS)]
    d = d[d["strategy"].isin([s for s in STRATEGY_ORDER if s in d["strategy"].unique()] + ["random_mean"])]

    pivot = d.pivot(index="scenario", columns="strategy", values=value_col).reindex(SCENARIOS)

    plt.figure(figsize=(11.5, 5.5))  # a bit wider to make room
    ax = plt.gca()

    x = np.arange(len(pivot.index))
    cols = list(pivot.columns)

    width = 0.8 / max(1, len(cols))
    for i, c in enumerate(cols):
        ax.bar(
            x + (i - (len(cols)-1)/2) * width,
            pivot[c].to_numpy(dtype=float),
            width=width,
            label=c
        )

    ax.set_title(title)
    ax.set_xlabel("Scenario")
    ax.set_ylabel(ylabel + (" (log scale)" if logy else ""))
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)

    if logy:
        ax.set_yscale("log")

    ax.grid(True, axis="y", alpha=0.25)

    # ---- legend OUTSIDE ----
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True
    )

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=200, bbox_inches="tight")  # <-- important when legend is outside
    plt.show()

def auc_over_k(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    x_norm = x / x.max() if x.max() else x
    return float(np.trapz(y, x_norm))

def first_k_below(group: pd.DataFrame, thr: float = 0.5):
    g = group.sort_values("k_removed")
    below = g[g["reach"] < thr]
    return int(below["k_removed"].iloc[0]) if len(below) else np.nan
