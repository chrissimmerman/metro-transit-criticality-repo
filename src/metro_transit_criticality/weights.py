"""Edge weighting utilities.

`w_gen` is the generalized edge weight used throughout the project:
  w_gen = in-vehicle travel time (t_sec) + expected wait time (wait_sec)

Expected wait time is derived from frequency as:
  headway = window_seconds / freq
  wait = headway / 2   (random arrival assumption)
"""

from __future__ import annotations

import numpy as np
import networkx as nx

def _detect_edge_attr(G: nx.DiGraph, candidates):
    counts = {c: 0 for c in candidates}
    for _, _, d in G.edges(data=True):
        for c in candidates:
            if c in d and d[c] is not None and np.isfinite(float(d[c])):
                counts[c] += 1
    # return candidate with max hits (or None)
    best = max(counts, key=counts.get) if counts else None
    return best if counts.get(best, 0) > 0 else None

def add_weights_to_graph(G: nx.DiGraph, *, window_seconds: int, verbose: bool = True) -> nx.DiGraph:
    """
    Adds standardized edge attrs:
      freq (int), t_sec (float), wait_sec (float),
      w_time (float), w_gen (float).
    """
    # detect your existing column names (adapt if yours differ)
    freq_attr = _detect_edge_attr(G, ["freq", "edge_frequency", "n_trips", "count"])
    time_attr = _detect_edge_attr(G, ["t_sec", "time_sec", "time_med", "edge_cost_time_sec", "time_cost_sec"])

    # Collect global fallback for t_sec
    t_vals = []
    for _, _, d in G.edges(data=True):
        if time_attr and time_attr in d:
            try:
                tv = float(d[time_attr])
                if np.isfinite(tv) and tv > 0:
                    t_vals.append(tv)
            except Exception:
                pass
    global_t_med = float(np.median(t_vals)) if t_vals else 120.0  # 2 min fallback

    # Apply standard attrs
    missing_t = 0
    for u, v, d in G.edges(data=True):
        # freq
        if freq_attr and freq_attr in d:
            try:
                f = int(d[freq_attr])
            except Exception:
                f = 1
        else:
            f = 1
        f = max(1, f)  # avoid divide by zero

        # in-vehicle time
        if time_attr and time_attr in d:
            try:
                t_sec = float(d[time_attr])
                if not (np.isfinite(t_sec) and t_sec > 0):
                    t_sec = global_t_med
                    missing_t += 1
            except Exception:
                t_sec = global_t_med
                missing_t += 1
        else:
            t_sec = global_t_med
            missing_t += 1

        # headway + expected wait (random arrival assumption)
        headway_sec = float(window_seconds) / float(f)
        wait_sec = 0.5 * headway_sec

        # store
        d["freq"] = f
        d["t_sec"] = t_sec
        d["wait_sec"] = wait_sec
        d["w_time"] = t_sec
        d["w_gen"] = t_sec + wait_sec

    if verbose:
        w = np.array([d["w_gen"] for _, _, d in G.edges(data=True)], dtype=float)
        print(
            f"add_weights_to_graph | edges={G.number_of_edges():,} | "
            f"freq_attr={freq_attr} | time_attr={time_attr} | "
            f"global_t_med={global_t_med:.1f}s | missing_t_filled={missing_t:,} | "
            f"w_gen(min/med/max)=({np.min(w):.1f}/{np.median(w):.1f}/{np.max(w):.1f})"
        )
    return G
