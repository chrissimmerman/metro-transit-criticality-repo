"""Disruption simulations for targeted vs random edge removals."""

from __future__ import annotations
import random
import numpy as np
import pandas as pd
import networkx as nx
from joblib import Parallel, delayed
from tqdm import tqdm
try:
    from tqdm_joblib import tqdm_joblib  # type: ignore
except Exception:  # pragma: no cover
    # Optional dependency. We keep a no-op fallback so the core sims still run.
    from contextlib import contextmanager

    @contextmanager
    def tqdm_joblib(*_args, **_kwargs):
        yield

from .centrality import (
    make_random_edge_rank,
    targeted_rank_from_scores,
    targeted_rank_from_eb,
    adaptive_targeted_rank,
    edge_betweenness_scores,
)

# Defaults (mirror the notebook) ------------------------------
KS_DEFAULT = (0, 10, 25, 50, 100, 200, 400, 800)
MAX_K_DEFAULT = max(KS_DEFAULT)
PAIR_SEED_DEFAULT = 7
EB_K_DEFAULT = 800
EB_SEED_DEFAULT = 7
ADAPTIVE_STEP_DEFAULT = 25

ks = KS_DEFAULT
MAX_K = MAX_K_DEFAULT
PAIR_SEED = PAIR_SEED_DEFAULT
EB_K = EB_K_DEFAULT
EB_SEED = EB_SEED_DEFAULT
ADAPTIVE_STEP = ADAPTIVE_STEP_DEFAULT

def lwcc_nodes(G: nx.DiGraph) -> set:
    # weak connectivity for directed graphs
    comps = nx.weakly_connected_components(G)
    return set(max(comps, key=len)) if G.number_of_nodes() else set()

def lwcc_nodes_directed(G: nx.DiGraph) -> set[str]:
    comps = list(nx.weakly_connected_components(G))
    return set(max(comps, key=len)) if comps else set()

def sample_pairs_once(G_base: nx.DiGraph, nodes: set, *, weight="w_gen", k_pairs: int = 2000, seed: int = 7):
    rng = random.Random(seed)
    nodes = list(nodes)
    if len(nodes) < 2:
        return []

    # Oversample a bit because we’ll discard unreachable pairs
    target = k_pairs
    pairs = []
    attempts = 0
    max_attempts = 10 * k_pairs

    # Cache reachability from each sampled source in the BASE graph
    reach_cache = {}

    while len(pairs) < target and attempts < max_attempts:
        u = rng.choice(nodes)
        v = rng.choice(nodes)
        attempts += 1
        if u == v:
            continue

        if u not in reach_cache:
            # baseline reachable set from u (weighted/unweighted doesn’t matter for “reachable”)
            reach_cache[u] = set(nx.single_source_shortest_path_length(G_base, u).keys())

        if v in reach_cache[u]:
            pairs.append((u, v))

    return pairs

def pair_distances_weighted(G: nx.DiGraph, pairs, weight: str = "w_gen"):
    """
    Compute weighted shortest path distances for a fixed list of OD pairs.
    Returns np.array with np.nan for unreachable pairs.
    """
    if not pairs:
        return np.array([], dtype=float)

    # group targets by source for faster dijkstra
    by_src = {}
    for u, v in pairs:
        by_src.setdefault(u, []).append(v)

    out = np.full(len(pairs), np.nan, dtype=float)

    # index pairs for quick assignment
    pair_to_idxs = {}
    for i, (u, v) in enumerate(pairs):
        pair_to_idxs.setdefault(u, []).append((v, i))

    for u, targets_with_idx in pair_to_idxs.items():
        try:
            dist_map = nx.single_source_dijkstra_path_length(G, u, weight=weight)
        except Exception:
            continue
        for v, i in targets_with_idx:
            d = dist_map.get(v)
            if d is not None and np.isfinite(d):
                out[i] = float(d)

    return out

def run_disruption(name, G, eb_dict, *, ks=ks, seed=7):
    # targeted rank = betweenness desc
    rank = [e for e, _ in sorted(eb_dict.items(), key=lambda kv: kv[1], reverse=True)]
    out = pd.concat(
        [
            simulate_edge_removals(G, edge_rank=rank, ks=ks, label="targeted", seed=seed),
            simulate_edge_removals(G, edge_rank=make_random_edge_rank(G, seed=seed), ks=ks, label="random", seed=seed),
        ],
        ignore_index=True,
    )
    out.insert(0, "scenario", name)
    return out

def run_one_random(scenario_name, G, rank_seed):
    rank = make_random_edge_rank(G, seed=rank_seed)
    df = simulate_edge_removals(
        G,
        edge_rank=rank,
        ks=ks,
        label="random",
        seed=PAIR_SEED,   # fixed OD pairs
    )
    df.insert(0, "scenario", scenario_name)
    df["seed"] = int(rank_seed)
    return df

def run_one_targeted_variants(scenario_name, G, eb_dict_weighted):
    """
    Produces 3 targeted variants per scenario:
      1) targeted_static_weighted      (your original: static rank from precomputed weighted betweenness)
      2) targeted_adaptive_weighted    (recompute weighted betweenness after each batch removal)
      3) targeted_static_unweighted    (static rank from unweighted betweenness)
      (optional extra) targeted_adaptive_unweighted  (commented; enable if you want)
    """
    dfs = []

    # 1) static weighted (original behavior)
    rank_static_w = targeted_rank_from_scores(G, eb_dict_weighted)
    df1 = simulate_edge_removals(
        G,
        edge_rank=rank_static_w,
        ks=ks,
        label="targeted_static_weighted",
        seed=PAIR_SEED,
    )
    df1.insert(0, "scenario", scenario_name)
    df1["seed"] = -1
    dfs.append(df1)

    # 2) adaptive weighted
    rank_adapt_w = adaptive_targeted_rank(
        G,
        weight="w_gen",
        k_total=MAX_K,
        step=ADAPTIVE_STEP,
        eb_k=EB_K,
        seed=EB_SEED,
    )
    df2 = simulate_edge_removals(
        G,
        edge_rank=rank_adapt_w,
        ks=ks,
        label="targeted_adaptive_weighted",
        seed=PAIR_SEED,
    )
    df2.insert(0, "scenario", scenario_name)
    df2["seed"] = -2
    dfs.append(df2)

    # 3) static unweighted (bridge-ish targeting proxy)
    scores_unw = edge_betweenness_scores(G, weight=None, k=EB_K, seed=EB_SEED, normalized=True)
    rank_static_unw = targeted_rank_from_scores(G, scores_unw)
    df3 = simulate_edge_removals(
        G,
        edge_rank=rank_static_unw,
        ks=ks,
        label="targeted_static_unweighted",
        seed=PAIR_SEED,
    )
    df3.insert(0, "scenario", scenario_name)
    df3["seed"] = -3
    dfs.append(df3)

    # OPTIONAL 4) adaptive unweighted (often very disconnecting; can be expensive)
    rank_adapt_unw = adaptive_targeted_rank(
        G,
        weight=None,
        k_total=MAX_K,
        step=ADAPTIVE_STEP,
        eb_k=EB_K,
        seed=EB_SEED,
    )
    df4 = simulate_edge_removals(
        G,
        edge_rank=rank_adapt_unw,
        ks=ks,
        label="targeted_adaptive_unweighted",
        seed=PAIR_SEED,
    )
    df4.insert(0, "scenario", scenario_name)
    df4["seed"] = -4
    dfs.append(df4)

    return pd.concat(dfs, ignore_index=True)

def simulate_edge_removals(
    G: nx.DiGraph,
    *,
    edge_rank: list[tuple[str,str]],   # ordered edges to remove
    ks=(0, 10, 25, 50, 100, 200, 400, 800),
    weight="w_gen",
    k_pairs=2000,
    seed=7,
    label="targeted"
) -> pd.DataFrame:
    """
    Removes first k edges from edge_rank and tracks connectivity + avg path length.
    """
    rows = []
    G0 = G.copy()
    # --- FIX: baseline evaluation scope + fixed sampled OD pairs ---
    base_nodes = lwcc_nodes(G0)  # fixed node population
    G0_eval = G0.subgraph(base_nodes).copy()

    pairs = sample_pairs_once(G0_eval, base_nodes, weight=weight, k_pairs=k_pairs, seed=seed)
    n_pairs_sampled = len(pairs)


    d0 = pair_distances_weighted(G0_eval, pairs, weight=weight)
    base_mask = np.isfinite(d0)


    for k in ks:
        H = G0.copy()
        # remove edges that actually exist
        rm = [(u, v) for (u, v) in edge_rank[:k] if H.has_edge(u, v)]
        H.remove_edges_from(rm)

        nodes_lwcc = lwcc_nodes(H)
        frac_lwcc = len(nodes_lwcc) / max(1, H.number_of_nodes())
        
        # --- FIX: evaluate on the SAME baseline pairs each time ---
        H_eval = H.subgraph(base_nodes).copy()
        dk = pair_distances_weighted(H_eval, pairs, weight=weight)

        # reachable among baseline-reachable pairs
        post_mask = base_mask & np.isfinite(dk)
        den = int(np.sum(base_mask))          # baseline-reachable pairs (denominator)
        num = int(np.sum(post_mask))          # still-reachable after removals (numerator)
        reach_frac_pairs = float(num / den) if den > 0 else np.nan

        # penalize newly-unreachable baseline pairs so the average stays comparable across k
        penalty = float(np.nanpercentile(d0[base_mask], 95) * 10) if den > 0 else np.nan
        dk_pen = dk.copy()
        dk_pen[~np.isfinite(dk_pen)] = penalty

        asp_penalized = float(np.nanmean(dk_pen[base_mask])) if den > 0 else np.nan


        # average path length over reachable baseline pairs (interpretable)
        asp = float(np.nanmean(dk[post_mask])) if num > 0 else np.nan

        # optional: inflation vs baseline (only where both finite)
        infl = (dk[post_mask] / d0[post_mask]) if num > 0 else np.array([])
        median_infl = float(np.nanmedian(infl)) if infl.size else np.nan
        p90_inflation = float(np.nanpercentile(infl, 90)) if infl.size else np.nan



        rows.append({
            "strategy": label,
            "k_removed": int(k),
            "edges_removed_actual": int(len(rm)),
            "nodes": int(H.number_of_nodes()),
            "edges": int(H.number_of_edges()),
            "lwcc_nodes": int(len(nodes_lwcc)),
            "lwcc_frac": float(frac_lwcc),
            "avg_shortest_path_w_cond_reachable": float(asp) if asp is not None else np.nan,
            "avg_shortest_path_w_penalized": float(asp_penalized),
            "reach_frac_pairs": float(reach_frac_pairs),
            "median_inflation": float(median_infl),
            "p90_inflation": float(p90_inflation),
            "n_pairs_sampled": int(n_pairs_sampled),
            "n_pairs_baseline": int(den),
            "n_pairs_post": int(num),
            
        })

    return pd.DataFrame(rows)
