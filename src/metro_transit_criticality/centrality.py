"""Centrality + edge ranking helpers."""

from __future__ import annotations

import random
import numpy as np
import pandas as pd
import networkx as nx

def edge_betweenness_scores(
    G: nx.DiGraph,
    *,
    weight: str | None,
    k: int | None,
    seed: int,
    normalized: bool = True,
) -> dict[tuple[str, str], float]:
    """Edge betweenness scores keyed by (u, v) as strings.

    Why this wrapper exists:
    - NetworkX 2.8.x + Python 3.11 has a known incompatibility when `k` is used
      because it calls `random.sample(G.nodes(), k)` and NodeView isn't a Sequence.
    - This function replicates the small sampling part of NetworkX's implementation
      but samples from `list(G.nodes())`.
    """
    import random
    from networkx.algorithms.centrality import betweenness as _btw

    k_eff = None if k is None else min(int(k), int(G.number_of_nodes()))
    rng = random.Random(int(seed))

    betweenness = dict.fromkeys(G, 0.0)
    betweenness.update(dict.fromkeys(G.edges(), 0.0))

    if k_eff is None:
        nodes = list(G)
    else:
        nodes = rng.sample(list(G.nodes()), k_eff)

    for s in nodes:
        if weight is None:
            S, P, sigma, _ = _btw._single_source_shortest_path_basic(G, s)
        else:
            S, P, sigma, _ = _btw._single_source_dijkstra_path_basic(G, s, weight)
        betweenness = _btw._accumulate_edges(betweenness, S, P, sigma, s)

    for n in G:
        del betweenness[n]

    betweenness = _btw._rescale_e(
        betweenness, len(G), normalized=normalized, directed=G.is_directed()
    )
    if G.is_multigraph():
        betweenness = _btw._add_edge_keys(G, betweenness, weight=weight)

    return {(str(u), str(v)): float(s) for (u, v), s in betweenness.items()}


def edge_betweenness_approx(
    G: nx.DiGraph,
    *,
    weight: str | None = "w_gen",
    k: int = 800,
    seed: int = 7,
) -> dict[tuple[str, str], float]:
    """Approximate edge betweenness using node sampling (NetworkX Brandes sampling)."""
    return edge_betweenness_scores(G, weight=weight, k=k, seed=seed, normalized=True)

def edge_scores_to_df(edge_score: dict[tuple[str,str], float],
                      *,
                      scenario: str,
                      stops_df: pd.DataFrame) -> pd.DataFrame:
    s = stops_df.copy()
    s["stop_id"] = s["stop_id"].astype(str)
    s["stop_lat"] = pd.to_numeric(s["stop_lat"], errors="coerce")
    s["stop_lon"] = pd.to_numeric(s["stop_lon"], errors="coerce")

    st = s.set_index("stop_id")[["stop_name","stop_lat","stop_lon"]]

    rows = []
    for (u, v), score in edge_score.items():
        # only keep edges whose endpoints exist in stops (avoids missing joins)
        if u not in st.index or v not in st.index:
            continue
        rows.append({
            "scenario": scenario,
            "u": u,
            "v": v,
            "edge_betweenness": score,
            "u_name": st.loc[u, "stop_name"],
            "v_name": st.loc[v, "stop_name"],
            "u_lat": float(st.loc[u, "stop_lat"]),
            "u_lon": float(st.loc[u, "stop_lon"]),
            "v_lat": float(st.loc[v, "stop_lat"]),
            "v_lon": float(st.loc[v, "stop_lon"]),
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("edge_betweenness", ascending=False).reset_index(drop=True)
    return out

def targeted_rank_from_eb(G: nx.DiGraph, eb_dict: dict[tuple[str, str], float]) -> list[tuple[str, str]]:
    items = sorted(eb_dict.items(), key=lambda kv: kv[1], reverse=True)
    rank = []
    for (u, v), _ in items:
        u, v = str(u), str(v)
        if G.has_edge(u, v):
            rank.append((u, v))
    return rank

def targeted_rank_from_scores(G: nx.DiGraph, score_dict: dict[tuple[str, str], float]) -> list[tuple[str, str]]:
    """
    score_dict is keyed by (u,v) with float score.
    Returns edges sorted by score DESC, filtered to edges that exist in G.
    """
    items = sorted(score_dict.items(), key=lambda kv: kv[1], reverse=True)
    rank = []
    for (u, v), _score in items:
        u, v = str(u), str(v)
        if G.has_edge(u, v):
            rank.append((u, v))
    return rank

def adaptive_edge_rank(
    G: nx.DiGraph,
    *,
    weight,               # e.g. "w_gen" or None
    k_total: int,
    betw_k: int = 800,    # approximation parameter (same idea as your sims)
    seed: int = 7,
    recompute_every: int = 1,
):
    """
    Build an adaptive removal order by repeatedly recomputing edge betweenness and removing top edges.
    recompute_every=1 approximates "recompute after each removal" (slowest, most faithful).
    Larger recompute_every is faster but becomes a batched approximation.
    """
    H = G.copy()
    rank = []

    # Guard against tiny graphs
    if H.number_of_edges() == 0:
        return rank

    while len(rank) < k_total and H.number_of_edges() > 0:
        eb = nx.edge_betweenness_centrality(H, k=betw_k, weight=weight, seed=seed, normalized=True)
        items = sorted(eb.items(), key=lambda kv: kv[1], reverse=True)
        if not items:
            break

        take = min(recompute_every, len(items), k_total - len(rank))
        for (u, v), _ in items[:take]:
            u, v = str(u), str(v)
            if H.has_edge(u, v):
                rank.append((u, v))
                H.remove_edge(u, v)

            if len(rank) >= k_total or H.number_of_edges() == 0:
                break

    return rank

def adaptive_targeted_rank(
    G: nx.DiGraph,
    *,
    weight: str | None,
    k_total: int,
    step: int,
    eb_k: int,
    seed: int,
) -> list[tuple[str, str]]:
    """
    Adaptive targeted attack:
      - recompute edge betweenness on the current graph
      - remove top 'step' edges
      - repeat until you have k_total edges in the rank (or graph runs out)

    Returns an ordered list of edges (u,v) representing the exact removal sequence.
    """
    H = G.copy()
    rank: list[tuple[str, str]] = []

    while len(rank) < k_total and H.number_of_edges() > 0:
        # recompute (approx) betweenness on the current graph
        scores = edge_betweenness_scores(H, weight=weight, k=eb_k, seed=seed, normalized=True)

        # sort edges by score DESC
        items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

        # choose next batch (avoid removing more than needed)
        remaining = k_total - len(rank)
        batch_edges = [(u, v) for (u, v), _s in items[: min(step, remaining)]]

        # remove from H (they should exist; but guard anyway)
        batch_edges = [(u, v) for (u, v) in batch_edges if H.has_edge(u, v)]
        if not batch_edges:
            break

        H.remove_edges_from(batch_edges)
        rank.extend([(str(u), str(v)) for (u, v) in batch_edges])

    return rank

def make_random_edge_rank(G: nx.DiGraph, seed: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    edges = list(G.edges())
    rng.shuffle(edges)
    return [(str(u), str(v)) for (u, v) in edges]
