"""Build graph objects + edge tables from GTFS-derived inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx

from .gtfs import parse_gtfs_time_to_sec

def build_directed_graph_with_freq_and_time(
    stop_times: pd.DataFrame,
    trip_ids: set[str],
) -> nx.DiGraph:
    """
    Directed graph from consecutive stop pairs.
    Edge attributes:
      - freq: number of distinct trips using the edge
      - time_med: median (to_arrival - from_departure) in seconds, when available
    """
    st = stop_times[stop_times["trip_id"].astype(str).isin(trip_ids)].copy()
    st["trip_id"] = st["trip_id"].astype(str)
    st["stop_id"] = st["stop_id"].astype(str)
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
    st = st.dropna(subset=["trip_id","stop_id","stop_sequence"]).sort_values(["trip_id","stop_sequence"])

    st["next_stop_id"] = st.groupby("trip_id")["stop_id"].shift(-1)
    st["dep_sec"] = st["departure_time"].apply(parse_gtfs_time_to_sec) if "departure_time" in st.columns else np.nan
    st["next_arr_sec"] = st.groupby("trip_id")["arrival_time"].shift(-1).apply(parse_gtfs_time_to_sec) if "arrival_time" in st.columns else np.nan

    edges = st.dropna(subset=["next_stop_id"])[["trip_id","stop_id","next_stop_id","dep_sec","next_arr_sec"]].copy()
    edges = edges[edges["stop_id"] != edges["next_stop_id"]]

    edges["edge_time_sec"] = edges["next_arr_sec"] - edges["dep_sec"]
    edges.loc[(~np.isfinite(edges["edge_time_sec"])) | (edges["edge_time_sec"] < 0), "edge_time_sec"] = np.nan

    # de-dup within trip so freq is "trips using edge" not "stop occurrences"
    edges = edges.drop_duplicates(["trip_id","stop_id","next_stop_id"])

    agg = (
        edges.groupby(["stop_id","next_stop_id"], as_index=False)
             .agg(
                 freq=("trip_id","nunique"),
                 time_med=("edge_time_sec", lambda s: float(np.nanmedian(s)) if np.isfinite(np.nanmedian(s)) else np.nan),
             )
    )

    G = nx.DiGraph()
    for r in agg.itertuples(index=False):
        G.add_edge(r.stop_id, r.next_stop_id, freq=int(r.freq), time_med=r.time_med)
    return G

def fill_missing_edge_time(G: nx.DiGraph,
                           time_map: dict[tuple[str,str], float],
                           *,
                           dest_attr: str = "time_med") -> int:
    filled = 0
    for u, v, d in G.edges(data=True):
        if dest_attr in d:
            try:
                if np.isfinite(float(d[dest_attr])) and float(d[dest_attr]) > 0:
                    continue
            except Exception:
                pass
        t = time_map.get((str(u), str(v)))
        if t is None or not np.isfinite(t) or t <= 0:
            continue
        d[dest_attr] = float(t)
        filled += 1
    return filled

def make_directed_edges(edges_df: pd.DataFrame) -> pd.DataFrame:
    df = edges_df.copy()
    df["from_stop_id"] = df["from_stop_id"].astype(str)
    df["to_stop_id"]   = df["to_stop_id"].astype(str)

    def pick_method(methods: pd.Series) -> str:
        m = set(methods.dropna().astype(str))
        for k in ("observed", "distance/speed", "global_median"):
            if k in m: return k
        return next(iter(m), "unknown")

    return (
        df.groupby(["from_stop_id", "to_stop_id"], as_index=False)
          .agg(
              directed_frequency=("edge_frequency", "sum"),
              directed_time_cost=("edge_cost_time_sec", "median"),
              impute_method=("travel_time_impute_method", pick_method),
          )
    )

def make_undirected_edges(edges_df: pd.DataFrame) -> pd.DataFrame:
    df = edges_df.copy()
    df["from_stop_id"] = df["from_stop_id"].astype(str)
    df["to_stop_id"]   = df["to_stop_id"].astype(str)
    df["u"] = df[["from_stop_id", "to_stop_id"]].min(axis=1)
    df["w"] = df[["from_stop_id", "to_stop_id"]].max(axis=1)

    def pick_method(methods: pd.Series) -> str:
        m = set(methods.dropna().astype(str))
        for k in ("observed", "distance/speed", "global_median"):
            if k in m: return k
        return next(iter(m), "unknown")

    # 1) aggregate frequency + method at undirected level
    undir_freq = (
        df.groupby(["u","w"], as_index=False)
        .agg(
            undirected_frequency=("edge_frequency", "sum"),
            impute_method=("travel_time_impute_method", pick_method),
        )
    )

    # 2) compute directed median times first
    directed = (
        df.groupby(["from_stop_id","to_stop_id"], as_index=False)
        .agg(directed_time=("edge_cost_time_sec", "median"))
    )
    directed["from_stop_id"] = directed["from_stop_id"].astype(str)
    directed["to_stop_id"]   = directed["to_stop_id"].astype(str)

    # 3) map each directed row to its undirected key (u,w)
    directed["u"] = directed[["from_stop_id","to_stop_id"]].min(axis=1)
    directed["w"] = directed[["from_stop_id","to_stop_id"]].max(axis=1)

    # 4) collapse the (up to 2) directed times into one undirected time via median-of-two
    undir_time = (
        directed.groupby(["u","w"], as_index=False)
                .agg(undirected_time_cost=("directed_time", "median"))
    )

    # 5) final undirected table
    return undir_freq.merge(undir_time, on=["u","w"], how="left")

def make_node_coords(stops_df: pd.DataFrame):
    s = stops_df.copy()
    s["stop_id"] = s["stop_id"].astype(str)
    s["stop_lat"] = pd.to_numeric(s["stop_lat"], errors="coerce")
    s["stop_lon"] = pd.to_numeric(s["stop_lon"], errors="coerce")
    s = s.dropna(subset=["stop_lat", "stop_lon"])
    node_lat = dict(zip(s["stop_id"], s["stop_lat"].astype(float)))
    node_lon = dict(zip(s["stop_id"], s["stop_lon"].astype(float)))
    return node_lat, node_lon

def edges_skeleton_df_from_graph(G: nx.DiGraph) -> pd.DataFrame:
    """Convert a directed graph with attrs `freq` and `time_med` into the canonical edges_skeleton_df.

    Output columns match the notebooks:
      from_stop_id, to_stop_id, edge_frequency, edge_cost_time_sec, travel_time_impute_method
    """
    rows = []
    # global fallback (5 minutes) if times are missing
    times = []
    for _, _, d in G.edges(data=True):
        t = d.get("time_med", np.nan)
        try:
            t = float(t)
        except Exception:
            t = np.nan
        if np.isfinite(t) and t > 0:
            times.append(t)
    global_med = float(np.nanmedian(times)) if len(times) else 300.0

    for u, v, d in G.edges(data=True):
        f = int(d.get("freq", 0) or 0)
        t = d.get("time_med", np.nan)
        try:
            t = float(t)
        except Exception:
            t = np.nan
        if np.isfinite(t) and t > 0:
            method = "observed"
            t_out = t
        else:
            method = "global_median"
            t_out = global_med
        rows.append((str(u), str(v), f, float(t_out), method))

    return pd.DataFrame(
        rows,
        columns=["from_stop_id","to_stop_id","edge_frequency","edge_cost_time_sec","travel_time_impute_method"],
    )
