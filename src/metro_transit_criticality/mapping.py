"""Folium map rendering + shape-based routing helpers."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import networkx as nx
import folium
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from .config import Cfg
from .graph_build import make_node_coords
from .graph_build import make_directed_edges, make_undirected_edges
from .simulate import lwcc_nodes_directed

from .centrality import (
    make_random_edge_rank,
    targeted_rank_from_eb,
    adaptive_edge_rank
)

def undirected_key(a: str, b: str):
    a, b = str(a), str(b)
    return (a, b) if a <= b else (b, a)

def select_all_edges(undir: pd.DataFrame) -> set[tuple[str, str]]:
    """Return ALL undirected edges present in the undir table."""
    return {(str(r.u), str(r.w)) for r in undir.itertuples(index=False)}

def select_frequency_edges(undir: pd.DataFrame, cfg: Cfg) -> set[tuple[str,str]]:
    s = undir.sort_values("undirected_frequency", ascending=False).copy()
    s = s[s["undirected_frequency"] >= cfg.min_undir_freq].copy()
    if s.empty:
        return set()

    mass = float(s["undirected_frequency"].sum())
    s["cum_share"] = s["undirected_frequency"].cumsum() / mass
    sel = s[s["cum_share"] <= cfg.edge_cum_freq_share].copy()
    if sel.empty:
        sel = s.head(min(cfg.max_freq_edges, len(s))).copy()
    if len(sel) > cfg.max_freq_edges:
        sel = sel.head(cfg.max_freq_edges).copy()

    return {(str(r.u), str(r.w)) for r in sel.itertuples(index=False)}

def filter_components_by_mass(edges_u: set[tuple[str,str]],
                              freq_map: dict[tuple[str,str], int],
                              *,
                              min_component_mass: int) -> set[tuple[str,str]]:
    """
    Keep components whose total edge-frequency mass >= min_component_mass.
    Much safer than min node count for preserving termini/suburbs.
    """
    if not edges_u:
        return edges_u

    G = nx.Graph()
    G.add_edges_from(edges_u)

    kept_edges = set()
    for comp_nodes in nx.connected_components(G):
        comp_nodes = set(comp_nodes)
        comp_edges = {(a,b) for (a,b) in edges_u if a in comp_nodes and b in comp_nodes}
        mass = sum(int(freq_map.get((a,b), 1)) for (a,b) in comp_edges)
        if mass >= min_component_mass:
            kept_edges |= comp_edges

    return kept_edges

def choose_component_connectors(undir: pd.DataFrame, freq_edges_u: set[tuple[str,str]], cfg: Cfg) -> set[tuple[str,str]]:
    if not cfg.add_time_connectors or not freq_edges_u:
        return set()

    G = nx.Graph()
    G.add_edges_from(freq_edges_u)
    comps = [set(c) for c in nx.connected_components(G)]  # keep ALL components
    if len(comps) <= 1:
        return set()


    node_to_comp = {n:i for i,c in enumerate(comps) for n in c}

    cand = []
    for r in undir.itertuples(index=False):
        a, b = str(r.u), str(r.w)
        ca, cb = node_to_comp.get(a), node_to_comp.get(b)
        if ca is None or cb is None or ca == cb:
            continue
        cand.append((a, b, float(r.undirected_time_cost)))

    # Kruskal over components
    parent = list(range(len(comps)))
    rank = [0]*len(comps)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x,y):
        rx, ry = find(x), find(y)
        if rx == ry: return False
        if rank[rx] < rank[ry]: parent[rx] = ry
        elif rank[rx] > rank[ry]: parent[ry] = rx
        else: parent[ry] = rx; rank[rx]+=1
        return True

    cand.sort(key=lambda t: t[2])
    out = set()
    for a,b,_ in cand:
        if union(node_to_comp[a], node_to_comp[b]):
            out.add(undirected_key(a,b))
            if len(out) == len(comps)-1:
                break
    return out

class ShapeRouter:
    """
    Build an undirected edge -> representative shape segment router using GTFS shape_dist_traveled.
    coords(u,w) returns polyline coords (lat,lon) along shape when possible; otherwise straight fallback.
    """

    def __init__(
        self,
        node_lat: dict[str, float],
        node_lon: dict[str, float],
        edge_to_shape: dict[tuple[str, str], str],
        edge_to_dists: dict[tuple[str, str], tuple[float, float]],
        shape_pts: dict[str, np.ndarray],
        *,
        fallback_to_straight: bool = True,
        anchor_to_stops: bool = True,
        topk_nearest: int = 10,
        max_seg_points: int = 180,
        dist_pad: float = 5.0,
        max_len_mult: float = 8.0,
        max_len_add: float = 250.0,
        min_len_mult: float = 0.15,
    ):
        self.node_lat = node_lat
        self.node_lon = node_lon
        self.edge_to_shape = edge_to_shape
        self.edge_to_dists = edge_to_dists
        self.shape_pts = shape_pts

        self.fallback_to_straight = fallback_to_straight
        self.anchor_to_stops = anchor_to_stops
        self.topk_nearest = topk_nearest
        self.max_seg_points = max_seg_points
        self.dist_pad = dist_pad

        self.max_len_mult = max_len_mult
        self.max_len_add = max_len_add
        self.min_len_mult = min_len_mult

    @staticmethod
    def haversine_m(lat1, lon1, lat2, lon2):
        R = 6371000.0
        phi1 = np.radians(lat1); phi2 = np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlmb = np.radians(lon2 - lon1)
        a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlmb/2)**2
        return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1-a))

    def _straight(self, u: str, w: str):
        return [(self.node_lat[u], self.node_lon[u]), (self.node_lat[w], self.node_lon[w])]

    @classmethod
    def from_gtfs(
        cls,
        calendar: pd.DataFrame,
        trips: pd.DataFrame,
        stop_times: pd.DataFrame,
        shapes: pd.DataFrame,
        all_edges: set[tuple[str, str]],
        node_lat: dict[str, float],
        node_lon: dict[str, float],
        *,
        weekday_only: bool = True,
        shape_point_stride: int = 1,
        verbose: bool = True,
        **kwargs,
    ):
        required_shapes = {"shape_id", "shape_pt_lat", "shape_pt_lon", "shape_dist_traveled"}
        required_trips  = {"trip_id", "service_id", "shape_id"}
        required_st     = {"trip_id", "stop_id", "stop_sequence", "shape_dist_traveled"}

        if not required_trips.issubset(trips.columns):
            raise ValueError(f"trips missing columns: {required_trips - set(trips.columns)}")
        if not required_st.issubset(stop_times.columns):
            raise ValueError(f"stop_times missing columns: {required_st - set(stop_times.columns)}")
        if not required_shapes.issubset(shapes.columns):
            raise ValueError(f"shapes missing columns: {required_shapes - set(shapes.columns)}")

        # weekday service_ids
        cal = calendar.copy()
        day_cols = ["monday","tuesday","wednesday","thursday","friday","saturday","sunday"]
        for c in day_cols:
            cal[c] = pd.to_numeric(cal[c], errors="coerce").fillna(0).astype(int)

        if weekday_only:
            weekday_mask = (
                (cal["monday"]==1)&(cal["tuesday"]==1)&(cal["wednesday"]==1)&
                (cal["thursday"]==1)&(cal["friday"]==1)&(cal["saturday"]==0)&(cal["sunday"]==0)
            )
            service_ids = set(cal.loc[weekday_mask, "service_id"].astype(str))
        else:
            service_ids = set(cal["service_id"].astype(str))

        wk_trips = trips.copy()
        wk_trips["trip_id"] = wk_trips["trip_id"].astype(str)
        wk_trips["service_id"] = wk_trips["service_id"].astype(str)
        wk_trips["shape_id"] = wk_trips["shape_id"].astype(str)

        wk_trips = wk_trips[wk_trips["service_id"].isin(service_ids)].copy()
        wk_trip_shape = wk_trips[["trip_id","shape_id"]].dropna().drop_duplicates()
        wk_trip_ids = set(wk_trip_shape["trip_id"])

        # stop_times occurrences (with distances)
        st2 = stop_times[stop_times["trip_id"].astype(str).isin(wk_trip_ids)].copy()
        st2["trip_id"] = st2["trip_id"].astype(str)
        st2["stop_id"] = st2["stop_id"].astype(str)
        st2["stop_sequence"] = pd.to_numeric(st2["stop_sequence"], errors="coerce")
        st2["shape_dist_traveled"] = pd.to_numeric(st2["shape_dist_traveled"], errors="coerce")

        st2 = (
            st2.dropna(subset=["trip_id","stop_id","stop_sequence","shape_dist_traveled"])
               .sort_values(["trip_id","stop_sequence"])
        )
        st2["to_stop_id"] = st2.groupby("trip_id")["stop_id"].shift(-1)
        st2["to_shape_dist"] = st2.groupby("trip_id")["shape_dist_traveled"].shift(-1)

        occ = st2.loc[
            st2["to_stop_id"].notna(),
            ["trip_id","stop_id","to_stop_id","shape_dist_traveled","to_shape_dist"]
        ].rename(columns={"stop_id":"from_stop_id", "shape_dist_traveled":"from_shape_dist"}).copy()

        occ = occ[occ["from_stop_id"] != occ["to_stop_id"]].copy()
        occ = occ.merge(wk_trip_shape, on="trip_id", how="left").dropna(subset=["shape_id"]).copy()

        occ["u"] = occ[["from_stop_id","to_stop_id"]].min(axis=1)
        occ["w"] = occ[["from_stop_id","to_stop_id"]].max(axis=1)

        edge_index = pd.MultiIndex.from_tuples(list(all_edges), names=["u","w"])
        occ_index = pd.MultiIndex.from_frame(occ[["u","w"]])
        occ = occ.loc[occ_index.isin(edge_index)].copy()

        if occ.empty:
            if verbose:
                print("ShapeRouter: no matching stop_times occurrences for provided edges; routing will be empty.")
            return cls(node_lat, node_lon, {}, {}, {}, **kwargs)

        edge_shape = (
            occ.groupby(["u","w","shape_id"])
               .agg(
                   n=("trip_id","size"),
                   d_lo=("from_shape_dist", lambda s: float(np.nanmedian(s))),
                   d_hi=("to_shape_dist",   lambda s: float(np.nanmedian(s))),
               )
               .reset_index()
               .sort_values(["u","w","n"], ascending=[True, True, False])
               .drop_duplicates(["u","w"])
        )

        edge_to_shape = {(str(r.u), str(r.w)): str(r.shape_id) for r in edge_shape.itertuples(index=False)}

        dist_pad = kwargs.get("dist_pad", 5.0)
        edge_to_dists = {}
        for r in edge_shape.itertuples(index=False):
            lo = float(min(r.d_lo, r.d_hi))
            hi = float(max(r.d_lo, r.d_hi))
            edge_to_dists[(str(r.u), str(r.w))] = (max(0.0, lo - dist_pad), hi + dist_pad)

        # cache shapes
        shp = shapes.copy()
        shp["shape_id"] = shp["shape_id"].astype(str)
        shp["shape_dist_traveled"] = pd.to_numeric(shp["shape_dist_traveled"], errors="coerce")
        shp["shape_pt_lat"] = pd.to_numeric(shp["shape_pt_lat"], errors="coerce")
        shp["shape_pt_lon"] = pd.to_numeric(shp["shape_pt_lon"], errors="coerce")
        shp = shp.dropna(subset=["shape_id","shape_dist_traveled","shape_pt_lat","shape_pt_lon"]).copy()

        used_shape_ids = set(edge_to_shape.values())
        shp = shp[shp["shape_id"].isin(used_shape_ids)].copy()

        shape_pts = {}
        for sid, g in shp.groupby("shape_id"):
            g = g.sort_values("shape_dist_traveled")
            if shape_point_stride and shape_point_stride > 1:
                g = g.iloc[::shape_point_stride]
            shape_pts[sid] = g[["shape_pt_lat","shape_pt_lon","shape_dist_traveled"]].to_numpy(dtype=float)

        if verbose:
            print(
                "ShapeRouter built ✅ | "
                f"edges routable: {len(edge_to_shape):,}/{len(all_edges):,} "
                f"({len(edge_to_shape)/max(1,len(all_edges)):.1%}) | "
                f"unique shapes cached: {len(shape_pts):,}"
            )

        return cls(node_lat, node_lon, edge_to_shape, edge_to_dists, shape_pts, **kwargs)

    def coords(self, u: str, w: str):
        u, w = undirected_key(str(u), str(w))

        sid = self.edge_to_shape.get((u, w))
        if sid is None:
            return self._straight(u, w) if self.fallback_to_straight else None

        pts = self.shape_pts.get(sid)
        if pts is None or len(pts) < 2:
            return self._straight(u, w) if self.fallback_to_straight else None

        latA, lonA = self.node_lat[u], self.node_lon[u]
        latB, lonB = self.node_lat[w], self.node_lon[w]

        d_geo = float(self.haversine_m(latA, lonA, latB, lonB))
        if not np.isfinite(d_geo) or d_geo <= 0:
            d_geo = 1.0

        # Restrict to window along shape_dist_traveled when available
        window = self.edge_to_dists.get((u, w))
        if window is not None:
            lo, hi = window
            mask = (pts[:, 2] >= lo) & (pts[:, 2] <= hi)
            cand_idx = np.where(mask)[0]
            if len(cand_idx) < 5:
                cand_idx = np.arange(len(pts))
        else:
            cand_idx = np.arange(len(pts))

        cand_pts = pts[cand_idx]
        dA2 = (cand_pts[:, 0] - latA) ** 2 + (cand_pts[:, 1] - lonA) ** 2
        dB2 = (cand_pts[:, 0] - latB) ** 2 + (cand_pts[:, 1] - lonB) ** 2

        k = min(self.topk_nearest, len(cand_idx))
        idxA_local = np.argpartition(dA2, k - 1)[:k]
        idxB_local = np.argpartition(dB2, k - 1)[:k]

        idxA = cand_idx[idxA_local]
        idxB = cand_idx[idxB_local]

        max_len = self.max_len_mult * d_geo + self.max_len_add
        min_len = self.min_len_mult * d_geo

        best = None
        best_score = None

        for i in idxA:
            for j in idxB:
                if i == j:
                    continue
                di = pts[i, 2]; dj = pts[j, 2]
                if not (np.isfinite(di) and np.isfinite(dj)):
                    continue
                seg_len = float(abs(dj - di))
                if seg_len > max_len or seg_len < min_len:
                    continue

                end_pen = (np.sqrt((pts[i,0]-latA)**2 + (pts[i,1]-lonA)**2) +
                           np.sqrt((pts[j,0]-latB)**2 + (pts[j,1]-lonB)**2)) * 111000.0
                score = end_pen + 0.10 * seg_len

                if best_score is None or score < best_score:
                    best_score = score
                    best = (i, j)

        if best is None:
            for i in idxA:
                for j in idxB:
                    if i == j:
                        continue
                    di = pts[i, 2]; dj = pts[j, 2]
                    if not (np.isfinite(di) and np.isfinite(dj)):
                        continue
                    seg_len = float(abs(dj - di))
                    end_pen = (np.sqrt((pts[i,0]-latA)**2 + (pts[i,1]-lonA)**2) +
                               np.sqrt((pts[j,0]-latB)**2 + (pts[j,1]-lonB)**2)) * 111000.0
                    score = end_pen + 0.02 * seg_len

                    if best_score is None or score < best_score:
                        best_score = score
                        best = (i, j)

        if best is None:
            return self._straight(u, w) if self.fallback_to_straight else None

        i, j = best
        lo, hi = (i, j) if i <= j else (j, i)
        seg = pts[lo:hi + 1, :2]

        if len(seg) < 2:
            return self._straight(u, w) if self.fallback_to_straight else None

        if len(seg) > self.max_seg_points:
            step = int(np.ceil(len(seg) / self.max_seg_points))
            seg = seg[::step]
            if len(seg) < 2:
                return self._straight(u, w) if self.fallback_to_straight else None

        coords = [tuple(x) for x in seg]
        if i > j:
            coords = coords[::-1]

        if self.anchor_to_stops:
            coords[0] = (latA, lonA)
            coords[-1] = (latB, lonB)

        return coords

def build_master_time_map(edges_skeleton_df: pd.DataFrame,
                          time_col: str = "edge_cost_time_sec") -> dict[tuple[str,str], float]:
    tmp = edges_skeleton_df[["from_stop_id", "to_stop_id", time_col]].copy()
    tmp["from_stop_id"] = tmp["from_stop_id"].astype(str)
    tmp["to_stop_id"]   = tmp["to_stop_id"].astype(str)
    tmp[time_col] = pd.to_numeric(tmp[time_col], errors="coerce")
    tmp = tmp.dropna(subset=[time_col])
    # median is usually safer than min here
    return (
        tmp.groupby(["from_stop_id","to_stop_id"])[time_col]
           .median()
           .astype(float)
           .to_dict()
    )

def build_shape_router_for_graph(
    G: nx.DiGraph,
    *,
    calendar: pd.DataFrame,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    shapes: pd.DataFrame,
    stops_df: pd.DataFrame,
    weekday_only: bool = False,   # IMPORTANT: False so weekend edges can route too
    **router_kwargs,
):
    node_lat, node_lon = make_node_coords(stops_df)

    # ShapeRouter expects UNDIRECTED edges keyed (min,max)
    all_edges_undir = {undirected_key(u, v) for (u, v) in G.edges() if u in node_lat and v in node_lat}

    router = ShapeRouter.from_gtfs(
        calendar=calendar,
        trips=trips,
        stop_times=stop_times,
        shapes=shapes,
        all_edges=all_edges_undir,
        node_lat=node_lat,
        node_lon=node_lon,
        weekday_only=weekday_only,
        verbose=False,
        **router_kwargs,
    )
    return router, node_lat, node_lon

def render_map(all_edges: set[tuple[str,str]],
               freq_edges: set[tuple[str,str]],
               connector_edges: set[tuple[str,str]],
               node_lat: dict[str,float],
               node_lon: dict[str,float],
               freq_map: dict[tuple[str,str],int],
               time_map: dict[tuple[str,str],float],
               cfg: Cfg,
               router: ShapeRouter | None = None) -> folium.Map:

    import numpy as np
    import folium
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    # Only use nodes that we actually have coords for
    sk_nodes = {n for e in all_edges for n in e if n in node_lat and n in node_lon}
    if not sk_nodes:
        raise RuntimeError("No skeleton nodes with valid coordinates. Check stops lat/lon parsing.")

    center = [float(np.mean([node_lat[n] for n in sk_nodes])),
              float(np.mean([node_lon[n] for n in sk_nodes]))]

    m = folium.Map(location=center, zoom_start=11, tiles=cfg.tiles)
    fg = folium.FeatureGroup(name="Edge skeleton", show=True)

    # ----- helpers -----
    def straight(u,w):
        return [(node_lat[u], node_lon[u]), (node_lat[w], node_lon[w])]

    def coords(u,w):
        return straight(u,w) if router is None else router.coords(u,w)

    # ----- frequency stats -----
    vals = np.array([float(freq_map.get(e, 1)) for e in all_edges], dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        vals = np.array([1.0])

    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    vmin_for_log = max(vmin, 1.0)
    vmax_for_log = max(vmax, vmin_for_log + 1e-9)

    # width (keep your scheme)
    def weight(f, w_min=1.0, w_max=6.0):
        a = np.log10(vmin_for_log); b = np.log10(vmax_for_log); x = np.log10(max(float(f), 1.0))
        if b <= a:
            return (w_min + w_max) / 2
        t = (x - a) / (b - a)
        return float(w_min + t * (w_max - w_min))

    # ----- Tableau-blue sequential colormap -----
    # Tableau Blue = #4E79A7. Build a smooth light->blue->navy ramp.
    tableau_blue_ramp = [
        "#F3F6FB",  # very light blue-gray
        "#DCE6F2",
        "#B7CAE1",
        "#7FA6CC",
        "#4E79A7",  # Tableau Blue
        "#365D86",
        "#2F4B6C",  # your NAVY
        "#1F2D3D",  # deep navy
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("tableau_blue_seq", tableau_blue_ramp, N=256)
    norm = mcolors.LogNorm(vmin=vmin_for_log, vmax=vmax_for_log)

    def edge_color(f):
        rgba = cmap(norm(max(float(f), 1.0)))
        return mcolors.to_hex(rgba, keep_alpha=False)

    # ----- draw solid edges -----
    for (u,w) in freq_edges:
        if u not in node_lat or w not in node_lat:
            continue
        f  = int(freq_map.get((u,w), 1))
        tc = float(time_map.get((u,w), np.nan))
        folium.PolyLine(
            locations=coords(u,w),
            color=edge_color(f),
            weight=weight(f),
            opacity=cfg.edge_opacity,
            tooltip=f"u={u} | w={w} | freq={f} | time_cost={tc:.1f}s"
        ).add_to(fg)

    # ----- draw connectors (dashed) -----
    for (u,w) in connector_edges:
        if u not in node_lat or w not in node_lat:
            continue
        f  = int(freq_map.get((u,w), 1))
        tc = float(time_map.get((u,w), np.nan))
        base_w = weight(f, 0.9, 4.0)
        folium.PolyLine(
            locations=coords(u,w),
            color=edge_color(f),
            weight=max(cfg.connector_min_weight, base_w*cfg.connector_weight_mult),
            opacity=cfg.connector_opacity,
            dash_array=cfg.connector_dash,
            tooltip=f"[connector] u={u} | w={w} | freq={f} | time_cost={tc:.1f}s"
        ).add_to(fg)

    fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    # Fit bounds over all plotted skeleton nodes
    lat_list = [node_lat[n] for n in sk_nodes]
    lon_list = [node_lon[n] for n in sk_nodes]
    m.fit_bounds([[min(lat_list), min(lon_list)], [max(lat_list), max(lon_list)]])

    # ----- interpretable legend bins (raw units) -----
    q = np.quantile(vals, [0, .2, .4, .6, .8, 1.0])
    q = np.unique(np.round(q).astype(int))
    if len(q) < 6:
        # fallback: spaced bins if quantiles collapse
        q = np.unique(np.round(np.linspace(vmin, vmax, 6)).astype(int))
    q[0] = max(1, int(q[0]))  # keep >=1

    labels = []
    swatches = []
    for i in range(len(q) - 1):
        lo, hi = int(q[i]), int(q[i + 1])
        if i == len(q) - 2:
            lab = f"{lo}–{hi}"
        else:
            lab = f"{lo}–{hi}"
        mid = max(1, int(round((lo + hi) / 2)))
        labels.append(lab)
        swatches.append(edge_color(mid))

    # Ensure exactly 5 entries (pad if needed)
    while len(labels) < 5:
        labels.append("")
        swatches.append("#FFFFFF")
    labels = labels[:5]
    swatches = swatches[:5]

    legend_swatches = "".join(
        f"""
        <div style="display:flex; align-items:center; margin:2px 0;">
        <span style="display:inline-block;width:18px;height:4px;background:{swatches[i]};margin-right:8px;"></span>
        <span>{labels[i]}</span>
        </div>
        """ for i in range(5)
    )

    legend_html = f"""
    <div style="
    position: fixed;
    bottom: 30px; right: 30px; z-index:9999;
    background: rgba(255,255,255,0.92);
    padding: 10px 12px; border-radius: 10px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.2);
    font-size: 12px; color:#222;
    ">
    <div style="font-weight:700; margin-bottom:6px;">Edge frequency</div>
    <div style="margin-bottom:6px; color:#555; font-size:11px;">Darker = more frequent</div>
    {legend_swatches}
    <div style="margin-top:6px; color:#666; font-size:11px;">
        Solid = frequent edges • Dashed = connectors
    </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


    return m

def render_removal_map(
    G: nx.DiGraph,
    *,
    removed_edges: set[tuple[str, str]],
    removed_edges_ordered: list[tuple[str, str]] | None = None,
    recent_n: int = 25, 
    stops_df: pd.DataFrame,
    router: ShapeRouter | None = None,
    node_lat: dict[str, float] | None = None,
    node_lon: dict[str, float] | None = None,
    tiles: str = "CartoDB positron",
    zoom_start: int = 11,
    base_edge_cap: int = 6000,          # thin base so it doesn't become spaghetti
    base_edge_by: str = "freq",         # "freq" or None
    lwcc_only: bool = True,             # show remaining edges only in LWCC after removals
    out_html: str | None = None,
    title: str | None = None,
):
    node_lat = node_lat or make_node_coords(stops_df)[0]
    node_lon = node_lon or make_node_coords(stops_df)[1]

    # Map center from available nodes
    nodes = [n for n in G.nodes() if n in node_lat and n in node_lon]
    if not nodes:
        raise RuntimeError("No nodes with coordinates. Check stops_df parsing.")
    center = [float(np.mean([node_lat[n] for n in nodes])),
              float(np.mean([node_lon[n] for n in nodes]))]

    m = folium.Map(location=center, zoom_start=zoom_start, tiles=tiles)

    def coords(u, v):
        u, v = str(u), str(v)
        if router is None:
            return [(node_lat[u], node_lon[u]), (node_lat[v], node_lon[v])]
        # Draw directed edge as the undirected segment (visual clarity)
        return router.coords(u, v)

    # Build post-removal graph for remaining display
    H = G.copy()
    H.remove_edges_from([(u, v) for (u, v) in removed_edges if H.has_edge(u, v)])

    if lwcc_only:
        keep_nodes = lwcc_nodes_directed(H)
    else:
        keep_nodes = set(H.nodes())

    remaining_edges = [(u, v) for (u, v) in H.edges() if u in keep_nodes and v in keep_nodes]

    # Base layer (thin + faint): a capped set of original edges
    base_edges = list(G.edges())
    if base_edge_by == "freq":
        def get_freq(e):
            u, v = e
            return float(G.edges[u, v].get("freq", 1.0))
        base_edges.sort(key=get_freq, reverse=True)
    if base_edge_cap and len(base_edges) > base_edge_cap:
        base_edges = base_edges[:base_edge_cap]

    fg_base = folium.FeatureGroup(name="Baseline network (thin)", show=True)
    for (u, v) in base_edges:
        if u not in node_lat or v not in node_lat:
            continue
        folium.PolyLine(
            locations=coords(u, v),
            color="#9aa0a6",
            weight=1.2,
            opacity=0.25,
        ).add_to(fg_base)
    fg_base.add_to(m)

    # Remaining edges after removal
    fg_remain = folium.FeatureGroup(name="Remaining (LWCC)" if lwcc_only else "Remaining", show=True)
    for (u, v) in remaining_edges:
        if u not in node_lat or v not in node_lat:
            continue
        folium.PolyLine(
            locations=coords(u, v),
            color="#4e79a7",   # Tableau blue-like (consistent with your earlier palette)
            weight=2.0,
            opacity=0.55,
        ).add_to(fg_remain)
    fg_remain.add_to(m)

    # Removed edges overlay (highlight): older = red, most recent = orange
    fg_removed = folium.FeatureGroup(name="Removed edges (older=red, recent=orange)", show=True)

    # If we have order, split into older vs most-recent
    if removed_edges_ordered is not None:
        ordered = [(str(u), str(v)) for (u, v) in removed_edges_ordered]
        # only keep those that exist in G (guards against mismatched ranks)
        ordered = [(u, v) for (u, v) in ordered if G.has_edge(u, v)]
        # ensure we only color what was actually removed in this map
        ordered = [(u, v) for (u, v) in ordered if (u, v) in removed_edges]

        n_recent = min(recent_n, len(ordered))
        recent_set = set(ordered[-n_recent:])
        older_set  = set(ordered[:-n_recent])
    else:
        recent_set = set()
        older_set  = set((str(u), str(v)) for (u, v) in removed_edges)

    # draw older removed edges (red)
    for (u, v) in older_set:
        if u not in node_lat or v not in node_lat:
            continue
        folium.PolyLine(
            locations=coords(u, v),
            color="#d62728",   # red
            weight=3.0,
            opacity=0.80,
            tooltip=f"removed (older): {u}→{v}",
        ).add_to(fg_removed)

    # draw most recent removed edges (orange) on top
    for (u, v) in recent_set:
        if u not in node_lat or v not in node_lat:
            continue
        folium.PolyLine(
            locations=coords(u, v),
            color="#ff7f0e",   # orange
            weight=4.2,
            opacity=0.95,
            tooltip=f"removed (recent): {u}→{v}",
        ).add_to(fg_removed)

    fg_removed.add_to(m)


    folium.LayerControl(collapsed=False).add_to(m)

    # Fit bounds
    lat_list = [node_lat[n] for n in nodes]
    lon_list = [node_lon[n] for n in nodes]
    m.fit_bounds([[min(lat_list), min(lon_list)], [max(lat_list), max(lon_list)]])

    # Title
    if title:
        title_html = f"""
        <div style="
            position: fixed; top: 15px; left: 15px; z-index:9999;
            background: rgba(255,255,255,0.92);
            padding: 10px 12px; border-radius: 10px;
            box-shadow: 0 1px 6px rgba(0,0,0,0.2);
            font-size: 14px; color:#222; font-weight:700;">
            {title}
        </div>
        """
        m.get_root().html.add_child(folium.Element(title_html))
    # Legend for removal recency colors
    legend_html = """
    <div style="
        position: fixed;
        bottom: 30px; left: 30px; z-index:9999;
        background: rgba(255,255,255,0.92);
        padding: 10px 12px; border-radius: 10px;
        box-shadow: 0 1px 6px rgba(0,0,0,0.2);
        font-size: 12px; color:#222;">
    <div style="font-weight:700; margin-bottom:6px;">Removed edges</div>
    <div style="display:flex; align-items:center; margin:2px 0;">
        <span style="display:inline-block;width:18px;height:4px;background:#d62728;margin-right:8px;"></span>
        <span>Older removals</span>
    </div>
    <div style="display:flex; align-items:center; margin:2px 0;">
        <span style="display:inline-block;width:18px;height:4px;background:#ff7f0e;margin-right:8px;"></span>
        <span>Most recent removals</span>
    </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if out_html:
        m.save(out_html)
        print(f"Saved: {out_html}")

    return m

def make_results_maps(
    *,
    graphs: dict[str, nx.DiGraph],
    stops_df: pd.DataFrame,
    calendar: pd.DataFrame,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    shapes: pd.DataFrame,
    # Provide EB dicts for static strategies:
    eb_weighted: dict[str, dict[tuple[str, str], float]] | None = None,
    eb_unweighted: dict[str, dict[tuple[str, str], float]] | None = None,
    out_dir: str = "figures/folium",
):
    os.makedirs(out_dir, exist_ok=True)

    # Choose a small set of (scenario, strategy, k) that tells the story
    jobs = [
        ("weekday", "random", 800),
        # ("weekend", "random", 800),
        # ("weekday", "static_weighted", 800),
        # ("weekday", "adaptive_unweighted", 800),
        #("weekday", "adaptive_weighted", 800)
    ]

    for scenario, strategy, k in jobs:
        G = graphs[scenario]

        # Build router for THIS scenario graph (better routing coverage)
        router, node_lat, node_lon = build_shape_router_for_graph(
            G,
            calendar=calendar, trips=trips, stop_times=stop_times, shapes=shapes,
            stops_df=stops_df,
            weekday_only=False,
            fallback_to_straight=True,
            anchor_to_stops=True,
            topk_nearest=10,
            max_seg_points=180,
            dist_pad=5.0,
            max_len_mult=8.0,
            max_len_add=250.0,
            min_len_mult=0.15,
        )

        max_k = k

        # Build edge rank for strategy
        if strategy == "static_weighted":
            if eb_weighted is None or scenario not in eb_weighted:
                raise ValueError("Need eb_weighted[scenario] to build static_weighted maps.")
            edge_rank = targeted_rank_from_eb(G, eb_weighted[scenario])

        elif strategy == "static_unweighted":
            if eb_unweighted is None or scenario not in eb_unweighted:
                raise ValueError("Need eb_unweighted[scenario] to build static_unweighted maps.")
            edge_rank = targeted_rank_from_eb(G, eb_unweighted[scenario])

        elif strategy == "random":
            edge_rank = make_random_edge_rank(G, seed=7)

        elif strategy == "adaptive_weighted":
            edge_rank = adaptive_edge_rank(
                G,
                weight="w_gen",     # must exist on edges if you want this faithful
                k_total=max_k,
                betw_k=800,
                seed=7,
                recompute_every=1,  # set >1 if too slow
            )

        elif strategy == "adaptive_unweighted":
            edge_rank = adaptive_edge_rank(
                G,
                weight=None,
                k_total=max_k,
                betw_k=800,
                seed=7,
                recompute_every=1,  # set >1 if too slow
            )

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        removed_ordered = edge_rank[:k]
        removed = set(removed_ordered)

        out_html = os.path.join(out_dir, f"map_{scenario}_{strategy}_k{k}.html")
        title = f"{scenario} | {strategy} | k={k} removed"

        render_removal_map(
            G,
            removed_edges=removed,
            removed_edges_ordered=removed_ordered,
            recent_n=100,
            stops_df=stops_df,
            router=router,
            node_lat=node_lat,
            node_lon=node_lon,
            lwcc_only=True,
            out_html=out_html,
            title=title,
        )

    print("Done. Open the HTML files in your browser or embed them in your portfolio site.")

def build_and_plot(edges_skeleton_df: pd.DataFrame,
                   cfg: Cfg,
                   calendar: pd.DataFrame | None = None,
                   trips: pd.DataFrame | None = None,
                   stop_times: pd.DataFrame | None = None,
                   shapes: pd.DataFrame | None = None,
                   stops: pd.DataFrame | None = None):

    # ---- Stops -> node coords (all components) ----
    if stops is None:
        if "stops" in globals():
            stops_df = globals()["stops"]
        else:
            raise ValueError("stops dataframe is required (pass stops=stops).")
    else:
        stops_df = stops

    s = stops_df.copy()
    s["stop_id"] = s["stop_id"].astype(str)
    s["stop_lat"] = pd.to_numeric(s["stop_lat"], errors="coerce")
    s["stop_lon"] = pd.to_numeric(s["stop_lon"], errors="coerce")
    s = s.dropna(subset=["stop_lat","stop_lon"])

    node_lat = dict(zip(s["stop_id"], s["stop_lat"].astype(float)))
    node_lon = dict(zip(s["stop_id"], s["stop_lon"].astype(float)))
    
    # ---- Optional: Directed graph for analytics (does NOT affect plotting) ----
    directed = make_directed_edges(edges_skeleton_df)

    G_dir = nx.DiGraph()
    for sid, lat in node_lat.items():
        G_dir.add_node(sid, lat=lat, lon=node_lon[sid])

    for r in directed.itertuples(index=False):
        u = str(r.from_stop_id); v = str(r.to_stop_id)
        if u not in node_lat or v not in node_lat:
            continue
        G_dir.add_edge(
            u, v,
            freq=int(r.directed_frequency),
            time=float(r.directed_time_cost),
            impute_method=str(r.impute_method),
        )

    print(f"Directed graph built: nodes={G_dir.number_of_nodes():,} edges={G_dir.number_of_edges():,}")

    # ---- 1) Undirected edges + maps (compute ONCE) ----
    undir = make_undirected_edges(edges_skeleton_df)

    def norm_edge(e):
        a, b = map(str, e)
        return (a, b) if a <= b else (b, a)

    freq_map = {norm_edge((r.u, r.w)): int(r.undirected_frequency) for r in undir.itertuples(index=False)}
    time_map = {norm_edge((r.u, r.w)): float(r.undirected_time_cost) for r in undir.itertuples(index=False)}

    # ---- 2) Frequency selection ----
    freq_edges_before = {norm_edge(e) for e in select_frequency_edges(undir, cfg)}

    # (Optional) quick component report helper
    def component_mass_report(edges_u):
        G = nx.Graph()
        G.add_edges_from(edges_u)
        rows = []
        for i, comp in enumerate(nx.connected_components(G)):
            comp = set(comp)
            comp_edges = {e for e in edges_u if e[0] in comp and e[1] in comp}
            masses = [freq_map.get(e, 0) for e in comp_edges]
            rows.append({
                "comp_id": i,
                "nodes": len(comp),
                "edges": len(comp_edges),
                "mass_sum": int(np.sum(masses)),
                "mass_max_edge": int(np.max(masses) if masses else 0),
                "missing_freq_keys": int(sum(1 for e in comp_edges if e not in freq_map)),
            })
        return pd.DataFrame(rows).sort_values(["mass_sum","nodes","edges"], ascending=False)

    print("Components BEFORE mass filtering:")
    display(component_mass_report(freq_edges_before).head(25))

    # ---- 3) Mass filter (THIS is what you wanted) ----
    freq_edges = filter_components_by_mass(freq_edges_before, freq_map, min_component_mass=cfg.min_component_mass)

    print("Components AFTER mass filtering:")
    display(component_mass_report(freq_edges).head(25))

    # ---- 4) Connectors + final edges ----
    connectors = choose_component_connectors(undir, freq_edges, cfg)
    all_edges = freq_edges | connectors

    # ---- 5) Drop edges missing coords ----
    all_edges = {e for e in all_edges if e[0] in node_lat and e[1] in node_lat}
    freq_edges = {e for e in freq_edges if e in all_edges}
    connectors = {e for e in connectors if e in all_edges}

    if not all_edges:
        raise RuntimeError("After filtering to stops with coordinates, no edges remain to plot.")

    # ---- 6) Optional shapes router ----
    router = None
    if cfg.draw_along_shapes:
        missing = [name for name, obj in [("calendar", calendar), ("trips", trips), ("stop_times", stop_times), ("shapes", shapes)] if obj is None]
        if missing:
            print(f"WARN: cfg.draw_along_shapes=True but missing {missing}. Drawing straight chords instead.")
        else:
            router = ShapeRouter.from_gtfs(
                calendar=calendar,
                trips=trips,
                stop_times=stop_times,
                shapes=shapes,
                all_edges=all_edges,
                node_lat=node_lat,
                node_lon=node_lon,
                weekday_only=cfg.weekday_only,
                shape_point_stride=cfg.shape_point_stride,
                verbose=cfg.verbose_shapes,
                fallback_to_straight=cfg.fallback_to_straight,
                anchor_to_stops=cfg.anchor_to_stops,
                topk_nearest=cfg.topk_nearest,
                max_seg_points=cfg.max_seg_points,
                dist_pad=cfg.dist_pad,
                max_len_mult=cfg.max_len_mult,
                max_len_add=cfg.max_len_add,
                min_len_mult=cfg.min_len_mult,
            )

    m = render_map(all_edges, freq_edges, connectors, node_lat, node_lon, freq_map, time_map, cfg, router=router)
    m.save(cfg.out_html)
    print(f"Saved: {cfg.out_html}")
