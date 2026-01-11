#!/usr/bin/env python
"""Render Folium maps for the full network and edge-removal snapshots.

Writes HTML files into:
  outputs/maps/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support running this file directly *without* an editable install.
# If you prefer, you can remove this block and instead run:
#   pip install -e .
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from metro_transit_criticality.pipeline import load_gtfs_tables, build_scenario_graph
from metro_transit_criticality.centrality import edge_betweenness_approx
from metro_transit_criticality.mapping import make_results_maps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gtfs-dir", default=None, help="Path to GTFS folder (defaults to data/raw/gtfs then gtfs).")
    p.add_argument("--out-dir", default="outputs/maps", help="Directory to write HTML maps.")
    p.add_argument("--k-betw", type=int, default=800, help="k-samples for approx betweenness.")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    tables = load_gtfs_tables(args.gtfs_dir)
    calendar = tables["calendar"]
    trips = tables["trips"]
    stop_times = tables["stop_times"]
    shapes = tables.get("shapes")
    stops = tables["stops"]

    scenarios = ["weekday", "weekend", "am_peak", "pm_peak"]
    graphs = {}

    eb_weighted = {}
    eb_unweighted = {}

    for scen in scenarios:
        print(f"Building graph: {scen}")
        G = build_scenario_graph(stop_times=stop_times, trips=trips, calendar=calendar, scenario=scen, weight_edges=True)
        graphs[scen] = G

        print(f"Betweenness (weighted): {scen}")
        eb_weighted[scen] = edge_betweenness_approx(G, weight="w_gen", k=args.k_betw, seed=args.seed)

        print(f"Betweenness (unweighted): {scen}")
        eb_unweighted[scen] = edge_betweenness_approx(G, weight=None, k=args.k_betw, seed=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if shapes is None:
        raise SystemExit("This feed is missing shapes.txt, but map rendering expects it.")

    make_results_maps(
        graphs=graphs,
        stops_df=stops,
        calendar=calendar,
        trips=trips,
        stop_times=stop_times,
        shapes=shapes,
        eb_weighted=eb_weighted,
        eb_unweighted=eb_unweighted,
        out_dir=str(out_dir),
    )

    print(f"Wrote maps into: {out_dir}")


if __name__ == "__main__":
    main()
