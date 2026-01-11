#!/usr/bin/env python
"""Run disruption simulations (targeted vs random) for all scenarios.

Writes:
  outputs/tables/simulation_results.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

# Support running this file directly *without* an editable install.
# If you prefer, you can remove this block and instead run:
#   pip install -e .
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from metro_transit_criticality.pipeline import load_gtfs_tables, build_scenario_graph
from metro_transit_criticality.centrality import (
    edge_betweenness_approx,
    targeted_rank_from_scores,
    make_random_edge_rank,
)
from metro_transit_criticality.simulate import simulate_edge_removals, KS_DEFAULT, PAIR_SEED_DEFAULT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gtfs-dir", default=None, help="Path to GTFS folder (defaults to data/raw/gtfs then gtfs).")
    p.add_argument("--out", default="outputs/tables/simulation_results.csv", help="CSV output path.")
    p.add_argument("--k-betw", type=int, default=800, help="k-samples for approx betweenness.")
    p.add_argument("--seed", type=int, default=7, help="Seed for betweenness + OD sampling.")
    args = p.parse_args()

    tables = load_gtfs_tables(args.gtfs_dir)
    calendar = tables["calendar"]
    trips = tables["trips"]
    stop_times = tables["stop_times"]

    scenarios = ["weekday", "weekend", "am_peak", "pm_peak"]

    dfs = []
    for scen in scenarios:
        print(f"Building graph: {scen}")
        G = build_scenario_graph(stop_times=stop_times, trips=trips, calendar=calendar, scenario=scen, weight_edges=True)

        print(f"Computing approx edge betweenness: {scen}")
        eb = edge_betweenness_approx(G, weight="w_gen", k=args.k_betw, seed=args.seed)

        rank_targeted = targeted_rank_from_scores(G, eb)
        df_t = simulate_edge_removals(G, edge_rank=rank_targeted, ks=KS_DEFAULT, label="targeted_static_weighted", seed=PAIR_SEED_DEFAULT)
        df_t.insert(0, "scenario", scen)
        df_t["seed"] = -1

        rank_rand = make_random_edge_rank(G, seed=args.seed)
        df_r = simulate_edge_removals(G, edge_rank=rank_rand, ks=KS_DEFAULT, label="random", seed=PAIR_SEED_DEFAULT)
        df_r.insert(0, "scenario", scen)
        df_r["seed"] = args.seed

        dfs.append(pd.concat([df_t, df_r], ignore_index=True))

    out = pd.concat(dfs, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote: {out_path} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
