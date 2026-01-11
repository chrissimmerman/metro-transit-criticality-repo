"""End-to-end helpers that glue the core modules together.

The goal is to make it easy to re-run the project without relying on notebook globals.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import numpy as np
import pandas as pd
import networkx as nx

from .gtfs import (
    read_gtfs,
    parse_gtfs_time_to_sec,
    weekday_service_ids,
    weekend_service_ids,
    trip_ids_for_service,
    filter_trips_by_start_time_window,
)
from .graph_build import build_directed_graph_with_freq_and_time, edges_skeleton_df_from_graph
from .weights import add_weights_to_graph

# Defaults (match the original notebook values found in `01_analysis_pipeline.ipynb`)
AM_START, AM_END = "06:00:00", "09:00:00"
PM_START, PM_END = "15:00:00", "18:00:00"


def load_gtfs_tables(gtfs_dir: str | os.PathLike | None = None) -> dict[str, pd.DataFrame]:
    """Load the GTFS tables used by the project."""
    tables = {}
    for name in [
        "agency.txt",
        "calendar.txt",
        "calendar_dates.txt",
        "routes.txt",
        "shapes.txt",
        "stops.txt",
        "stop_times.txt",
        "trips.txt",
    ]:
        try:
            tables[name] = read_gtfs(name, gtfs_dir=gtfs_dir)
        except FileNotFoundError:
            # Some feeds omit optional files; keep going.
            continue

    # Friendly keys
    out = {}
    for k, df in tables.items():
        out[k.replace(".txt", "")] = df
    return out


def scenario_trip_ids(
    *,
    calendar: pd.DataFrame,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    scenario: str,
    am_start: str = AM_START,
    am_end: str = AM_END,
    pm_start: str = PM_START,
    pm_end: str = PM_END,
) -> set[str]:
    """Return trip_ids for a scenario (weekday/weekend/am_peak/pm_peak)."""
    scenario = scenario.lower().strip()

    if scenario in {"weekday", "am_peak", "pm_peak"}:
        service = weekday_service_ids(calendar)
    elif scenario == "weekend":
        service = weekend_service_ids(calendar)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    trip_ids = trip_ids_for_service(trips, service)

    if scenario == "am_peak":
        trip_ids = filter_trips_by_start_time_window(stop_times, trip_ids, am_start, am_end)
    elif scenario == "pm_peak":
        trip_ids = filter_trips_by_start_time_window(stop_times, trip_ids, pm_start, pm_end)

    return trip_ids


def scenario_window_seconds(
    scenario: str,
    *,
    am_start: str = AM_START,
    am_end: str = AM_END,
    pm_start: str = PM_START,
    pm_end: str = PM_END,
) -> int:
    """Seconds used for the frequency→wait-time conversion in `w_gen`."""
    scenario = scenario.lower().strip()
    if scenario in {"weekday", "weekend"}:
        return 24 * 3600
    if scenario == "am_peak":
        return int(parse_gtfs_time_to_sec(am_end) - parse_gtfs_time_to_sec(am_start))
    if scenario == "pm_peak":
        return int(parse_gtfs_time_to_sec(pm_end) - parse_gtfs_time_to_sec(pm_start))
    raise ValueError(f"Unknown scenario: {scenario}")


def build_scenario_graph(
    *,
    stop_times: pd.DataFrame,
    trips: pd.DataFrame,
    calendar: pd.DataFrame,
    scenario: str,
    weight_edges: bool = True,
    am_start: str = AM_START,
    am_end: str = AM_END,
    pm_start: str = PM_START,
    pm_end: str = PM_END,
) -> nx.DiGraph:
    """Build a directed scenario graph with edge attributes.

    Graph edges include:
      - freq: number of trips using the edge
      - time_med: median travel time (sec)
      - wait_sec + w_gen (if weight_edges=True)
    """
    trip_ids = scenario_trip_ids(
        calendar=calendar,
        trips=trips,
        stop_times=stop_times,
        scenario=scenario,
        am_start=am_start,
        am_end=am_end,
        pm_start=pm_start,
        pm_end=pm_end,
    )

    G = build_directed_graph_with_freq_and_time(stop_times, trip_ids)

    if weight_edges:
        window_sec = scenario_window_seconds(scenario, am_start=am_start, am_end=am_end, pm_start=pm_start, pm_end=pm_end)
        G = add_weights_to_graph(G, window_seconds=window_sec, verbose=True)

    return G


def build_edges_skeleton_df_for_scenario(
    *,
    stop_times: pd.DataFrame,
    trips: pd.DataFrame,
    calendar: pd.DataFrame,
    scenario: str,
    am_start: str = AM_START,
    am_end: str = AM_END,
    pm_start: str = PM_START,
    pm_end: str = PM_END,
) -> pd.DataFrame:
    """Convenience wrapper that returns the canonical edges_skeleton_df."""
    trip_ids = scenario_trip_ids(
        calendar=calendar,
        trips=trips,
        stop_times=stop_times,
        scenario=scenario,
        am_start=am_start,
        am_end=am_end,
        pm_start=pm_start,
        pm_end=pm_end,
    )
    G = build_directed_graph_with_freq_and_time(stop_times, trip_ids)
    return edges_skeleton_df_from_graph(G)
