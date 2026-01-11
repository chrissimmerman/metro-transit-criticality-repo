"""GTFS loading + lightweight helpers (GTFS-only).

This module intentionally keeps I/O and GTFS-specific parsing separate from graph logic.
"""

from __future__ import annotations

from pathlib import Path
import os
import numpy as np
import pandas as pd

def read_gtfs(name: str, gtfs_dir: str | os.PathLike | None = None) -> pd.DataFrame:
    """Read a GTFS table from `gtfs_dir`.

    By default, tries (in order):
      1) data/raw/gtfs
      2) gtfs

    This keeps the repo GitHub-friendly: the raw GTFS folder is expected locally but is gitignored.
    """
    candidates = []
    if gtfs_dir is not None:
        candidates.append(Path(gtfs_dir))
    candidates.extend([Path("data/raw/gtfs"), Path("gtfs")])

    for base in candidates:
        path = base / name
        if path.exists():
            return pd.read_csv(path)

    tried = ", ".join(str(c / name) for c in candidates)
    raise FileNotFoundError(f"Could not find GTFS file '{name}'. Tried: {tried}")

def parse_gtfs_time_to_sec(t) -> float:
    """GTFS times can exceed 24:00:00. Returns seconds since 00:00:00, or np.nan."""
    if pd.isna(t):
        return np.nan
    s = str(t).strip()
    if not s:
        return np.nan
    parts = s.split(":")
    if len(parts) != 3:
        return np.nan
    try:
        h, m, sec = int(parts[0]), int(parts[1]), int(parts[2])
        return float(h*3600 + m*60 + sec)
    except Exception:
        return np.nan

def weekday_service_ids(calendar: pd.DataFrame, calendar_dates: pd.DataFrame | None = None) -> set[str]:
    cal = calendar.copy()
    day_cols = ["monday","tuesday","wednesday","thursday","friday","saturday","sunday"]
    for c in day_cols:
        cal[c] = pd.to_numeric(cal[c], errors="coerce").fillna(0).astype(int)

    weekday_mask = (
        (cal["monday"]==1)&(cal["tuesday"]==1)&(cal["wednesday"]==1)&
        (cal["thursday"]==1)&(cal["friday"]==1)&(cal["saturday"]==0)&(cal["sunday"]==0)
    )
    base = set(cal.loc[weekday_mask, "service_id"].astype(str))

    # Optional: if you want “representative date” handling with exceptions, do it here later.
    # For now, keep it simple: use calendar pattern only.
    return base

def weekend_service_ids(calendar: pd.DataFrame) -> set[str]:
    cal = calendar.copy()
    day_cols = ["monday","tuesday","wednesday","thursday","friday","saturday","sunday"]
    for c in day_cols:
        cal[c] = pd.to_numeric(cal[c], errors="coerce").fillna(0).astype(int)

    weekend_mask = (cal["saturday"]==1) | (cal["sunday"]==1)
    return set(cal.loc[weekend_mask, "service_id"].astype(str))

def trip_ids_for_service(trips: pd.DataFrame, service_ids: set[str]) -> set[str]:
    tr = trips.copy()
    tr["trip_id"] = tr["trip_id"].astype(str)
    tr["service_id"] = tr["service_id"].astype(str)
    return set(tr.loc[tr["service_id"].isin(service_ids), "trip_id"])

def filter_trips_by_start_time_window(
    stop_times: pd.DataFrame,
    trip_ids: set[str],
    start_time: str,
    end_time: str,
) -> set[str]:
    """
    Keep trips whose FIRST departure_time is in [start_time, end_time).
    This is a clean definition of 'peak service' using GTFS only.
    """
    start_sec = parse_gtfs_time_to_sec(start_time)
    end_sec   = parse_gtfs_time_to_sec(end_time)

    st = stop_times[stop_times["trip_id"].astype(str).isin(trip_ids)].copy()
    st["trip_id"] = st["trip_id"].astype(str)
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
    st = st.dropna(subset=["trip_id","stop_sequence"])

    # first stop per trip
    first = st.sort_values(["trip_id","stop_sequence"]).groupby("trip_id", as_index=False).first()
    first["dep_sec"] = first["departure_time"].apply(parse_gtfs_time_to_sec)
    first = first.dropna(subset=["dep_sec"])

    keep = first[(first["dep_sec"] >= start_sec) & (first["dep_sec"] < end_sec)]["trip_id"]
    return set(keep.astype(str))
