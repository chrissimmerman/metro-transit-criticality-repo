# Metro Transit Network Criticality & Resilience (GTFS-only)

Analyze how *robust* a public transit network is to disruptions—and which corridors are most *critical*—using **only GTFS schedule data** (no AVL, ridership, or external GIS required).

This repository is a structured, GitHub-friendly version of the original Jupyter notebooks for a Metro Transit network **criticality & resilience** study. It builds **scenario-specific directed transit graphs** from GTFS, ranks “critical” links using **weighted edge betweenness**, and runs **targeted vs. random edge-removal simulations** to quantify connectivity loss and travel-time inflation. Results are exported as **CSV tables** and **interactive Folium HTML maps**.

---

## Project summary

### What this measures
- **Criticality:** Which edges (stop-to-stop segments) carry disproportionate importance for shortest paths (edge betweenness).
- **Resilience:** How quickly network connectivity and effective travel cost degrade as edges fail—comparing **random failures** vs. **targeted attacks**.

### GTFS-only modeling choices (high level)
- **Scenarios:** weekday, weekend, AM peak, PM peak.
- **Graph:** directed `networkx.DiGraph` with edges between consecutive stops in `stop_times.txt`.
- **Generalized edge weight (`w_gen`):** combines
  - in-vehicle travel time (seconds), and
  - frequency-derived expected waiting time (a function of observed trip frequency on each edge).
- **Simulations:** remove top-*k* edges under multiple strategies (targeted/static, targeted/adaptive, plus random baselines) and track:
  - **LWCC size** (largest weakly connected component),
  - **reachability** of a fixed sampled set of OD pairs,
  - **path inflation** (reachable-only and penalized-with-unreachable variants).

---

## Repository layout

```
.
├─ src/metro_transit_criticality/     # importable package
│  ├─ gtfs.py                         # GTFS I/O + parsing helpers
│  ├─ pipeline.py                     # load → scenario filters → graphs
│  ├─ graph_build.py                  # build directed graphs + edge tables
│  ├─ weights.py                      # w_gen and related utilities
│  ├─ centrality.py                   # edge betweenness + edge ranking strategies
│  ├─ simulate.py                     # disruption simulations + metrics
│  ├─ mapping.py                      # Folium rendering + shape routing
│  └─ viz.py                          # lightweight plotting helpers
├─ scripts/                           # CLI-style entrypoints (no notebook required)
│  ├─ run_simulations.py
│  └─ render_maps.py
├─ notebooks/                         # original notebooks (archived / reference)
├─ data/
│  ├─ raw/gtfs/                       # local GTFS feed (gitignored)
│  └─ interim/, processed/
└─ outputs/                           # tables/maps/figures (gitignored)
```

---

## Data requirements

+This project expects a GTFS feed extracted to one of:
 
 - `data/raw/gtfs/` (**preferred**), or
 - `gtfs/` (fallback)
 
 The GTFS directory should contain the standard files (at minimum): `stops.txt`, `stop_times.txt`, `trips.txt`, `routes.txt`, `calendar.txt` (and optionally `calendar_dates.txt`, `shapes.txt`).
 
 > **Important:** GTFS feeds can be large; `data/raw/gtfs/` is intentionally **ignored by `.gitignore`** and should not be committed.

### Download Metro Transit GTFS

You can download the latest Metro Transit GTFS feed here:

- https://svc.metrotransit.org/mtgtfs/next/gtfs.zip

#### Option A: download + unzip (bash/macOS/Linux)
```bash
mkdir -p data/raw/gtfs
curl -L "https://svc.metrotransit.org/mtgtfs/next/gtfs.zip" -o /tmp/gtfs.zip
unzip -o /tmp/gtfs.zip -d data/raw/gtfs
```

#### Option B: download + unzip (PowerShell/Windows)
```powershell
New-Item -ItemType Directory -Force -Path data/raw/gtfs | Out-Null
Invoke-WebRequest -Uri "https://svc.metrotransit.org/mtgtfs/next/gtfs.zip" -OutFile "$env:TEMP\\gtfs.zip"
Expand-Archive -Force -Path "$env:TEMP\\gtfs.zip" -DestinationPath "data/raw/gtfs"
```

## Installation

### 1) Create an environment (recommended)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 2) Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 3) Install the package (recommended; fixes `src/` layout imports)
```bash
python -m pip install -e .
```

---

## Quickstart

### Run disruption simulations (exports CSV tables)
```bash
python scripts/run_simulations.py
```

### Render Folium maps (exports HTML)
```bash
python scripts/render_maps.py
```

Outputs are written under `outputs/` (tables, maps, and any figures), which is also gitignored.

---

## Command-line options

Both scripts accept an optional GTFS path override:

```bash
python scripts/run_simulations.py --gtfs-dir path/to/gtfs
python scripts/render_maps.py --gtfs-dir path/to/gtfs
```

If you want to tune runtime vs. fidelity, the most impactful knobs live in:
- `metro_transit_criticality.centrality` (approx betweenness sampling)
- `metro_transit_criticality.simulate` (k-levels, seeds, number of OD pairs, penalty value)

---

## Reproducing results

A typical end-to-end reproduction sequence is:

1. **Simulations**
   - Generates per-scenario/per-strategy results across a set of `k` removals.
   - Exports CSV into `outputs/tables/`.

2. **Maps**
   - Renders base network and selected disruption snapshots.
   - Exports HTML into `outputs/maps/` for embedding or hosting (e.g., in a static site).

To keep results comparable across runs, simulations use deterministic random seeds by default (see `simulate.py` defaults).

---

## Notebooks

The original notebooks are preserved in `notebooks/` for transparency and for narrative exploration. The primary pipeline logic has been moved into `src/metro_transit_criticality/` so the project can be run and tested without notebooks.

If you use VS Code/Pylance, `pyrightconfig.json` is included so type checking treats `src/` as an import root.

---

## Notes on performance

- Computing exact weighted edge betweenness on large transit graphs can be expensive.
- The scripts default to **approximate betweenness** (NetworkX sampling) to keep runtime reasonable while preserving stable rankings for the most critical edges.

If you need faster iteration:
- reduce the centrality sampling parameter,
- reduce the OD-pair sample size,
- reduce the number of `k` levels, or
- run a single scenario at a time.

---

## Troubleshooting

**“Imports cannot be resolved” (IDE)**
- Ensure you ran: `python -m pip install -e .`
- Ensure your IDE interpreter matches that environment.

**Folium maps not opening correctly**
- The HTML outputs are self-contained; open them directly or serve them via a local HTTP server.
- If embedding in a static site, prefer hosting the HTML files and linking/iframes rather than inlining.

---

## License

Choose a license appropriate for your intended use (e.g., MIT). If you plan to publish the repo publicly, add a `LICENSE` file.

---

## Citation

If you use this repository or its methodology in your own work, cite it as:

```
Simmerman, C. Metro Transit Network Criticality & Resilience (GTFS-only). GitHub repository.
```
