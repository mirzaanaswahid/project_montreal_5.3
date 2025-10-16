# verify_alignment.py
# Check that probmap hotspots, waypoint plans, and selected regions align.

import glob, json, math, os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
import rasterio
import matplotlib.pyplot as plt

# ---------- YOUR PATHS ----------
LANDCOVER_TIF   = r"C:\code\baseline\files\landcover-2020-classification.tif"
REGION_GEOJSON  = r"C:\code\baseline\files\limites-administratives-agglomeration-nad83.geojson"
PLAN_JSON       = r"C:\code\baseline\assets\waypoints"  # can be a folder or a JSON file
AGENTS_DIR      = r"C:\code\baseline\assets\waypoints"
AGENTS_GLOB     = os.path.join(AGENTS_DIR, "waypoints_agent__*.json")
HOTSPOTS_CSV    = r"C:\code\baseline\probmap_files\assets\hotspots_circles_SELECTED.csv"

# ---------- LOAD COMMON CRS FROM RASTER ----------
with rasterio.open(LANDCOVER_TIF) as ds:
    RASTER_CRS = ds.crs

# ---------- READ SELECTED REGIONS FROM PLANNING JSON (OR FOLDER) ----------
plan = None
plan_path = PLAN_JSON
if os.path.isdir(plan_path):
    candidate = os.path.join(plan_path, "waypoints_planning.json")
    if os.path.isfile(candidate):
        plan_path = candidate
if os.path.isfile(plan_path):
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

targets = None
if isinstance(plan, dict):
    if "cluster_summary" in plan and "selected_boroughs" in plan["cluster_summary"]:
        targets = plan["cluster_summary"]["selected_boroughs"]
    elif "regions" in plan:
        targets = [r.get("name") for r in plan.get("regions", []) if isinstance(r, dict) and r.get("name")]

g_all = gpd.read_file(REGION_GEOJSON)
# pick a name column
name_col = next((c for c in ["NOM","name","NOM_OFF","NOM_ABR","borough","arrond"] if c in g_all.columns), None)
if name_col is None:
    # pick first object dtype column
    name_col = next(c for c in g_all.columns if g_all[c].dtype == object)

# ---------- LOAD WAYPOINT FILES (needed if we must derive targets) ----------
agent_files = sorted(glob.glob(AGENTS_GLOB))
if not agent_files:
    # explicit fallback list (user-provided EAGLE files)
    explicit_candidates = [
        r"C:\code\baseline\assets\waypoints\waypoints_agent__EAGLE_1.json",
        r"C:\code\baseline\assets\waypoints\waypoints_agent__EAGLE_2.json",
        r"C:\code\baseline\assets\waypoints\waypoints_agent__EAGLE_3.json",
        r"C:\code\baseline\assets\waypoints\waypoints_agent__EAGLE_4.json",
        r"C:\code\baseline\assets\waypoints\waypoints_agent__EAGLE_5.json",
        r"C:\code\baseline\assets\waypoints\waypoints_agent__EAGLE_6.json",
    ]
    agent_files = [p for p in explicit_candidates if os.path.isfile(p)]

# Derive targets from agent waypoints if planning JSON absent or empty
if not targets or len(targets) == 0:
    rows = []
    for fp in agent_files:
        with open(fp, "r", encoding="utf-8") as jf:
            data = json.load(jf)
        for wp in data.get("waypoints", []):
            x = wp.get("x"); y = wp.get("y")
            if x is None or y is None:
                continue
            rows.append((float(x), float(y)))
    if not rows:
        raise RuntimeError("Cannot derive target regions: no waypoints found and no planning JSON with selected_boroughs.")
    # Construct points in raster CRS (assumed consistent with waypoints)
    g_pts = gpd.GeoDataFrame(geometry=[Point(x,y) for x,y in rows], crs=RASTER_CRS)
    g_reg = g_all.to_crs(RASTER_CRS) if g_all.crs != RASTER_CRS else g_all
    joined = gpd.sjoin(g_pts, g_reg[[name_col, "geometry"]], how="left", predicate="covered_by")
    targets = sorted(set(joined[name_col].dropna().astype(str).tolist()))
    if not targets:
        raise RuntimeError("Failed to infer target regions from waypoint locations.")

# filter to selected boroughs and project to raster CRS
g_sel = g_all[g_all[name_col].isin(targets)].copy()
if g_sel.empty:
    raise RuntimeError(f"No regions matched the plan targets.\nTargets={targets}\nIn file={REGION_GEOJSON}")
g_sel = g_sel.to_crs(RASTER_CRS)
union_regions = unary_union(g_sel.geometry)

if not agent_files:
    raise RuntimeError("No waypoint agent JSONs found. Check AGENTS_GLOB or explicit list.")

raw_lines, raw_pts = [], []
for fp in agent_files:
    with open(fp, "r", encoding="utf-8") as jf:
        data = json.load(jf)
    wps = [(wp["x"], wp["y"]) for wp in data["waypoints"]]
    if len(wps) >= 2:
        raw_lines.append(LineString(wps))
    raw_pts.extend(wps)

# Detect waypoint CRS by trying common candidates and maximizing in-region coverage
from rasterio.crs import CRS
import pyproj

candidates = [
    CRS.from_epsg(32618),  # WGS84 / UTM 18N
    CRS.from_epsg(26918),  # NAD83 / UTM 18N
]

best = {"crs": None, "pct": -1.0}
if raw_pts:
    for cand in candidates:
        g_tmp = gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in raw_pts], crs=cand)
        g_tmp = g_tmp.to_crs(RASTER_CRS)
        pct = float(g_tmp.covered_by(union_regions).sum()) / max(1, len(g_tmp)) * 100.0
        if pct > best["pct"]:
            best = {"crs": cand, "pct": pct}

# Build final waypoint points/lines in raster CRS
if best["crs"] is not None:
    g_wp = gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in raw_pts], crs=best["crs"])\
            .to_crs(RASTER_CRS)
    # transform lines
    project = pyproj.Transformer.from_crs(best["crs"], RASTER_CRS, always_xy=True).transform
    lines = [LineString([project(x, y) for x, y in ln.coords]) for ln in raw_lines]
else:
    # assume already in raster CRS
    g_wp = gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in raw_pts], crs=RASTER_CRS)
    lines = raw_lines

wp_union = unary_union(lines) if lines else None

# ---------- LOAD HOTSPOT CENTERS ----------
if not os.path.isfile(HOTSPOTS_CSV):
    raise RuntimeError(f"Hotspots CSV not found: {HOTSPOTS_CSV}")

df_h = pd.read_csv(HOTSPOTS_CSV)
# try common column names (your exporter uses x_center_600m / y_center_600m)
x_col = next((c for c in ["x_center_600m","x","cx","center_x","easting"] if c in df_h.columns), None)
y_col = next((c for c in ["y_center_600m","y","cy","center_y","northing"] if c in df_h.columns), None)
if not (x_col and y_col):
    raise RuntimeError(f"Hotspot CSV missing coordinate columns. Columns={list(df_h.columns)}")

g_h = gpd.GeoDataFrame(df_h, geometry=gpd.points_from_xy(df_h[x_col], df_h[y_col]), crs=RASTER_CRS)

# ---------- METRICS ----------
n_hot = len(g_h)
in_mask = g_h.covered_by(union_regions)
n_in, n_out = int(in_mask.sum()), int((~in_mask).sum())

dists_out = []
if n_out > 0:
    for p in g_h.loc[~in_mask, "geometry"]:
        dists_out.append(union_regions.distance(p))
min_dist_out = (min(dists_out) if dists_out else 0.0)

pct_wp_in = 100.0 * float(g_wp.covered_by(union_regions).sum()) / max(1, len(g_wp))

dist_lines_to_regions = float(wp_union.distance(union_regions)) if wp_union is not None else 0.0

print("\n=== Alignment Report ===")
print("CRS (from raster):", RASTER_CRS)
print("Selected regions:", targets)
print(f"Hotspots: total={n_hot}, inside={n_in}, outside={n_out}, min_dist_outside(m)={min_dist_out:.2f}")
print(f"Waypoint vertices inside regions: {pct_wp_in:.1f}%")
print(f"Waypoint path distance to region union (m): {dist_lines_to_regions:.6f}")

# Optional strict assertions (comment out if you prefer soft checks)
assert n_out == 0, "Some hotspot centers fall outside the selected regions."
assert pct_wp_in > 99.0, "Too many waypoint vertices lie outside the selected regions."
assert dist_lines_to_regions < 1e-6, "Waypoint paths are offset from the region union."
print("[OK] Alignment checks passed.")

# ---------- QUICK OVERLAY PLOT ----------
def show_plot():
    fig, ax = plt.subplots(figsize=(9,9))
    g_sel.boundary.plot(ax=ax, color="black", lw=1.4, alpha=0.9, label="Regions")
    # planned lanes
    for i, ln in enumerate(lines):
        xs, ys = ln.xy
        ax.plot(xs, ys, "--", lw=1.2, alpha=0.6, color="#1f77b4", label="Waypoints" if i==0 else None)
    # hotspot centers
    g_h.plot(ax=ax, markersize=22, alpha=0.95, color="#d62728", label="Hotspot centers")
    ax.set_aspect("equal"); ax.legend(framealpha=0.9)
    ax.set_title("Alignment check: Regions vs Waypoints vs Hotspots")
    plt.tight_layout(); plt.show()

if __name__ == "__main__":
    # set to True if you want the visualization to pop up
    WANT_PLOT = False
    if WANT_PLOT:
        show_plot()
