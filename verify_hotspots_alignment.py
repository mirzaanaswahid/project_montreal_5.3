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
LANDCOVER_TIF   = r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\files\landcover-2020-classification.tif"
REGION_GEOJSON  = r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\files\limites-administratives-agglomeration-nad83.geojson"
PLAN_JSON       = r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_planning.json"
AGENTS_DIR      = r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints"
AGENTS_GLOB     = os.path.join(AGENTS_DIR, "waypoints_agent__*.json")
HOTSPOTS_CSV    = r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\probmap\probmap_output\hotspots_circles_SELECTED.csv"

# ---------- LOAD COMMON CRS FROM RASTER ----------
with rasterio.open(LANDCOVER_TIF) as ds:
    RASTER_CRS = ds.crs

# ---------- READ SELECTED REGIONS FROM PLANNING JSON ----------
with open(PLAN_JSON, "r", encoding="utf-8") as f:
    plan = json.load(f)

if "cluster_summary" in plan and "selected_boroughs" in plan["cluster_summary"]:
    targets = plan["cluster_summary"]["selected_boroughs"]
else:
    # fallback: names listed under regions[]
    targets = [r["name"] for r in plan.get("regions", [])]

g_all = gpd.read_file(REGION_GEOJSON)
# pick a name column
name_col = next((c for c in ["NOM","name","NOM_OFF","NOM_ABR","borough"] if c in g_all.columns), None)
if name_col is None:
    # pick first object dtype column
    name_col = next(c for c in g_all.columns if g_all[c].dtype == object)

# filter to selected boroughs and project to raster CRS
g_sel = g_all[g_all[name_col].isin(targets)].copy()
if g_sel.empty:
    raise RuntimeError(f"No regions matched the plan targets.\nTargets={targets}\nIn file={REGION_GEOJSON}")
g_sel = g_sel.to_crs(RASTER_CRS)
union_regions = unary_union(g_sel.geometry)

# ---------- LOAD WAYPOINT FILES ----------
agent_files = sorted(glob.glob(AGENTS_GLOB))
if not agent_files:
    # allow running with just a subset (explicit files) if needed
    explicit_candidates = [
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__villeray_saint_michel_parc_extension__u3.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__villeray_saint_michel_parc_extension__u2.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__villeray_saint_michel_parc_extension__u1.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__rosemont_la_petite_patrie__u3.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__rosemont_la_petite_patrie__u2.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__rosemont_la_petite_patrie__u1.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__le_plateau_mont_royal__u3.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__le_plateau_mont_royal__u2.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__le_plateau_mont_royal__u1.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__ahuntsic_cartierville__u2.json",
        r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\assets\waypoints\waypoints_agent__ahuntsic_cartierville__u1.json",
    ]
    agent_files = [p for p in explicit_candidates if os.path.isfile(p)]

if not agent_files:
    raise RuntimeError("No waypoint agent JSONs found. Check AGENTS_GLOB or explicit list.")

lines, pts = [], []
for fp in agent_files:
    with open(fp, "r", encoding="utf-8") as jf:
        data = json.load(jf)
    wps = [(wp["x"], wp["y"]) for wp in data["waypoints"]]
    if len(wps) >= 2:
        lines.append(LineString(wps))
    pts.extend(wps)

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

g_wp = gpd.GeoDataFrame(geometry=[Point(x,y) for x,y in pts], crs=RASTER_CRS)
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
    WANT_PLOT = True
    if WANT_PLOT:
        show_plot()
