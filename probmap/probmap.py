# -*- coding: utf-8 -*-
"""
Thermal probability map, four Montreal boroughs, time-agnostic.
Aligned to land-cover raster CRS. Spatial CV with adaptive K.
Now also saves per-cell CSV with region names and a per-region summary CSV.
"""

import os, json, math, warnings, unicodedata
from typing import Tuple, List
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import rasterio.features
import rasterio.transform
import pyproj
from shapely.geometry import box
from shapely.ops import transform as shapely_transform

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    brier_score_loss, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.isotonic import IsotonicRegression
from joblib import dump

import plotly.graph_objs as go
import plotly.io as pio
warnings.filterwarnings("ignore", category=RuntimeWarning)

# -------------------------------
# PATHS
# -------------------------------
LANDCOVER_TIF = r"C:\code\baseline\files\landcover-2020-classification.tif"
REGION_GEOJSON = r"C:\code\baseline\files\limites-administratives-agglomeration-nad83.geojson"
THERMALS_CSV = r"C:\code\baseline\files\synthetic_output\synthetic_thermal_data_20yr_landcover.csv"
OUT_DIR = r"C:\code\baseline\probmap_files\assets"

# -------------------------------
# SETTINGS
# -------------------------------
GRID_RES_M = 100.0
K_BLOCKS_INIT = 6
CALIBRATE = True

# --- PATCH: extra settings ---
EVENTS_CRS = None  # e.g., "EPSG:32188" or "EPSG:26918". If None, fall back to gdf_all.crs
BORDER_EPS_M = 0.5 * GRID_RES_M  # 50 m pad

# --- HOTSPOT SELECTION CONTROLS ---
# Controls for selecting spaced hotspots per region and suppressing elsewhere
HOTSPOTS_MIN_PER_REGION = 2
HOTSPOTS_MAX_PER_REGION = 12  # allow more in larger regions
HOTSPOTS_TOTAL = 36           # total hotspots across all regions (area-weighted)
HOTSPOT_MIN_SPACING_M   = 700.0     # stricter global separation between centers
HOTSPOT_RANDOM_ALPHA    = 6.0       # higher = bias more to high-prob cells
HOTSPOT_RANDOM_SEED     = 42        # set None for fully random
SUPPRESS_FACTOR_OUTSIDE = 0.05      # legacy; not used when capping
OUTSIDE_MAX_CAP = 0.5               # cap non-hotspot probabilities to <= 0.5
# Aggregation cell size for hotspot picking (600 m blocks over 100 m grid)
AGG_HOTSPOT_CELL_M = 600.0

# --- CIRCULAR HOTSPOTS ---
# Circle radius: pick equal-area to a 600m x 600m square (≈338.6 m), or set your own.
HOTSPOT_RADIUS_M = math.sqrt((AGG_HOTSPOT_CELL_M ** 2) / math.pi)  # ≈338.6

# --- Dynamic target region support ---
# We allow overriding the static borough list using the coverage planner's
# planning JSON (waypoints_planning.json) so that probability map generation
# and coverage planning are always aligned.
DEFAULT_TARGET_NAMES = [
    "Ahuntsic-Cartierville",
    "Villeray-Saint-Michel-Parc-Extension",
    "Rosemont-La Petite-Patrie",
    "Le Plateau-Mont-Royal",
]

WAYPOINTS_PLANNING_PATH = r"C:\code\baseline\assets\waypoints\waypoints_planning.json"

def load_target_names():
    p = WAYPOINTS_PLANNING_PATH
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                plan = json.load(f)
            sel = plan.get("cluster_summary", {}).get("selected_boroughs")
            if isinstance(sel, list) and sel:
                print(f"[regions] Using {len(sel)} selected boroughs from planning JSON.")
                return sel
        except Exception as e:
            print(f"[warn] failed to load planning JSON regions ({e}); trying directory aggregation…")
    # Fallback: aggregate unique region names from individual agent files in directory
    way_dir = os.path.dirname(p) if os.path.splitext(p)[1] else p
    try:
        names = set()
        for fn in os.listdir(way_dir):
            if not fn.lower().startswith("waypoints_agent__") or not fn.lower().endswith(".json"):
                continue
            fp = os.path.join(way_dir, fn)
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Optional: pre-embedded region list
            meta = data.get("mission_info", {})
            region = meta.get("region") or meta.get("borough")
            if region:
                names.add(str(region))
        if names:
            print(f"[regions] Using {len(names)} regions inferred from agent JSON metadata.")
            return sorted(names)
    except Exception as e:
        print(f"[warn] directory aggregation failed ({e})")
    print("[regions] Using default target borough list (no planning info).")
    return DEFAULT_TARGET_NAMES

TARGET_NAMES = load_target_names()

# -------------------------------
# HELPERS
# -------------------------------
def ensure_dir(path: str): os.makedirs(path, exist_ok=True)

def norm_txt(x: str) -> str:
    x = unicodedata.normalize("NFKD", str(x))
    x = "".join(ch for ch in x if not unicodedata.combining(ch))
    return x.strip().lower()

def choose_name_col(gdf: gpd.GeoDataFrame) -> str:
    for c in ["NOM","name","NOM_OFF","NOM_ABR","borough","arrond"]:
        if c in gdf.columns: return c
    for c in gdf.columns:
        if gdf[c].dtype == object: return c
    raise ValueError("No name-like column in GeoJSON.")

def filter_four_boroughs(gdf_all: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    name_col = choose_name_col(gdf_all)
    wanted = {norm_txt(n) for n in TARGET_NAMES}
    sel = gdf_all[gdf_all[name_col].apply(lambda v: norm_txt(v) in wanted)].copy()
    if sel.empty:
        raise ValueError("Could not match target borough names in GeoJSON.")
    return sel

def make_grid_over_bounds(bounds, grid_res: float):
    min_x, min_y, max_x, max_y = bounds
    ox = math.floor(min_x / grid_res) * grid_res
    oy = math.ceil(max_y / grid_res) * grid_res
    gw = int(math.ceil((max_x - ox) / grid_res))
    gh = int(math.ceil((oy - min_y) / grid_res))
    affine = rasterio.Affine(grid_res, 0.0, ox, 0.0, -grid_res, oy)
    return affine, gw, gh

def event_rows_cols(east, north, affine):
    # CORRECT order from rasterio: (rows, cols)
    rows, cols = rasterio.transform.rowcol(affine, east, north)
    return np.asarray(rows), np.asarray(cols)

def sample_landcover_at_centers(lc_ds, affine, gw: int, gh: int) -> np.ndarray:
    xs = affine.c + (np.arange(gw) + 0.5) * affine.a
    ys = affine.f + (np.arange(gh) + 0.5) * affine.e
    X, Y = np.meshgrid(xs, ys)
    coords = np.column_stack([X.ravel(), Y.ravel()])

    vals = []
    for i in range(0, len(coords), 8192):
        chunk = coords[i:i+8192]
        # returns list of arrays; take first band
        got = [v[0] if v is not None else np.nan for v in lc_ds.sample(chunk, indexes=1)]
        vals.extend(got)

    arr = np.array(vals, dtype=float)
    # mark true nodata as NaN; do NOT coerce to 0
    if lc_ds.nodata is not None:
        arr[arr == lc_ds.nodata] = np.nan
    return arr.reshape((gh, gw))

def build_labels_presence(rows, cols, gh, gw):
    mask = (rows >= 0) & (rows < gh) & (cols >= 0) & (cols < gw)
    rows, cols = rows[mask], cols[mask]
    lab = np.zeros((gh, gw), dtype=np.uint8)
    if len(rows) > 0:
        np.add.at(lab, (rows, cols), 1)
        lab[lab > 0] = 1
    return lab

def grid_centers_xy(affine, gw, gh):
    xs = affine.c + (np.arange(gw) + 0.5) * affine.a
    ys = affine.f + (np.arange(gh) + 0.5) * affine.e
    return np.meshgrid(xs, ys)

def make_spatial_blocks(gh: int, gw: int, k: int) -> np.ndarray:
    r_blocks = np.floor(np.linspace(0, k, gh, endpoint=False)).astype(int)
    c_blocks = np.floor(np.linspace(0, k, gw, endpoint=False)).astype(int)
    Rb, Cb = np.meshgrid(c_blocks, r_blocks)
    return (Rb + k * Cb).astype(int)

def safe_onehot_encoder():
    try: return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError: return OneHotEncoder(handle_unknown="ignore", sparse=False)

def save_fig(fig: go.Figure, out_dir: str, name: str):
    pio.write_html(fig, file=os.path.join(out_dir, name), include_plotlyjs="cdn", auto_open=False)

# -------------------------------
# MAIN
# -------------------------------
def main():
    ensure_dir(OUT_DIR)

    # Load region polygons and landcover
    gdf_all = gpd.read_file(REGION_GEOJSON)
    gdf4 = filter_four_boroughs(gdf_all)

    lc_ds = rasterio.open(LANDCOVER_TIF)
    raster_crs = lc_ds.crs

    # Reproject four-borough polygons to raster CRS
    gdf4_r = gdf4.to_crs(raster_crs) if gdf4.crs != raster_crs else gdf4
    # Use the same name column from the reprojected regions everywhere
    name_col = choose_name_col(gdf4_r)  # set once, reuse everywhere
    region_union_r = gdf4_r.unary_union

    # Bounds intersection with landcover
    rb = gdf4_r.total_bounds
    lb = lc_ds.bounds
    min_x = max(rb[0], lb.left); min_y = max(rb[1], lb.bottom)
    max_x = min(rb[2], lb.right); max_y = min(rb[3], lb.top)
    
    # --- PATCH: safer padding ---
    EPS = BORDER_EPS_M
    min_x -= EPS; min_y -= EPS; max_x += EPS; max_y += EPS
    
    # Get initial grid size
    affine, gw, gh = make_grid_over_bounds((min_x, min_y, max_x, max_y), GRID_RES_M)
    
    # Add a margin for safety
    gw = max(gw + 2, 150)  # Based on debug output
    gh = max(gh + 2, 150)  # Based on debug output

    # Load thermals CSV (assume easting/northing in GeoJSON CRS unless specified)
    df = pd.read_csv(THERMALS_CSV, parse_dates=["timestamp_utc"])
    src_crs_events = gdf_all.crs if gdf_all.crs is not None else raster_crs

    # --- PATCH: explicit event CRS handling ---
    # Choose source CRS for events: explicit > polygon CRS > raster CRS
    src_crs_events = pyproj.CRS.from_user_input(EVENTS_CRS) if EVENTS_CRS else (gdf_all.crs or raster_crs)

    if str(src_crs_events) != str(raster_crs):
        to_raster = pyproj.Transformer.from_crs(src_crs_events, raster_crs, always_xy=True).transform
        ex, ey = to_raster(df["easting"].values, df["northing"].values)
        ex = np.asarray(ex); ey = np.asarray(ey)
    else:
        ex = df["easting"].values
        ey = df["northing"].values

    # keep events inside or touching union (as you had)
    events_gdf_r = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(ex, ey), crs=raster_crs)
    inside_events_mask = events_gdf_r.within(region_union_r) | events_gdf_r.touches(region_union_r)
    events_gdf_r = events_gdf_r.loc[inside_events_mask].copy()
    # Build labels from the filtered events only
    ex = events_gdf_r.geometry.x.to_numpy()
    ey = events_gdf_r.geometry.y.to_numpy()

    # === CLEAN INPUT THERMALS PER REGION (robust) ===
    # Create output directory in thermal_data_results instead
    in_by_region_dir = os.path.join(os.path.dirname(THERMALS_CSV), "input_thermals_by_region")
    ensure_dir(in_by_region_dir)

    # 0) Ensure output directory exists and is clean
    ensure_dir(OUT_DIR)
    ensure_dir(in_by_region_dir)

    # 1) Put regions & points in the SAME CRS (land-cover CRS)
    gdf4_r = gdf4.to_crs(lc_ds.crs) if gdf4.crs != lc_ds.crs else gdf4
    events_r = events_gdf_r.to_crs(lc_ds.crs) if events_gdf_r.crs != lc_ds.crs else events_gdf_r

    # 1) Keep points that fall inside ANY of the four regions
    union4 = gdf4_r.unary_union
    events_r = events_r.loc[events_r.within(union4) | events_r.touches(union4)].copy()
    events_r.reset_index(drop=True, inplace=True)

    # 2) Attach region name; use 'covers' so border cells are included
    name_col = choose_name_col(gdf4_r)
    gdf_names = gdf4_r[[name_col, "geometry"]].copy()
    gdf_names = gdf_names.rename(columns={name_col: "region_name"}).reset_index(drop=True)

    # Print debug info before join
    print("\nDEBUG - Before spatial join:")
    print(f"Events points: {len(events_r)}")
    print(f"Region geometries: {len(gdf_names)}")
    print(f"Target regions: {TARGET_NAMES}")

    # Spatial join without suffix confusion
    # --- PATCH: join events to region name using border-inclusive relation
    thermals_with_region = gpd.sjoin(
        events_r,
        gdf_names[["region_name", "geometry"]],
        how="inner",
        predicate="covered_by"   # instead of "within"
    ).reset_index(drop=True)
    # Fail fast if no events join to regions
    if thermals_with_region.empty:
        raise RuntimeError(
            "No event points inside target regions after CRS alignment/join. "
            "Set EVENTS_CRS correctly and verify region names."
        )
    
    print("\nDEBUG - After spatial join:")
    print("Columns:", thermals_with_region.columns.tolist())
    print(f"Points after join: {len(thermals_with_region)}")
    
    # Clean up columns
    if "region_name_right" in thermals_with_region.columns:
        thermals_with_region = thermals_with_region.rename(columns={"region_name_right": "region_name"})
    # Drop any old/duplicate region name columns
    for col in thermals_with_region.columns:
        if col != "region_name" and "region_name" in col:
            thermals_with_region = thermals_with_region.drop(columns=[col])
    
    print("\nDEBUG - After cleanup:")
    print("Final columns:", thermals_with_region.columns.tolist())
    print("Unique regions:", thermals_with_region["region_name"].unique().tolist())

    # 3) Keep only the four targets (exact names in TARGET_NAMES)
    wanted = set(TARGET_NAMES)
    thermals_with_region = thermals_with_region[thermals_with_region["region_name"].isin(wanted)].copy()

    # 4) Add raster CRS XY + grid row/col (so you can verify alignment)
    thermals_with_region["easting_raster"]  = thermals_with_region.geometry.x
    thermals_with_region["northing_raster"] = thermals_with_region.geometry.y
    rows_ev_in, cols_ev_in = event_rows_cols(
        thermals_with_region["easting_raster"].values,
        thermals_with_region["northing_raster"].values,
        affine
    )
    thermals_with_region["grid_row"] = rows_ev_in
    thermals_with_region["grid_col"] = cols_ev_in

    # 5) Build a clean table (keep only columns that actually exist)
    base_keep = []
    for c in ["timestamp_utc","easting","northing","intensity","source_id"]:
        if c in thermals_with_region.columns: base_keep.append(c)

    clean_cols = base_keep + ["easting_raster","northing_raster","grid_row","grid_col","region_name"]
    clean_df = thermals_with_region[clean_cols].sort_values(
        ["region_name","timestamp_utc"] if "timestamp_utc" in clean_cols else ["region_name"]
    ).reset_index(drop=True)

    # 6) Save master + per-region CSVs
    master_csv = os.path.join(in_by_region_dir, "input_thermals_all_four_regions.csv")
    clean_df.to_csv(master_csv, index=False)

    def slug(s: str) -> str:
        s = unicodedata.normalize("NFKD", s)
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        return s.replace("/", "_").replace(" ", "_").lower()

    for rname, sub in clean_df.groupby("region_name", sort=True):
        sub.to_csv(os.path.join(in_by_region_dir, f"input_thermals_{slug(rname)}.csv"), index=False)

    # 7) Hard diagnostics — PROVE coverage per region
    print("\n[input export] Per-region thermal counts:")
    diag = []
    for rname in TARGET_NAMES:
        n = int((clean_df["region_name"] == rname).sum())
        n_valid_grid = int(((clean_df["region_name"] == rname) &
                          (clean_df["grid_row"] >= 0) & (clean_df["grid_col"] >= 0)).sum())
        diag.append((rname, n, n_valid_grid))
    for rname, n, n_valid in diag:
        print(f"  {rname:35s} -> points: {n:4d} | on-grid: {n_valid:4d}")

    print(f"\n[input export] Master file: {master_csv}")
    print("[input export] Region files:")
    for rname in sorted(clean_df['region_name'].unique()):
        print("   -", rname, f"-> input_thermals_{slug(rname)}.csv")
    # === END CLEAN INPUT THERMALS PER REGION ===
    # === END PATCH ===

    # Labels on grid
    rows_ev, cols_ev = event_rows_cols(ex, ey, affine)
    
    # Sanity checks for grid coverage
    print("\nGrid coverage sanity check:")
    print(f"rows: {rows_ev.min()}..{rows_ev.max()} (max allowed: {gh-1})")
    print(f"cols: {cols_ev.min()}..{cols_ev.max()} (max allowed: {gw-1})")
    print("off-grid events:",
          int(((rows_ev<0)|(rows_ev>=gh)|(cols_ev<0)|(cols_ev>=gw)).sum()))
    
    label_map = build_labels_presence(rows_ev, cols_ev, gh, gw)

    # Landcover and validity (NaN = nodata)
    lc_map = sample_landcover_at_centers(lc_ds, affine, gw, gh)
    # Treat land-cover code 0 as nodata (common in classified rasters)
    MANUAL_LC_NODATA = {0}
    lc_valid = np.isfinite(lc_map) & (~np.isin(lc_map, list(MANUAL_LC_NODATA)))

    # Centers and region mask (include border cells)
    Xc, Yc = grid_centers_xy(affine, gw, gh)
    centers_gdf_r = gpd.GeoDataFrame(
        {"row": np.repeat(np.arange(gh), gw),
         "col": np.tile(np.arange(gw), gh),
         "x_center": Xc.ravel(), "y_center": Yc.ravel()},
        geometry=gpd.points_from_xy(Xc.ravel(), Yc.ravel()),
        crs=raster_crs
    )
    in_region = centers_gdf_r.covered_by(region_union_r).values.reshape(gh, gw)

    # Keep only valid cells inside region
    keep_mask = (in_region & lc_valid).ravel()

    # Features and labels
    features = pd.DataFrame({
        "x_m": Xc.ravel()[keep_mask],
        "y_m": Yc.ravel()[keep_mask],
        "land_cover_code": lc_map.ravel()[keep_mask].astype(int)
    })
    y = label_map.ravel().astype(int)[keep_mask]
    # Guard against no positives after filtering
    if y.sum() == 0:
        raise RuntimeError(
            "No positive (presence) cells after region/landcover masking. "
            "Check EVENTS_CRS, region clip, grid extent, and land-cover nodata."
        )

    # QA: positives per region on kept grid cells before training
    try:
        idx_keep_pre = np.where(keep_mask)[0]
        cells_for_qa = centers_gdf_r.iloc[idx_keep_pre][["row","col","x_center","y_center","geometry"]].copy()
        cells_for_qa["thermal_occurrence"] = y.astype(int)
        qa_join = gpd.sjoin(cells_for_qa, gdf4_r[[name_col, "geometry"]], how="left", predicate="covered_by")
        qa_join = qa_join.rename(columns={name_col: "region_name"})
        pos_by_region = qa_join.groupby("region_name")["thermal_occurrence"].sum().fillna(0).astype(int)
        print("[QA] positives per region (pre-train):\n", pos_by_region)
    except Exception as e:
        print("[QA] positives per region (pre-train) failed:", e)

    # Spatial CV blocks over kept cells
    def build_blocks(k: int):
        blocks_full = make_spatial_blocks(gh, gw, k)
        idx_keep = np.where(keep_mask)[0]
        kr = idx_keep // gw
        kc = idx_keep % gw
        return blocks_full[kr, kc], idx_keep

    pre = ColumnTransformer([
        ("num", StandardScaler(), ["x_m", "y_m"]),
        ("cat", safe_onehot_encoder(), ["land_cover_code"]),
    ])
    clf = GradientBoostingClassifier(
        loss="log_loss", max_depth=4, n_estimators=500, learning_rate=0.06,
        subsample=0.8, random_state=42
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    cv_summary = None
    for K in range(K_BLOCKS_INIT, 1, -1):
        block_ids, idx_keep = build_blocks(K)
        folds = np.unique(block_ids)
        y_true_all, y_prob_all = [], []
        used, skipped = [], []
        for b in folds:
            test_m = (block_ids == b)
            train_m = ~test_m
            y_tr = y[train_m]
            if np.unique(y_tr).size < 2:
                skipped.append(int(b)); continue
            model = pipe.fit(features.loc[train_m], y_tr)
            y_prob = model.predict_proba(features.loc[test_m])[:, 1]
            y_true_all.append(y[test_m]); y_prob_all.append(y_prob); used.append(int(b))
        if len(used) == 0:
            continue
        y_true_all = np.concatenate(y_true_all); y_prob_all = np.concatenate(y_prob_all)
        iso = None
        if CALIBRATE:
            iso = IsotonicRegression(out_of_bounds="clip").fit(y_prob_all, y_true_all)
            y_prob_all = iso.predict(y_prob_all)
        thr = 0.5
        y_pred_all = (y_prob_all >= thr).astype(int)
        cv_summary = {
            "AUC_ROC": float(roc_auc_score(y_true_all, y_prob_all)),
            "AUC_PR": float(average_precision_score(y_true_all, y_prob_all)),
            "BrierScore": float(brier_score_loss(y_true_all, y_prob_all)),
            "Accuracy@0.5": float(accuracy_score(y_true_all, y_pred_all)),
            "Precision@0.5": float(precision_score(y_true_all, y_pred_all, zero_division=0)),
            "Recall@0.5": float(recall_score(y_true_all, y_pred_all, zero_division=0)),
            "F1@0.5": float(f1_score(y_true_all, y_pred_all, zero_division=0)),
            "Threshold": thr,
            "Folds_total": int(len(folds)),
            "Folds_used": int(len(used)),
            "Folds_skipped_single_class_train": skipped,
            "K_blocks_effective": int(K),
        }
        cv_data = (y_true_all, y_prob_all, iso, idx_keep)
        break

    if cv_summary is None:
        raise RuntimeError("All CV folds single-class. Increase GRID_RES_M or verify events coverage.")

    # Final model and calibrated probabilities on ALL kept cells
    final_model = pipe.fit(features, y)
    ensure_dir(OUT_DIR)
    dump(final_model, os.path.join(OUT_DIR, "thermal_presence_model_4boroughs.joblib"))
    if cv_data[2] is not None:
        dump(cv_data[2], os.path.join(OUT_DIR, "calibrator_isotonic.joblib"))

    y_prob_full = final_model.predict_proba(features)[:, 1]
    if cv_data[2] is not None:
        y_prob_full = cv_data[2].predict(y_prob_full)

    # --- PATCH 1: guarantee probability range and report summary ---
    # force valid range
    y_prob_full = np.clip(y_prob_full, 0.0, 1.0)

    # quick sanity print
    print(f"[prob sanity] min={float(np.min(y_prob_full)):.3f}, "
          f"max={float(np.max(y_prob_full)):.3f}, "
          f"mean={float(np.mean(y_prob_full)):.3f}, "
          f"std={float(np.std(y_prob_full)):.3f}")

    # Rehydrate to 2D map with NaN outside kept cells
    prob_flat = np.full(gw * gh, np.nan, dtype=float)
    idx_keep = np.where(keep_mask)[0]
    prob_flat[idx_keep] = y_prob_full
    prob_map_2d = prob_flat.reshape((gh, gw))

    # ---------------- CSV OUTPUTS (per cell + per region) ----------------
    # Region name for each kept cell via spatial join
    cells_gdf = centers_gdf_r.iloc[idx_keep].copy()  # kept centers only
    # Per-cell export
    cells_gdf["land_cover_code"] = lc_map.ravel()[keep_mask].astype(int)  # <-- moved .astype(int)
    cells_gdf["label"] = y.astype(int)                      # 0/1 presence
    cells_gdf["probability"] = y_prob_full.astype(float)

    # add region name (join in raster CRS)
    gdf_names = gdf4_r[[name_col, "geometry"]].copy()
    # join kept cells to regions
    cells_with_region = gpd.sjoin(cells_gdf, gdf4_r[[name_col, "geometry"]], how="left", predicate="covered_by")
    cells_with_region.rename(columns={name_col: "region_name"}, inplace=True)

    # --- PATCH A: rename label column and write CSVs with English-only terms ---
    # Rename label to thermal_occurrence
    cells_with_region = cells_with_region.rename(columns={"label": "thermal_occurrence"})

    # Write per-cell CSV
    per_cell_cols = ["row","col","x_center","y_center","land_cover_code","thermal_occurrence","probability","region_name"]
    cells_with_region[per_cell_cols].to_csv(
        os.path.join(OUT_DIR, "grid_probabilities_4boroughs.csv"), index=False
    )

    # Per-region summary CSV (no French terms)
    region_summary = (
        cells_with_region
          .groupby("region_name")["probability"]
          .agg(count="size", mean="mean", std="std", min="min", max="max")
          .reset_index()
          .sort_values("mean", ascending=False)
    )
    region_summary.to_csv(os.path.join(OUT_DIR, "grid_probabilities_by_region.csv"), index=False)
    
    # Additional region coverage check
    print("\nRegion coverage check:")
    print(cells_with_region.groupby("region_name")["y_center"].count())
    # --- END PATCH A ---

    # --- PATCH 2: plotting with fixed 0–1 scale and transparent NaNs ---

    def heatmap_prob(z2d, title, outfile):
        fig = go.Figure(go.Heatmap(
            z=np.flipud(z2d),
            zmin=0.0, zmax=1.0,                 # <- lock color scale
            colorscale="Viridis",
            colorbar=dict(title="Thermal probability"),
            showscale=True
        ))
        # make NaNs transparent so only valid cells paint
        fig.update_traces(colorbar=dict(len=1.0), hovertemplate="p=%{z:.3f}<extra></extra>")\
           .update_traces(connectgaps=False)

        x0 = affine.c; x1 = affine.c + affine.a * z2d.shape[1]
        y0 = affine.f; y1 = affine.f + affine.e * z2d.shape[0]
        fig.update_layout(
            title=title,
            xaxis_title=f"X (m) [{int(x0)}..{int(x1)}]",
            yaxis_title=f"Y (m) [{int(y1)}..{int(y0)}]"
        )
        save_fig(fig, OUT_DIR, outfile)

    # overall map
    heatmap_prob(prob_map_2d, "Thermal Probability Map (four regions, fixed 0–1 scale)",
                 "probability_heatmap_4boroughs.html")

    # per-region maps
    for idx, b in gdf4_r.iterrows():
        region_name = str(gdf4_r.loc[idx, name_col])
        # per-region masks for maps
        mask_region = centers_gdf_r.covered_by(b.geometry).values.reshape(gh, gw)
        z_region = np.where(mask_region, prob_map_2d, np.nan)
        heatmap_prob(z_region, f"Thermal Probability – {region_name}",
                     f"probability_heatmap_{norm_txt(region_name).replace(' ','_').replace('/','_')}.html")
    # --- END PATCH 2 ---

    # ---------------- Save maps and reports ----------------
    # NumPy
    np.save(os.path.join(OUT_DIR, "prob_map_4boroughs.npy"), prob_map_2d)

    # GeoTIFF
    profile = {
        "driver": "GTiff", "height": gh, "width": gw, "count": 1,
        "dtype": "float32", "crs": raster_crs, "transform": affine,
        "nodata": np.float32(np.nan), "compress": "LZW"
    }
    with rasterio.open(os.path.join(OUT_DIR, "prob_map_4boroughs.tif"), "w", **profile) as dst:
        dst.write(prob_map_2d.astype("float32"), 1)

    # Plateau sanity
    plateau = "Le Plateau-Mont-Royal"
    poly = gdf4_r[name_col] == plateau
    poly_geom = gdf4_r.loc[poly, "geometry"].iloc[0]
    mask_plateau = centers_gdf_r.covered_by(poly_geom).values.reshape(gh, gw)
    vals = prob_map_2d[mask_plateau]
    print("[QA] Plateau cells: kept=", np.isfinite(vals).sum(), "masked=", np.isnan(vals).sum(),
          "mean_prob=", np.nanmean(vals))

    # Metadata
    meta = {
        "grid_resolution_m": GRID_RES_M,
        "affine_gdal": list(affine.to_gdal()),
        "raster_crs": str(raster_crs),
        "shape_rc": list(prob_map_2d.shape),
        "description": "Thermal presence probability per cell (time-agnostic) for selected borough cluster.",
        "regions": TARGET_NAMES,
        "hotspot_radius_m": float(HOTSPOT_RADIUS_M),
        "grid_bounds_xy": {
            "min_x": float(affine.c),
            "max_x": float(affine.c + affine.a * prob_map_2d.shape[1]),
            "max_y": float(affine.f),
            "min_y": float(affine.f + affine.e * prob_map_2d.shape[0])
        },
        "cv_summary": cv_summary
    }
    with open(os.path.join(OUT_DIR, "metadata_4boroughs.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ---------------- 600 m aggregation for hotspot picking ----------------
    # Tag each kept 100 m cell with its 600 m block indices
    F = int(round(AGG_HOTSPOT_CELL_M / GRID_RES_M))
    cells_with_region["r600"] = (cells_with_region["row"] // F).astype(int)
    cells_with_region["c600"] = (cells_with_region["col"] // F).astype(int)

    # Aggregate per 600 m cell: take max probability and compute block center
    agg = (
        cells_with_region
        .groupby(["region_name", "r600", "c600"], as_index=False)
        .agg(
            prob_max=("probability", "max"),
            prob_mean=("probability", "mean"),
            x_center_600m=("x_center", "mean"),
            y_center_600m=("y_center", "mean"),
        )
    )

    # ---- circular hotspots selection with global no-overlap spacing ----
    # Compute area-weighted hotspot quotas per region
    areas = gdf4_r[[name_col, "geometry"]].copy()
    areas["area_m2"] = areas.geometry.area
    area_by_region = dict(zip(areas[name_col].astype(str), areas["area_m2"].to_numpy()))
    region_names_sorted = sorted(area_by_region.keys(), key=lambda n: area_by_region[n], reverse=True)

    total_area = float(sum(area_by_region.values())) or 1.0
    cap_by_region = {r: int((agg[agg["region_name"] == r]).shape[0]) for r in region_names_sorted}

    quotas = {}
    raw = {r: (area_by_region[r] / total_area) * HOTSPOTS_TOTAL for r in region_names_sorted}
    for r in region_names_sorted:
        q = int(round(raw[r]))
        q = max(HOTSPOTS_MIN_PER_REGION, min(q, HOTSPOTS_MAX_PER_REGION, cap_by_region.get(r, 0)))
        quotas[r] = q
    for r in region_names_sorted:
        if quotas[r] == 0 and cap_by_region.get(r, 0) > 0:
            quotas[r] = 1

    def sum_q(qd):
        return int(sum(qd.values()))

    def available_capacity(r):
        return max(0, min(HOTSPOTS_MAX_PER_REGION, cap_by_region.get(r, 0)) - quotas[r])

    while sum_q(quotas) > HOTSPOTS_TOTAL:
        for r in sorted(region_names_sorted, key=lambda n: area_by_region[n]):
            if quotas[r] > HOTSPOTS_MIN_PER_REGION:
                quotas[r] -= 1
                if sum_q(quotas) <= HOTSPOTS_TOTAL:
                    break
        else:
            break

    while sum_q(quotas) < HOTSPOTS_TOTAL:
        for r in sorted(region_names_sorted, key=lambda n: area_by_region[n], reverse=True):
            if available_capacity(r) > 0:
                quotas[r] += 1
                if sum_q(quotas) >= HOTSPOTS_TOTAL:
                    break
        else:
            break

    R = float(HOTSPOT_RADIUS_M)
    min_spacing = max(HOTSPOT_MIN_SPACING_M, 2.0 * R)
    rng = np.random.default_rng(HOTSPOT_RANDOM_SEED) if HOTSPOT_RANDOM_SEED is not None else np.random.default_rng()

    region_cands = {}
    for rname, sub in agg.groupby("region_name"):
        c = sub.sort_values("prob_max", ascending=False).reset_index(drop=True).copy()
        region_cands[rname] = c

    picked_rows = []
    picked_pts = []
    remaining = quotas.copy()

    def far_enough_from_all(x, y, d2_min):
        for px, py in picked_pts:
            if (x-px)*(x-px) + (y-py)*(y-py) < d2_min:
                return False
        return True

    d2_min = float(min_spacing * min_spacing)
    relax_steps = 0
    max_relax = 3

    while sum(remaining.values()) > 0:
        added = 0
        for r in sorted([k for k in remaining.keys() if remaining[k] > 0], key=lambda n: remaining[n], reverse=True):
            cand = region_cands.get(r)
            if cand is None or cand.empty:
                remaining[r] = 0
                continue
            dx = cand["x_center_600m"].to_numpy(); dy = cand["y_center_600m"].to_numpy()
            ok = np.array([far_enough_from_all(x, y, d2_min) for x, y in zip(dx, dy)])
            cand_ok = cand.loc[ok].reset_index(drop=True)
            if cand_ok.empty:
                continue
            w = np.power(np.clip(cand_ok["prob_max"].to_numpy(), 1e-9, 1.0), HOTSPOT_RANDOM_ALPHA)
            w = w / w.sum()
            i = int(rng.choice(len(cand_ok), p=w))
            row = cand_ok.iloc[i]
            picked_rows.append(row)
            picked_pts.append((float(row["x_center_600m"]), float(row["y_center_600m"])))
            # remove the picked from regional candidates
            drop_idx = cand.index[cand["x_center_600m"].eq(row["x_center_600m"]) & cand["y_center_600m"].eq(row["y_center_600m"])].tolist()
            if drop_idx:
                region_cands[r] = cand.drop(index=drop_idx).reset_index(drop=True)
            remaining[r] -= 1
            added += 1
            if sum(remaining.values()) == 0:
                break
        if added == 0:
            if relax_steps >= max_relax:
                break
            min_spacing *= 0.9
            d2_min = float(min_spacing * min_spacing)
            relax_steps += 1

    hotspots_sel = pd.DataFrame(picked_rows)
    if not hotspots_sel.empty:
        hotspots_sel = hotspots_sel.assign(region_name=hotspots_sel["region_name"]).reset_index(drop=True)
    else:
        hotspots_sel = pd.DataFrame(columns=["region_name","prob_max","prob_mean","x_center_600m","y_center_600m"])  # empty

    counts = hotspots_sel.groupby("region_name").size().to_dict() if not hotspots_sel.empty else {}
    print("[hotspots] quotas:", quotas)
    print("[hotspots] selected per region:", counts)

    # Include explicit radius column for downstream consumers
    if not hotspots_sel.empty and "radius_m" not in hotspots_sel.columns:
        hotspots_sel["radius_m"] = float(HOTSPOT_RADIUS_M)
    hotspots_sel.to_csv(os.path.join(OUT_DIR, "hotspots_circles_SELECTED.csv"), index=False)
    # Duplicate to alternate location (legacy/simulator fallback)
    try:
        alt_copy = os.path.join(os.path.dirname(OUT_DIR), "hotspots_circles_SELECTED.csv")
        hotspots_sel.to_csv(alt_copy, index=False)
    except Exception as e:
        print(f"[warn] could not duplicate hotspot CSV: {e}")
    # Apply circular mask suppression
    # We have 100m cell centers in cells_with_region["x_center","y_center"]
    prob_new = cells_with_region["probability"].to_numpy()
    in_circle_any = np.zeros(len(cells_with_region), dtype=bool)

    for _, h in hotspots_sel.iterrows():
        rmask = (cells_with_region["region_name"] == h["region_name"]).to_numpy()
        dx = cells_with_region.loc[rmask, "x_center"].to_numpy() - float(h["x_center_600m"])
        dy = cells_with_region.loc[rmask, "y_center"].to_numpy() - float(h["y_center_600m"])
        inside = (dx*dx + dy*dy) <= (R*R)
        idx_local = np.where(rmask)[0]
        in_circle_any[idx_local[inside]] = True

    cells_with_region["probability_hot"] = np.where(
        in_circle_any, prob_new, np.minimum(prob_new, OUTSIDE_MAX_CAP)
    )

    # Rebuild 2D map for output
    prob_flat_hot = np.full(gw * gh, np.nan, dtype=float)
    prob_flat_hot[idx_keep] = cells_with_region["probability_hot"].to_numpy()
    prob_map_hot = prob_flat_hot.reshape((gh, gw))

    heatmap_prob(prob_map_hot,
                 "Thermal Probability (circular hotspots kept, others suppressed)",
                 "probability_heatmap_hotspots_circles.html")

    with rasterio.open(os.path.join(OUT_DIR, "prob_map_4boroughs_hotspots_circles.tif"), "w", **profile) as dst:
        dst.write(prob_map_hot.astype("float32"), 1)

    # Export hotspot circles as GeoJSON
    hs = gpd.GeoDataFrame(
        hotspots_sel[["region_name","prob_max","prob_mean","x_center_600m","y_center_600m"]].copy(),
        geometry=gpd.points_from_xy(hotspots_sel["x_center_600m"], hotspots_sel["y_center_600m"]),
        crs=raster_crs
    )
    hs["geometry"] = hs.buffer(R)
    hs.to_file(os.path.join(OUT_DIR, "hotspot_circles.geojson"), driver="GeoJSON")

    # Plots
    y_true_all, y_prob_all, _, _ = cv_data
    thr = cv_summary["Threshold"]
    y_pred_all = (y_prob_all >= thr).astype(int)

    def save(fig, name): save_fig(fig, OUT_DIR, name)

    cm = confusion_matrix(y_true_all, y_pred_all)
    fig_cm = go.Figure(go.Heatmap(z=cm, x=["Pred 0","Pred 1"], y=["True 0","True 1"],
                                  text=cm, texttemplate="%{text}", colorscale="Blues"))
    fig_cm.update_layout(title=f"Confusion Matrix @ {thr}")
    save(fig_cm, "confusion_matrix_4boroughs.html")

    fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"ROC (AUC={cv_summary['AUC_ROC']:.3f})"))
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance",
                                 line=dict(dash="dash")))
    fig_roc.update_layout(title=f"ROC (K={cv_summary['K_blocks_effective']}, used={cv_summary['Folds_used']}/{cv_summary['Folds_total']})",
                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    save(fig_roc, "roc_curve_4boroughs.html")

    prec, rec, _ = precision_recall_curve(y_true_all, y_prob_all)
    fig_pr = go.Figure(go.Scatter(x=rec, y=prec, mode="lines",
                                  name=f"PR (AUC={cv_summary['AUC_PR']:.3f})"))
    fig_pr.update_layout(title="Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
    save(fig_pr, "pr_curve_4boroughs.html")

    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(y_prob_all, bins) - 1
    cal_x, cal_y = [], []
    for b in range(10):
        m = (bin_ids == b)
        if m.sum() > 0:
            cal_x.append((bins[b]+bins[b+1])/2)
            cal_y.append(y_true_all[m].mean())
    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Ideal", line=dict(dash="dash")))
    fig_cal.add_trace(go.Scatter(x=cal_x, y=cal_y, mode="lines+markers", name="Model"))
    fig_cal.update_layout(title="Calibration", xaxis_title="Predicted probability", yaxis_title="Observed frequency")
    save(fig_cal, "calibration_4boroughs.html")

    ohe = final_model.named_steps["pre"].named_transformers_["cat"]
    cat_names = [f"lc_{i}" for i in range(len(ohe.categories_[0]))]
    feat_names = ["x_m","y_m"] + cat_names
    importances = final_model.named_steps["clf"].feature_importances_
    fig_imp = go.Figure(go.Bar(x=feat_names, y=importances))
    fig_imp.update_layout(title="Feature Importance", xaxis_title="Feature", yaxis_title="Importance")
    save(fig_imp, "feature_importance_4boroughs.html")



    with open(os.path.join(OUT_DIR, "metrics_4boroughs.json"), "w") as f:
        json.dump(cv_summary, f, indent=2)

    print("Done. Results in:", OUT_DIR)
    print(json.dumps(cv_summary, indent=2))

if __name__ == "__main__":
    main()