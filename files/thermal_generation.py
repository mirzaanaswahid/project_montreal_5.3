import os
import time
import json
import math
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import pyproj
from shapely.geometry import box
from shapely.ops import transform as shapely_transform


# ----------------------------
# Configs
# ----------------------------
@dataclass
class SyntheticGenConfig:
    geojson_path: str
    land_cover_path: str
    output_folder: str
    output_filename: str = "synthetic_thermal_data_20yr_landcover.csv"
    years: int = 20
    # No month/hour filtering in generation. Kept only for labeling.
    min_hour: int = 10
    max_hour: int = 18
    # Target count; if None, default = 6000 events/year * years (no time filters used)
    target_events: Optional[int] = None
    # Spatial rules
    min_dist_factor: float = 3.0
    recent_points_check: int = 50
    max_spatial_attempts: int = 200


@dataclass
class ProbMapConfig:
    csv_path: str
    geojson_path: str
    land_cover_path: str
    output_folder: str
    grid_resolution_m: float = 100.0


# ----------------------------
# Utilities
# ----------------------------
def _choose_region_by_area(gdf: gpd.GeoDataFrame, rnd) -> gpd.GeoSeries:
    total_area = gdf.geometry.area.sum()
    r = rnd.uniform(0, total_area)
    cum = 0.0
    for _, region in gdf.iterrows():
        a = float(region.geometry.area)
        cum += a
        if r <= cum:
            return region
    return gdf.iloc[-1]


def _random_point_in_polygon(poly, rnd):
    from shapely.geometry import Point
    min_x, min_y, max_x, max_y = poly.bounds
    while True:
        p = Point(rnd.uniform(min_x, max_x), rnd.uniform(min_y, max_y))
        if poly.contains(p):
            return p


def _sample_land_cover(dataset, xy_raster: Tuple[float, float]) -> int:
    try:
        gen = dataset.sample([xy_raster], indexes=1)
        val = next(gen)[0]
        if val == dataset.nodata:
            return 0
        return int(val)
    except Exception:
        return 0


def _get_season(month: int) -> str:
    if month in [6, 7, 8]:
        return "Summer"
    if month in [5, 9]:
        return "Spring/Fall"
    return "Off-Season"


def _get_time_of_day(hour: int, min_hour: int, max_hour: int) -> str:
    # Labels only. No filtering in generation.
    if min_hour <= hour < 12:
        return "Morning"
    if 12 <= hour < 16:
        return "Afternoon"
    if 16 <= hour < max_hour:
        return "Late Afternoon"
    return "Off-Hours"


# ----------------------------
# Generation
# ----------------------------
def _sample_thermal_properties(category: str, cat_table: Dict[str, Any], rnd) -> Tuple[float, float, float, float]:
    # cat_table[cat] = ([lift_min,max], [diam_min,max], [hgt_min,max], [dur_min,max], weight)
    p = cat_table[category]
    lift = rnd.uniform(p[0][0], p[0][1])
    diameter = rnd.uniform(p[1][0], p[1][1])
    height = rnd.uniform(p[2][0], p[2][1])
    duration = rnd.uniform(p[3][0], p[3][1])
    return lift, diameter, height, duration


def generate_synthetic_thermals(cfg: SyntheticGenConfig) -> str:
    """Generate thermals for cfg.years with NO month/hour filtering. Returns CSV path."""
    from datetime import datetime, timedelta
    import random

    os.makedirs(cfg.output_folder, exist_ok=True)
    out_csv = os.path.join(cfg.output_folder, cfg.output_filename)

    # Load boundaries and land cover
    gdf = gpd.read_file(cfg.geojson_path)
    src_crs_geo = gdf.crs or "EPSG:32188"
    gdf.crs = src_crs_geo
    lc_ds = rasterio.open(cfg.land_cover_path)
    src_crs_rst = lc_ds.crs

    transformer_geo_to_rst = None
    if src_crs_rst != src_crs_geo:
        transformer_geo_to_rst = pyproj.Transformer.from_crs(src_crs_geo, src_crs_rst, always_xy=True).transform

    # Thermal categories: [lift, diameter, height, duration, weight]
    thermal_categories = {
        "Weak": ([0.5, 1.5], [50, 150], [300, 1000], [5, 15], 0.4),
        "Medium": ([1.5, 3.0], [100, 300], [800, 2000], [10, 30], 0.35),
        "Strong": ([3.0, 5.0], [150, 400], [1500, 3000], [15, 45], 0.2),
        "Very Strong": ([5.0, 7.0], [150, 500], [2000, 4000], [20, 60], 0.05),
    }
    cat_names = list(thermal_categories.keys())
    cat_weights = [thermal_categories[c][4] for c in cat_names]

    # Land cover acceptance probabilities
    lc_prob = {
        1: 0.20, 2: 0.20, 5: 0.25, 6: 0.22, 8: 0.40, 10: 0.50,
        11: 0.30, 12: 0.40, 13: 0.35, 14: 0.10, 15: 0.70, 16: 0.75,
        17: 0.85, 18: 0.01, 19: 0.00, 0: 0.00, 'default': 0.1
    }

    # Target events (no month/hour factors used)
    if cfg.target_events is None:
        total_events = cfg.years * 6000  # ≈6k per year default
    else:
        total_events = int(cfg.target_events)

    # Time window for timestamp assignment (no filtering applied)
    end_time = pd.Timestamp.utcnow().to_pydatetime()
    start_time = end_time - pd.Timedelta(days=cfg.years * 365).to_pytimedelta()
    total_seconds = (end_time - start_time).total_seconds()

    rnd = random.Random()
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    synthetic_rows: List[Dict[str, Any]] = []
    recent_points: List[Tuple[Any, float]] = []  # (point_geo, radius_m)
    generated = 0

    # Typical temp radius used only for initial spacing check before actual radius is known
    typical_radius = float(np.mean(thermal_categories["Medium"][1]) / 2.0)

    print(f"Generating {total_events} thermals without time filters...")

    while generated < total_events:
        # 1) Pick region and a random point
        region = _choose_region_by_area(gdf, rnd)
        poly = region.geometry
        region_name = region.get("NOM", None)
        pt_geo = _random_point_in_polygon(poly, rnd)

        # 2) Land cover sampling in raster CRS
        x_samp, y_samp = pt_geo.x, pt_geo.y
        if transformer_geo_to_rst:
            try:
                x_samp, y_samp = transformer_geo_to_rst(pt_geo.x, pt_geo.y)
            except Exception:
                continue

        code = _sample_land_cover(lc_ds, (x_samp, y_samp))
        p_accept = lc_prob.get(code, lc_prob.get('default', 0.1))
        if rnd.random() >= p_accept:
            continue  # reject and resample

        # 3) Spacing rule vs recent points (distance in GeoJSON CRS)
        too_close = False
        for prev_pt, prev_radius in recent_points[-cfg.recent_points_check:]:
            if prev_radius is None:
                continue
            if pt_geo.distance(prev_pt) < cfg.min_dist_factor * prev_radius:
                too_close = True
                break
        if too_close:
            continue

        # 4) Sample thermal category and properties
        category = rnd.choices(cat_names, weights=cat_weights, k=1)[0]
        lift, diameter, height, duration = _sample_thermal_properties(category, thermal_categories, rnd)
        radius = diameter / 2.0

        # 5) Timestamp assignment (uniform over window; no month/hour gate)
        sec = rnd.uniform(0, total_seconds)
        ts = start_time + pd.to_timedelta(sec, unit="s")

        # 6) Labels (not used for gating)
        season = _get_season(ts.month)
        tod = _get_time_of_day(ts.hour, cfg.min_hour, cfg.max_hour)

        # 7) Lat/Lon conversion
        try:
            gs = gpd.GeoSeries([pt_geo], crs=src_crs_geo)
            pt_ll = gs.to_crs("EPSG:4326").iloc[0]
            lat, lon = pt_ll.y, pt_ll.x
        except Exception:
            lat, lon = None, None

        # 8) Record
        synthetic_rows.append({
            "timestamp_utc": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "latitude": lat,
            "longitude": lon,
            "easting": pt_geo.x,
            "northing": pt_geo.y,
            "region_name": region_name,
            "season": season,
            "time_of_day": tod,
            "land_cover_code": int(code),
            "strength_category": category,
            "lift_rate_mps": round(lift, 2),
            "core_diameter_m": round(diameter, 1),
            "radius_m": round(radius, 1),
            "max_height_m_agl": round(height),
            "duration_min": round(duration),
        })

        recent_points.append((pt_geo, radius if radius else typical_radius))
        if len(recent_points) > cfg.recent_points_check * 2:
            recent_points = recent_points[-cfg.recent_points_check:]

        generated += 1

    lc_ds.close()
    warnings.resetwarnings()

    df = pd.DataFrame(synthetic_rows)
    df.to_csv(out_csv, index=False)
    return out_csv


# ----------------------------
# Probability map
# ----------------------------
def build_probability_map(cfg: ProbMapConfig) -> Tuple[str, str]:
    """Build P(Thermal | grid cell, season, time-of-day, land-cover) with Laplace smoothing."""
    os.makedirs(cfg.output_folder, exist_ok=True)

    thermal_df = pd.read_csv(cfg.csv_path, parse_dates=['timestamp_utc'])

    # Normalize land-cover code column
    if 'land_cover_code' in thermal_df.columns:
        thermal_df['land_cover_code'] = thermal_df['land_cover_code'].astype(int)
    elif 'land_cover_type' in thermal_df.columns:
        try:
            thermal_df['land_cover_code'] = thermal_df['land_cover_type'].astype(int)
        except Exception:
            name_to_code = {
                "Needleleaf Forest": 1, "Taiga Forest": 2, "Broadleaf Forest": 5, "Mixed Forest": 6,
                "Shrubland": 8, "Grassland": 10, "Shrubland-Lichen-Moss": 11, "Grassland-Lichen-Moss": 12,
                "Barren-Lichen-Moss": 13, "Wetland": 14, "Cropland": 15, "Barren lands": 16,
                "Urban": 17, "Water": 18, "Snow/Ice": 19, "NoData": 0, "Unknown": 0
            }
            thermal_df['land_cover_code'] = thermal_df['land_cover_type'].map(lambda x: name_to_code.get(str(x), 0)).astype(int)
    else:
        raise ValueError("CSV missing 'land_cover_type' or 'land_cover_code'")

    # Regions
    gdf_regions = gpd.read_file(cfg.geojson_path)
    src_crs_geo = gdf_regions.crs if gdf_regions.crs else "EPSG:32188"
    if gdf_regions.crs is None:
        gdf_regions.crs = src_crs_geo

    # Land cover raster
    lc_raster = rasterio.open(cfg.land_cover_path)
    src_crs_rst = lc_raster.crs

    # CRS transforms
    t_g2r = t_r2g = None
    if src_crs_rst != src_crs_geo:
        tr_g2r = pyproj.Transformer.from_crs(src_crs_geo, src_crs_rst, always_xy=True)
        t_g2r = tr_g2r.transform
        tr_r2g = pyproj.Transformer.from_crs(src_crs_rst, src_crs_geo, always_xy=True)
        t_r2g = tr_r2g.transform

    # Grid over region bounds (in raster CRS)
    bounds_native = gdf_regions.total_bounds
    bbox = box(*bounds_native)
    if t_g2r:
        bounds_t = shapely_transform(t_g2r, bbox).bounds
        min_x, min_y, max_x, max_y = bounds_t
    else:
        min_x, min_y, max_x, max_y = bounds_native

    GRID = cfg.grid_resolution_m
    grid_origin_x = math.floor(min_x / GRID) * GRID
    grid_origin_y = math.ceil(max_y / GRID) * GRID
    grid_w = math.ceil((max_x - grid_origin_x) / GRID)
    grid_h = math.ceil((grid_origin_y - min_y) / GRID)
    grid_affine = rasterio.Affine(GRID, 0.0, grid_origin_x, 0.0, -GRID, grid_origin_y)

    # Context buckets
    season_map = {"Spring/Fall": 0, "Summer": 1}
    tod_map = {"Morning": 0, "Afternoon": 1, "Late Afternoon": 2}
    lc_codes = list(range(20))
    lc_idx_map = {c: i for i, c in enumerate(lc_codes)}

    counts = np.zeros((grid_h, grid_w, len(season_map), len(tod_map), len(lc_codes)), dtype=np.float32)
    ctx_totals = np.zeros((len(season_map), len(tod_map), len(lc_codes)), dtype=np.float32)

    def _season_idx(m):
        if m in [6, 7, 8]:
            return season_map["Summer"]
        if m in [5, 9]:
            return season_map["Spring/Fall"]
        return None

    def _tod_idx(h):
        if 10 <= h < 12:
            return tod_map["Morning"]
        if 12 <= h < 16:
            return tod_map["Afternoon"]
        if 16 <= h < 18:
            return tod_map["Late Afternoon"]
        return None

    skipped = 0
    for _, ev in thermal_df.iterrows():
        ts = ev['timestamp_utc']
        s_idx = _season_idx(ts.month)
        t_idx = _tod_idx(ts.hour)
        if s_idx is None or t_idx is None:
            skipped += 1
            continue

        xg, yg = ev['easting'], ev['northing']
        xr, yr = (xg, yg)
        if t_g2r:
            try:
                xr, yr = t_g2r(xg, yg)
            except Exception:
                skipped += 1
                continue

        try:
            row, col = rasterio.transform.rowcol(grid_affine, xr, yr)
            lc_code = int(ev['land_cover_code'])
            li = lc_idx_map.get(lc_code)
            if 0 <= row < grid_h and 0 <= col < grid_w and li is not None:
                counts[row, col, s_idx, t_idx, li] += 1
                ctx_totals[s_idx, t_idx, li] += 1
            else:
                skipped += 1
        except Exception:
            skipped += 1

    # Probabilities with Laplace smoothing
    num_cells = float(grid_w * grid_h)
    ctx_totals_r = ctx_totals[np.newaxis, np.newaxis, :, :, :]
    eps = 1e-9
    calc = (counts + 1.0) / (ctx_totals_r + num_cells + eps)
    baseline = 1.0 / (num_cells + eps) if num_cells > 0 else eps
    prob_map = np.where(ctx_totals_r > 0, calc, baseline)
    prob_map = np.clip(prob_map, 0.0, 1.0)

    # Save
    npy_path = os.path.join(cfg.output_folder, "conditional_probability_map.npy")
    meta_path = os.path.join(cfg.output_folder, "probability_map_metadata.json")
    np.save(npy_path, prob_map)

    origin_x_geo, origin_y_geo = (grid_origin_x, grid_origin_y)
    if t_r2g:
        origin_x_geo, origin_y_geo = t_r2g(grid_origin_x, grid_origin_y)

    meta = {
        "description": "P(Thermal | GridCell, Season, TimeOfDay, LandCoverCode)",
        "generated_on": pd.Timestamp.now().isoformat(),
        "source_synthetic_data": cfg.csv_path,
        "source_land_cover_data": cfg.land_cover_path,
        "source_geojson_boundaries": cfg.geojson_path,
        "grid_crs": str(src_crs_rst),
        "grid_dimensions": {"height": grid_h, "width": grid_w},
        "grid_resolution": GRID,
        "grid_affine_transform_gdal": list(grid_affine.to_gdal()),
        "grid_origin_in_geojson_crs": {"x": origin_x_geo, "y": origin_y_geo, "crs": str(src_crs_geo)},
        "map_shape": prob_map.shape,
        "map_dimensions_order": ["y_index(row)", "x_index(col)", "season_index", "tod_index", "land_cover_index"],
        "context_mappings": {
            "season": season_map,
            "time_of_day": tod_map,
            "land_cover_code_to_index": lc_idx_map,
        },
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)

    lc_raster.close()
    return npy_path, meta_path


# ----------------------------
# Main (paths you requested)
# ----------------------------
if __name__ == "__main__":
    # Inputs (updated to local repo paths)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # GeoJSON (relative to repository as requested)
    GEOJSON = os.path.join(os.path.dirname(BASE_DIR), "files", "limites-administratives-agglomeration-nad83.geojson")
    # Landcover raster (absolute path as provided)
    LANDCOVER = r"C:\ETS\research-3\probmap2.0\project_montreal_v5.0_prob_map\files\landcover-2020-classification.tif"
    # Output folder inside repo: project_montreal_v5.0_prob_map/files/synthetic_output
    OUT_DIR = os.path.join(BASE_DIR, "synthetic_output")

    os.makedirs(OUT_DIR, exist_ok=True)

    gen_cfg = SyntheticGenConfig(
        geojson_path=GEOJSON,
        land_cover_path=LANDCOVER,
        output_folder=OUT_DIR,
        output_filename="synthetic_thermal_data_20yr_landcover.csv",
        years=20,
        target_events=None,            # or set an explicit integer like 120_000
        min_hour=10,                   # labels only
        max_hour=18,
        min_dist_factor=3.0,
        recent_points_check=50,
        max_spatial_attempts=200
    )

    csv_path = generate_synthetic_thermals(gen_cfg)
    print(f"Wrote synthetic CSV: {csv_path}")

    prob_cfg = ProbMapConfig(
        csv_path=csv_path,
        geojson_path=GEOJSON,
        land_cover_path=LANDCOVER,
        output_folder=OUT_DIR,
        grid_resolution_m=100.0
    )

    npy_path, meta_path = build_probability_map(prob_cfg)
    print(f"Wrote probability map: {npy_path}")
    print(f"Wrote metadata: {meta_path}")