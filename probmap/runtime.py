"""Probabilistic thermal map runtime integration for the simulation.

Loads the probability grid, metadata (affine + CRS + shape), and hotspot
circles produced by `probmap/probmap.py` (or consolidated probmap_files build) so the simulation (`world.py` and
`eagle_sim.py`) can query high‑probability cells and iterate hotspot areas.

All probabilities are currently time‑agnostic (month/hour parameters are
accepted for future extension but ignored).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
import json
import os

import numpy as np
from affine import Affine

try:
    import geopandas as gpd  # optional (only needed for hotspots geojson)
except Exception:  # pragma: no cover
    gpd = None  # type: ignore


@dataclass
class ProbMapRuntime:
    meta_path: str
    prob_path: str
    lc_raster_path: str | None = None
    hotspots_geojson: str | None = None
    hotspots_csv: str | None = None  # fallback: hotspots_circles_SELECTED.csv (centers only)

    def __post_init__(self):
        if not os.path.isfile(self.meta_path):
            # Fallback: allow metadata_4boroughs.json naming
            alt = os.path.join(os.path.dirname(self.meta_path), "metadata_4boroughs.json")
            if os.path.isfile(alt):
                self.meta_path = alt
        if not os.path.isfile(self.prob_path):
            # Fallback: prob_map_4boroughs.npy
            alt = os.path.join(os.path.dirname(self.prob_path), "prob_map_4boroughs.npy")
            if os.path.isfile(alt):
                self.prob_path = alt

        with open(self.meta_path, "r") as f:
            self.meta = json.load(f)
        self.affine = Affine.from_gdal(*self.meta["affine_gdal"]) if "affine_gdal" in self.meta else None
        self.shape_rc = tuple(self.meta.get("shape_rc", ()))
        # probability grid
        self.prob_grid = np.load(self.prob_path)
        # Accept either (rows, cols) or (height, width)
        if self.shape_rc and (self.prob_grid.shape[0] != self.shape_rc[0]):
            # Trust array shape if mismatch
            self.shape_rc = self.prob_grid.shape

        # --------------- Hotspots discovery ---------------
        base_dir = os.path.dirname(self.meta_path)
        # Auto‑detect GeoJSON
        if self.hotspots_geojson is None:
            cand = os.path.join(base_dir, "hotspot_circles.geojson")
            if os.path.isfile(cand):
                self.hotspots_geojson = cand
        # Auto‑detect CSV (selection export) if not explicitly given
        if self.hotspots_csv is None:
            cand_csv = os.path.join(base_dir, "hotspots_circles_SELECTED.csv")
            if os.path.isfile(cand_csv):
                self.hotspots_csv = cand_csv

        self.hotspots: List[Dict[str, Any]] = []

        # --- Preferred: GeoJSON (has buffered circle geometries so we can derive radius) ---
        if not self.hotspots and self.hotspots_geojson and gpd is not None and os.path.isfile(self.hotspots_geojson):
            try:
                gdf = gpd.read_file(self.hotspots_geojson)
                for _, row in gdf.iterrows():
                    geom = row.geometry
                    if geom is None:
                        continue
                    cx, cy = geom.centroid.x, geom.centroid.y
                    self.hotspots.append({
                        "region_name": row.get("region_name"),
                        "prob_max": float(row.get("prob_max", np.nan)),
                        "prob_mean": float(row.get("prob_mean", np.nan)),
                        "center": (float(cx), float(cy)),
                        # radius from equal‑area circle (geometry already buffered)
                        "radius_m": float(np.sqrt(geom.area / np.pi)),
                    })
            except Exception as e:  # pragma: no cover
                # Fall back to CSV below
                print(f"[probmap-runtime] GeoJSON load failed ({e}); trying CSV fallback.")

        # --- Fallback: CSV of selected hotspot centers (no geometry) ---
        if not self.hotspots and self.hotspots_csv and os.path.isfile(self.hotspots_csv):
            try:
                import csv  # stdlib
                # If metadata stored hotspot radius use it; else default to 338.6 (area equivalent to 600x600 m)
                default_r = float(self.meta.get("hotspot_radius_m", 338.6))
                with open(self.hotspots_csv, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        try:
                            cx = float(row.get("x_center_600m"))
                            cy = float(row.get("y_center_600m"))
                        except (TypeError, ValueError):
                            continue
                        self.hotspots.append({
                            "region_name": row.get("region_name"),
                            "prob_max": float(row.get("prob_max", "nan") or np.nan),
                            "prob_mean": float(row.get("prob_mean", "nan") or np.nan),
                            "center": (cx, cy),
                            "radius_m": default_r,
                        })
                if self.hotspots:
                    print(f"[probmap-runtime] Loaded {len(self.hotspots)} hotspots from CSV fallback '{os.path.basename(self.hotspots_csv)}'.")
            except Exception as e:  # pragma: no cover
                print(f"[probmap-runtime] CSV hotspot load failed: {e}")

        if not self.hotspots:
            print("[probmap-runtime] No hotspots loaded (geojson/csv not found or empty).")
        else:
            # brief diagnostic (first 3)
            head = ", ".join(f"({h['center'][0]:.1f},{h['center'][1]:.1f})" for h in self.hotspots[:3])
            print(f"[probmap-runtime] Hotspots ready: {len(self.hotspots)} centers. First: {head} ...")

    def cell_center_xy(self, row: int, col: int) -> Tuple[float, float]:
        """Return (x,y) of the center of a cell given row/col using the affine."""
        if self.affine is None:
            raise RuntimeError("Affine transform missing in metadata.")
        # For center we offset by 0.5 pixel.
        x = self.affine.c + (col + 0.5) * self.affine.a
        y = self.affine.f + (row + 0.5) * self.affine.e
        return x, y

    # ---------------- Queries ----------------
    def query_aoi(self,
                   center_xy_m: Tuple[float, float],
                   aoi_half_width_m: float,
                   now_month: int,
                   now_hour: int,
                   prob_threshold: float = 0.5) -> List[Tuple[Tuple[int, int], float, Tuple[float, float]]]:
        """
        Return list of ((row,col), prob, (x,y)) for cells within an axis‑aligned
        square AOI centered at center_xy_m whose probability >= prob_threshold.
        Time params accepted for future use (ignored for static map).
        """
        if self.affine is None:
            return []
        x0, y0 = center_xy_m
        hw = float(aoi_half_width_m)
        xmin, xmax = x0 - hw, x0 + hw
        ymin, ymax = y0 - hw, y0 + hw

        # Derive candidate row/col bounds (clamp to grid)
        # row = (f - y)/(-e) - 0.5  (invert center formula)
        a, b, c, d, e, f = self.affine[:6]
        def to_rc(x, y):
            col_f = (x - c) / a - 0.5
            row_f = (f - y) / (-e) - 0.5
            return int(np.floor(row_f)), int(np.floor(col_f))

        r_min, c_min = to_rc(xmin, ymax)
        r_max, c_max = to_rc(xmax, ymin)
        r0 = max(0, min(r_min, r_max)); r1 = min(self.prob_grid.shape[0]-1, max(r_min, r_max))
        c0 = max(0, min(c_min, c_max)); c1 = min(self.prob_grid.shape[1]-1, max(c_min, c_max))

        out: List[Tuple[Tuple[int,int], float, Tuple[float,float]]] = []
        if r1 < r0 or c1 < c0:
            return out
        sub = self.prob_grid[r0:r1+1, c0:c1+1]
        rows, cols = np.where(sub >= prob_threshold)
        for dr, dc in zip(rows, cols):
            rr = r0 + dr; cc = c0 + dc
            p = float(self.prob_grid[rr, cc])
            x, y = self.cell_center_xy(rr, cc)
            if xmin <= x <= xmax and ymin <= y <= ymax:
                out.append(((rr, cc), p, (x, y)))
        return out

    def get_hotspots(self) -> List[Dict[str, Any]]:
        return list(self.hotspots)


class ProbabilisticThermalMap:
    """Thin wrapper kept for backward compatibility with existing world code."""
    def __init__(self, runtime: ProbMapRuntime):
        self.runtime = runtime
        self.prob_grid = runtime.prob_grid
        self.affine = runtime.affine
        self.hotspots = runtime.get_hotspots()

    def query_aoi(self, *args, **kwargs):  # pass-through
        return self.runtime.query_aoi(*args, **kwargs)

    def list_hotspots(self) -> List[Dict[str, Any]]:
        return self.hotspots
