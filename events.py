#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
events.py — Ground event generation for EAGLE

• New batch every 60 min (TOTAL_EVENTS_PER_HOUR across ALL regions)
• Region allocation by 0.8*population_share + 0.2*area_share
• Priority mix fixed per region: 25% High, 50% Medium, 25% Low
• Event lifetime ~1 hour (you can change EVENT_DURATION_S)
• Uniform random (x,y) sampled INSIDE each region polygon
• Rich logging: per-run summary + per-region breakdown + CSV/JSON dumps

Dependencies: geopandas, shapely, numpy, pandas
If you already have a GeoJSON and a region attribute table,
point GEOJSON_PATH to your polygons and we’ll merge attributes below.
"""

from __future__ import annotations
import json
import math
import random
import logging
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union

# -------------------- USER CONFIG --------------------

# Path to your borough polygons (same file used by the planner)
# Each feature should have a name in the "NOM" column (French borough names)
GEOJSON_PATH = "data/limites-administratives-agglomeration-nad83.geojson"   # Updated to match new structure

# Coordinate Reference System expected by your sim (meters).
# Set to your UTM; it must be projected (NOT lat/lon).
UTM_CRS = "EPSG:32618"

# Total events spawned across ALL regions, per hour of sim time
TOTAL_EVENTS_PER_HOUR = 400

# How much each factor matters when splitting events by region
POP_WEIGHT  = 0.80
AREA_WEIGHT = 0.20

# Fixed priority mix inside every region
EVENT_PRIORITIES = {"High": 0.25, "Medium": 0.50, "Low": 0.25}

# Each event lasts ~1 hour (seconds)
EVENT_DURATION_S = 60.0 * 60.0

# Optional: deterministic runs
RANDOM_SEED = 42

# Output files (rotate/rename per run if you like)
CSV_OUT   = "events_last_batch.csv"
JSON_OUT  = "events_last_batch.json"
LOG_LEVEL = logging.INFO

# ---------------- REGION ATTRIBUTES -----------------
# (Area in km², Population). Names MUST match the "NOM" field in the GeoJSON.
REGION_ATTR = [
    ("Ahuntsic-Cartierville", 25.58, 138923),
    ("Anjou", 13.89, 45288),
    ("Baie-D’Urfé", 8.03, 3823),
    ("Beaconsfield", 24.68, 19908),
    ("Côte-des-Neiges-Notre-Dame-de-Grâce", 21.49, 173729),
    ("Côte-Saint-Luc", 6.81, 34425),
    ("Dollard-des-Ormeaux", 15.09, 49713),
    ("Dorval", 29.13, 18970),
    ("Hampstead", 1.77, 7153),
    ("Kirkland", 9.62, 21255),
    ("Lachine", 22.57, 46971),
    ("LaSalle", 25.21, 82933),
    ("Le Plateau-Mont-Royal", 8.14, 110329),
    ("Le Sud-Ouest", 18.10, 86347),
    ("L’Île-Bizard-Sainte-Geneviève", 36.32, 26099),
    ("L’Île-Dorval", 0.18, 134),
    ("Mercier-Hochelaga-Maisonneuve", 27.41, 142753),
    ("Mont-Royal", 7.46, 21202),
    ("Montréal-Est", 13.99, 3850),
    ("Montréal-Nord", 12.46, 86857),
    ("Montréal-Ouest", 1.42, 5254),
    ("Outremont", 3.80, 26505),
    ("Pierrefonds-Roxboro", 33.98, 73194),
    ("Pointe-Claire", 34.30, 33488),
    ("Rivière-des-Prairies-Pointe-aux-Trembles", 51.27, 113868),
    ("Rosemont-La Petite-Patrie", 15.88, 146501),
    ("Saint-Laurent", 43.06, 104366),
    ("Saint-Léonard", 13.51, 80983),
    ("Sainte-Anne-de-Bellevue", 11.18, 5158),
    ("Senneville", 18.59, 923),
    ("Verdun", 22.29, 72820),
    ("Ville-Marie", 21.50, 103017),
    ("Villeray-Saint-Michel-Parc-Extension", 16.48, 144814),
    ("Westmount", 4.02, 20832),
]
DF_ATTR = pd.DataFrame(REGION_ATTR, columns=["NOM", "Area_km2", "Population"])

# -------------------- DATA CLASSES -------------------

@dataclass
class Event:
    event_id: str
    region: str
    priority: str
    start_time_s: float
    duration_s: float
    x: float
    y: float

# -------------------- UTILITIES ----------------------

def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("EventGen")
    logger.setLevel(LOG_LEVEL)
    if not logger.handlers:
        h = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger

def _uniform_point_in_polygon(poly: Polygon, rng: random.Random) -> Tuple[float, float]:
    """
    Sample uniformly at random inside a polygon via rejection sampling.
    For MultiPolygon, call on one component. Assumes projected CRS (meters).
    """
    minx, miny, maxx, maxy = poly.bounds
    for _ in range(10000):
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        if poly.contains(Point(x, y)):
            return (x, y)
    # Fallback: centroid if sampling failed (should be rare)
    c = poly.representative_point()
    return (c.x, c.y)

def _uniform_point_in_multipolygon(mpoly: MultiPolygon, rng: random.Random) -> Tuple[float, float]:
    """
    Choose a polygon piece with probability proportional to area, then sample inside it.
    """
    polys = list(mpoly.geoms)
    areas = np.array([p.area for p in polys], dtype=float)
    if areas.sum() <= 0:
        c = mpoly.representative_point(); return (c.x, c.y)
    probs = areas / areas.sum()
    idx = int(np.random.choice(len(polys), p=probs))
    return _uniform_point_in_polygon(polys[idx], rng)

# ----------------- EVENT GENERATOR -------------------

class EventGenerator:
    """
    Loads polygons, merges population/area attributes,
    allocates TOTAL_EVENTS_PER_HOUR by 0.8*pop + 0.2*area,
    splits by priority (25/50/25), and samples positions inside polygons.
    """

    def __init__(self,
                 geojson_path: str = GEOJSON_PATH,
                 utm_crs: str = UTM_CRS,
                 df_attr: pd.DataFrame = DF_ATTR,
                 pop_weight: float = POP_WEIGHT,
                 area_weight: float = AREA_WEIGHT,
                 priorities: Dict[str, float] = EVENT_PRIORITIES,
                 total_per_hour: int = TOTAL_EVENTS_PER_HOUR,
                 rng_seed: Optional[int] = RANDOM_SEED):
        self.log = _setup_logger()
        self.geojson_path = geojson_path
        self.utm_crs = utm_crs
        self.df_attr = df_attr.copy()
        self.pop_w = float(pop_weight)
        self.area_w = float(area_weight)
        self.priorities = dict(priorities)
        self.total_per_hour = int(total_per_hour)
        self.rng = random.Random(rng_seed)
        np.random.seed(rng_seed if rng_seed is not None else None)

        # Load polygons and merge attributes
        self.gdf = gpd.read_file(self.geojson_path).to_crs(self.utm_crs)
        if "NOM" not in self.gdf.columns:
            raise ValueError("GeoJSON must contain a 'NOM' column with region names.")
        self.gdf = self.gdf.merge(self.df_attr, on="NOM", how="left", validate="1:1")
        if self.gdf["Population"].isna().any() or self.gdf["Area_km2"].isna().any():
            missing = self.gdf[self.gdf["Population"].isna() | self.gdf["Area_km2"].isna()]["NOM"].tolist()
            raise ValueError(f"Missing attributes (Area_km2/Population) for: {missing}")

        # Compute region weights
        self._compute_region_weights()

        self.log.info("EventGenerator ready | regions=%d | total_per_hour=%d",
                      len(self.gdf), self.total_per_hour)

    def _compute_region_weights(self) -> None:
        total_pop = float(self.gdf["Population"].sum())
        total_area = float(self.gdf["Area_km2"].sum())
        if total_pop <= 0 or total_area <= 0:
            raise ValueError("Total population or area is zero/negative.")

        # Share by population & area
        pop_share = self.gdf["Population"] / total_pop
        area_share = self.gdf["Area_km2"] / total_area
        w = self.pop_w * pop_share + self.area_w * area_share
        self.gdf["RegionWeight"] = w / w.sum()  # re-normalize just in case

    def _allocate_events_hamilton(self, total: int) -> Dict[str, int]:
        """
        Hamilton (largest remainder) method on expected = total * weight.
        Returns dict: region_name -> integer count.
        """
        expected = (self.gdf["RegionWeight"] * total).to_numpy()
        floors = np.floor(expected).astype(int)
        remainder = total - int(floors.sum())
        frac = expected - floors
        order = np.argsort(-frac)  # biggest fractional parts first

        alloc = floors.copy()
        for i in range(remainder):
            alloc[order[i]] += 1

        allocation = dict(zip(self.gdf["NOM"].tolist(), alloc.tolist()))
        return allocation

    def generate_hour_batch(self, sim_time_s: float) -> List[Event]:
        """
        Generate one hour’s batch at simulation time sim_time_s.
        Returns a list of Event, and writes CSV/JSON + logs summaries.
        """
        # 1) region totals
        region_totals = self._allocate_events_hamilton(self.total_per_hour)

        # 2) per-priority split (25/50/25), keeping sum per region exact
        events: List[Event] = []
        eid_counter = 0
        per_region_summary: Dict[str, Dict[str, int]] = {
            name: {"High": 0, "Medium": 0, "Low": 0} for name in region_totals.keys()
        }

        geom_by_name = dict(zip(self.gdf["NOM"], self.gdf.geometry))

        for region_name, n_region in region_totals.items():
            # raw split
            split = {p: n_region * frac for p, frac in self.priorities.items()}
            base = {p: int(math.floor(v)) for p, v in split.items()}
            added = n_region - sum(base.values())
            # assign leftover to priorities with largest fractional parts
            fracs_sorted = sorted(((p, split[p]-base[p]) for p in split), key=lambda t: -t[1])
            for i in range(added):
                base[fracs_sorted[i][0]] += 1

            geom = geom_by_name[region_name]
            for priority, count in base.items():
                per_region_summary[region_name][priority] += count
                for _ in range(count):
                    eid_counter += 1
                    # sample inside polygon
                    if isinstance(geom, Polygon):
                        x, y = _uniform_point_in_polygon(geom, self.rng)
                    elif isinstance(geom, MultiPolygon):
                        x, y = _uniform_point_in_multipolygon(geom, self.rng)
                    else:
                        # fallback: try unary_union (should not happen for boroughs)
                        u = unary_union(geom)
                        if isinstance(u, (Polygon, MultiPolygon)):
                            if isinstance(u, Polygon):
                                x, y = _uniform_point_in_polygon(u, self.rng)
                            else:
                                x, y = _uniform_point_in_multipolygon(u, self.rng)
                        else:
                            c = geom.representative_point()
                            x, y = c.x, c.y

                    events.append(Event(
                        event_id=f"evt_{int(sim_time_s)}_{eid_counter:05d}",
                        region=region_name,
                        priority=priority,
                        start_time_s=sim_time_s,
                        duration_s=EVENT_DURATION_S,
                        x=float(x),
                        y=float(y),
                    ))

        # 3) logging + dumps
        self._log_and_dump(events, per_region_summary, sim_time_s)
        return events

    # --------------- reporting / logging ---------------

    def _log_and_dump(self,
                      events: List[Event],
                      per_region_summary: Dict[str, Dict[str, int]],
                      sim_time_s: float) -> None:
        total = len(events)
        self.log.info("Generated %d events at t=%.1f s (%.2f hr)",
                      total, sim_time_s, sim_time_s/3600.0)

        # region totals
        rows = []
        for name, cnts in per_region_summary.items():
            rsum = sum(cnts.values())
            self.log.info("  %-40s total=%3d | High=%3d  Med=%3d  Low=%3d",
                          name, rsum, cnts["High"], cnts["Medium"], cnts["Low"])
            rows.append({
                "Region": name,
                "Total": rsum,
                "High": cnts["High"],
                "Medium": cnts["Medium"],
                "Low": cnts["Low"]
            })

        # export CSV/JSON with full coordinates & times
        df_events = pd.DataFrame([asdict(e) for e in events])
        df_events.to_csv(CSV_OUT, index=False)
        with open(JSON_OUT, "w", encoding="utf-8") as f:
            json.dump(df_events.to_dict(orient="records"), f, ensure_ascii=False, indent=2)

        self.log.info("Saved batch CSV -> %s  and JSON -> %s", CSV_OUT, JSON_OUT)

        # optional: quick summary table
        df_summary = pd.DataFrame(rows).sort_values("Total", ascending=False)
        self.log.info("Top 5 regions by events this hour:\n%s",
                      df_summary.head(5).to_string(index=False))

# -------------------- COMPATIBILITY CLASSES --------------------

class GroundEvent:
    """Ground event for simulation compatibility"""
    def __init__(self, event_id: str, cx: float, cy: float, radius: float = 50.0, 
                 level: str = "Medium", start_time: float = 0.0, duration: float = 3600.0):
        self.id = event_id
        self.cx = cx
        self.cy = cy
        self.radius = radius
        self.level = level
        self.start_time = start_time
        self.duration = duration
        
    def active(self, current_time: float) -> bool:
        """Check if event is currently active"""
        return self.start_time <= current_time <= (self.start_time + self.duration)
        
    def age(self, current_time: float) -> float:
        """Get age of event in seconds"""
        return max(0, current_time - self.start_time)

class RegionEventGenerator:
    """Simple event generator for compatibility"""
    def __init__(self, regions=None, base_events_per_min=6.0, alpha=0.5, aoi_polygon=None):
        self.regions = regions or []
        self.base_events_per_min = base_events_per_min
        self.alpha = alpha
        self.events = []
        self.next_event_id = 1
        self.aoi_polygon = aoi_polygon
        
    def update(self, dt: float, sim_time: float):
        """Update events - spawn new ones probabilistically"""
        # Simple spawn rate: base_events_per_min / 60 per second
        spawn_prob = (self.base_events_per_min / 60.0) * dt
        if random.random() < spawn_prob:
            self.spawn_event(sim_time)
            
    def spawn_event(self, sim_time: float):
        """Spawn a new random event"""
        if not self.regions:
            # Default spawn area if no regions
            if self.aoi_polygon is not None:
                minx, miny, maxx, maxy = self.aoi_polygon.bounds
                cx = random.uniform(minx, maxx)
                cy = random.uniform(miny, maxy)
            else:
                cx = random.uniform(0, 10000)
                cy = random.uniform(0, 10000)
        else:
            # Pick random region
            region = random.choice(self.regions)
            geom = region.geom
            # Clip to AOI if provided
            try:
                if self.aoi_polygon is not None:
                    geom = geom.intersection(self.aoi_polygon)
            except Exception:
                pass
            # If empty after clip, fall back to region bounds
            if geom is None or getattr(geom, 'is_empty', False):
                bounds = getattr(region.geom, 'bounds', (0, 0, 10000, 10000))
                cx = random.uniform(bounds[0], bounds[2])
                cy = random.uniform(bounds[1], bounds[3])
            else:
                # Sample a point inside the (possibly clipped) polygon
                try:
                    from shapely.geometry import Point
                    minx, miny, maxx, maxy = geom.bounds
                    # rejection sampling with small iteration cap
                    for _ in range(200):
                        x = random.uniform(minx, maxx)
                        y = random.uniform(miny, maxy)
                        if geom.contains(Point(x, y)):
                            cx, cy = x, y
                            break
                    else:
                        c = geom.representative_point(); cx, cy = c.x, c.y
                except Exception:
                    bounds = getattr(region.geom, 'bounds', (0, 0, 10000, 10000))
                    cx = random.uniform(bounds[0], bounds[2])
                    cy = random.uniform(bounds[1], bounds[3])
            
        event = GroundEvent(
            event_id=f"evt_{self.next_event_id:04d}",
            cx=cx, cy=cy,
            radius=random.uniform(30, 100),
            level=random.choice(["Low", "Medium", "High"]),
            start_time=sim_time,
            duration=random.uniform(1800, 3600)  # 30-60 minutes
        )
        self.events.append(event)
        self.next_event_id += 1
        
    def get_active_events(self, sim_time: float):
        """Get all currently active events"""
        return [e for e in self.events if e.active(sim_time)]

def load_region_catalog(geojson_path: str, utm_crs: str):
    """Load regions and normalize to objects with .geom and .name."""
    try:
        import geopandas as gpd
        from dataclasses import dataclass

        @dataclass
        class Region:
            geom: object
            name: str
            attrs: dict

        gdf = gpd.read_file(geojson_path)
        if gdf.crs != utm_crs:
            gdf = gdf.to_crs(utm_crs)
        records = gdf.to_dict("records")
        regions = []
        for r in records:
            geom = r.get("geometry") or r.get("geom")
            name = r.get("name") or r.get("NOM") or r.get("borough") or str(r.get("id", "region"))
            regions.append(Region(geom=geom, name=name, attrs=r))
        return regions
    except Exception:
        # Fallback: no regions available
        return []

def spawn_random_event(bounds, existing_events=None, sim_time=0.0):
    """Spawn a random event in bounds"""
    x1, x2, y1, y2 = bounds
    cx = random.uniform(x1, x2)
    cy = random.uniform(y1, y2)
    
    event_id = f"evt_{int(sim_time)}_{random.randint(1000, 9999)}"
    return GroundEvent(
        event_id=event_id,
        cx=cx, cy=cy,
        radius=random.uniform(30, 100),
        level=random.choice(["Low", "Medium", "High"]),
        start_time=sim_time,
        duration=random.uniform(1800, 3600)
    )

# -------------------- ORIGINAL CLASSES --------------------

if __name__ == "__main__":
    gen = EventGenerator()
    # Example: t = 0 s (hour 0), next call at t = 3600 s, etc.
    events = gen.generate_hour_batch(sim_time_s=0.0)
    # Peek a few events in console
    for e in events[:10]:
        print(f"{e.event_id} | {e.region:35s} | {e.priority:6s} | "
              f"t0={e.start_time_s:6.1f}s  dur={e.duration_s/60:.0f}min  "
              f"xy=({e.x:.1f},{e.y:.1f})")
