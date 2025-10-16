#!/usr/bin/env python3
"""
world.py - Environment only (no agents, no viz)
Owns: regions/bounds, thermals, events, world stats/metrics, snapshots.
"""

from __future__ import annotations
import json
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
from shapely.geometry import box as _box

try:
    # Prefer consolidated location
    from probmap_files import ProbabilisticThermalMap
except Exception:
    try:
        from probmap import ProbabilisticThermalMap  # fallback to legacy location
    except Exception:  # pragma: no cover
        ProbabilisticThermalMap = None  # keeps world.py import-safe if probmap not present

from thermals import Thermal, spawn_random_thermal, MAX_THERMALS, MIN_SEPARATION_MULTIPLIER
from events import GroundEvent, RegionEventGenerator, load_region_catalog, spawn_random_event
from config import GEOJSON_PATH, UTM_CRS


# -------- optional weather stub (keeps sim/world decoupled) ----------
@dataclass
class _WeatherStub:
    def get_wind_vector(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0], dtype=float)


class SimulationWorld:
    """
    Core environment:
      - Loads regions and computes bounds (if not provided)
      - Spawns/updates thermals
      - Spawns/updates ground events (population/area weighted via RegionEventGenerator)
      - Tracks world stats & metrics
    """

    def __init__(self,
                 bounds: Optional[Tuple[float, float, float, float]] = None,
                 use_regions: bool = True,
                 selected_boroughs: Optional[List[str]] = None,
                 enable_weather: bool = False,
                 enable_thermals: bool = True,
                 # --- hotspot-aware thermal knobs (optional) ---
                 p_hotspot: float = 0.6,
                 hotspot_weight_mode: str = "blend",
                 hotspot_alpha: float = 0.6,
                 hotspot_csv_path: Optional[str] = None):
        self.sim_time = 0.0
        self.logger = logging.getLogger("SimWorld")

        # ---------- Probabilistic thermal map ----------
        self.probmap = None  # set via attach_probmap()
        self.hotspots = []          # as provided by probmap runtime
        self._spawner_hotspots = []  # normalized for thermals.py

        # Hotspot knobs
        self.p_hotspot = float(p_hotspot)
        self.hotspot_weight_mode = str(hotspot_weight_mode)
        self.hotspot_alpha = float(hotspot_alpha)
        self.hotspot_csv_path = hotspot_csv_path

        # ---------- Regions / bounds ----------
        self.use_regions = bool(use_regions)
        self.selected_boroughs = selected_boroughs
        self.regions = []

        if self.use_regions:
            try:
                self.regions = load_region_catalog(GEOJSON_PATH, UTM_CRS)
                if selected_boroughs:
                    keep = set(selected_boroughs)
                    self.regions = [r for r in self.regions if r.name in keep]
                    self.logger.info(f"Using {len(self.regions)} selected regions: {sorted(keep)}")
                else:
                    self.logger.info(f"Loaded {len(self.regions)} regions")

                if bounds is None and self.regions:
                    from shapely.ops import unary_union
                    combined = unary_union([r.geom for r in self.regions])
                    self.bounds = combined.bounds  # (minx, miny, maxx, maxy)
                    self.logger.info(f"Bounds from regions: {self.bounds}")
                else:
                    self.bounds = bounds if bounds else (0, 10000, 0, 10000)
            except Exception as e:
                self.logger.warning(f"Region catalog unavailable: {e}")
                self.use_regions = False
                self.bounds = bounds if bounds else (0, 10000, 0, 10000)
        else:
            self.bounds = bounds if bounds else (0, 10000, 0, 10000)

        self.aoi_polygon = _box(self.bounds[0], self.bounds[2], self.bounds[1], self.bounds[3])
        self._last_probmap_spawn_t = -1e9  # cooldown timer for on-demand spawns

        # ---------- Weather (optional) ----------
        self.weather_enabled = bool(enable_weather)
        self.weather = _WeatherStub() if self.weather_enabled else _WeatherStub()

        # ---------- Thermals ----------
        self.thermals_enabled = bool(enable_thermals)
        self.thermals = []  # type: List[Thermal]
        self.thermal_spawn_rate = 1.0 / 60.0  # expected thermals per second
        self.max_thermals = MAX_THERMALS
        if not self.thermals_enabled:
            self.thermal_spawn_rate = 0.0
            self.max_thermals = 0

        # ---------- Events ----------
        if self.use_regions and self.regions:
            self.event_generator = RegionEventGenerator(
                regions=self.regions,
                base_events_per_min=6.0,
                alpha=0.5,
                aoi_polygon=self.aoi_polygon  # ensure events spawn within AOI
            )
        else:
            self.event_generator = None
            self.events = []  # type: List[GroundEvent]

        # ---------- Stats ----------
        self.stats = {
            "total_thermals_spawned": 0,
            "total_events_spawned": 0,
            "active_thermals": 0,
            "active_events": 0
        }

        self._initialize_world()

    def attach_probmap(self, pm) -> None:
        """Wire a ProbabilisticThermalMap into the world (optional) and register hotspots."""
        self.probmap = pm if self.thermals_enabled else None
        try:
            # expose hotspot circles for task assignment
            self.hotspots = pm.list_hotspots() if (self.probmap is not None and hasattr(pm, "list_hotspots")) else (getattr(pm, "hotspots", []) if self.probmap is not None else [])
        except Exception:
            self.hotspots = []
        # Normalize for thermals spawner: expects {'cx','cy','radius_m','prob_mean'}
        self._spawner_hotspots = self._normalize_hotspots_for_spawner(self.hotspots)

    def get_hotspots(self):  # convenience accessor
        return getattr(self, "hotspots", [])

    def _normalize_hotspots_for_spawner(self, hs_in: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for h in hs_in or []:
            cx = None; cy = None
            if isinstance(h.get("center"), (list, tuple)) and len(h.get("center")) >= 2:
                cx, cy = h["center"][0], h["center"][1]
            else:
                cx = h.get("cx") if h.get("cx") is not None else h.get("x")
                cy = h.get("cy") if h.get("cy") is not None else h.get("y")
            try:
                if cx is None or cy is None:
                    continue
                r = h.get("radius_m") if h.get("radius_m") is not None else h.get("radius")
                r = float(r) if r is not None else 338.6
                if r <= 0:
                    r = 338.6
                pm = h.get("prob_mean")
                pm_val = float(pm) if isinstance(pm, (int, float)) else None
                out.append({"cx": float(cx), "cy": float(cy), "radius_m": float(r), "prob_mean": pm_val})
            except Exception:
                continue
        return out

    def query_thermal_hotspots(
        self,
        center_xy: Tuple[float, float],
        half_width_m: float,
        now_month: int,
        now_hour: int,
        prob_threshold: float = 0.5
    ):
        """
        Returns probmap cells within an AOI: [((r,c), prob, (x,y)), ...]
        Safe to call even if no probmap is attached.
        """
        if self.probmap is None:
            return []
        try:
            return self.probmap.query_aoi(
                center_xy_m=center_xy,
                aoi_half_width_m=half_width_m,
                now_month=now_month,
                now_hour=now_hour,
                prob_threshold=prob_threshold
            )
        except Exception:
            return []

    def ensure_prob_thermal_near(self,
                                 xy: Tuple[float, float],
                                 now_month: int,
                                 now_hour: int,
                                 p_min: float = 0.6,
                                 base: float = 0.05,
                                 gain: float = 0.9,
                                 cooldown_s: float = 20.0,
                                 near_radius_m: float = 250.0,
                                 jitter_sigma_m: float = 100.0):
        """
        *Does nothing* unless there is a high-prob cell near xy.
        If there is, materialize one thermal *randomly* with chance = base + gain*p.
        This keeps global/live thermals random; only spawns when a low-battery UAV is on site.
        """
        if (not self.thermals_enabled) or self.probmap is None:
            return None
        # cooldown
        if (self.sim_time - getattr(self, "_last_probmap_spawn_t", -1e9)) < float(cooldown_s):
            return None

        # ask probmap for cells near the UAV
        cells = self.query_thermal_hotspots(center_xy=xy,
                                            half_width_m=float(near_radius_m),
                                            now_month=int(now_month),
                                            now_hour=int(now_hour),
                                            prob_threshold=float(p_min))
        if not cells:
            return None

        # pick the cell *closest* to UAV to honor "I'm here for a reason"
        cx, cy = float(xy[0]), float(xy[1])
        cells.sort(key=lambda c: (c[2][0]-cx)**2 + (c[2][1]-cy)**2)  # nearest first
        (_rc, p, (x, y)) = cells[0]

        # chance to materialize increases with p
        spawn_prob = float(np.clip(base + gain * float(p), 0.0, 1.0))
        if np.random.random() >= spawn_prob:
            return None

        # small jitter and clamp to AOI
        x = float(np.clip(x + np.random.normal(0.0, jitter_sigma_m), self.bounds[0], self.bounds[1]))
        y = float(np.clip(y + np.random.normal(0.0, jitter_sigma_m), self.bounds[2], self.bounds[3]))

        # sample condition, build a candidate thermal
        condition = np.random.choice(['Low','Medium','High'], p=[0.2, 0.5, 0.3])
        cand = Thermal(center=(x, y), condition=condition, t0=self.sim_time)

        # separation check vs existing thermals
        for th in self.thermals:
            dx, dy = cand.center[0] - th.center[0], cand.center[1] - th.center[1]
            d = (dx*dx + dy*dy) ** 0.5
            min_sep = MIN_SEPARATION_MULTIPLIER * max(th.radius, cand.radius)
            if d < min_sep:
                return None  # too close; skip silently

        # accept
        self.thermals.append(cand)
        self.stats["total_thermals_spawned"] += 1
        self._last_probmap_spawn_t = self.sim_time
        self.logger.info(f"[probmap:on-demand] Thermal @ ({x:.0f},{y:.0f}) cond={condition} p={p:.2f}")
        return cand

    # ---------------- lifecycle ----------------
    def _initialize_world(self):
        # a few thermals to start
        if self.thermals_enabled:
            for _ in range(5):
                self._spawn_thermal()

        # fallback events (only if no region generator)
        if not self.event_generator:
            for _ in range(10):
                ev = spawn_random_event(self.bounds, existing_events=[])
                if ev:
                    ev.t_gen = self.sim_time
                    self.events.append(ev)
                    self.stats["total_events_spawned"] += 1

    def update(self, dt: float):
        """Advance environment by dt seconds (agents call this once per step)."""
        self.sim_time += dt
        if self.thermals_enabled:
            self._update_thermals(dt)
        else:
            # ensure thermals are cleared in disabled mode
            self.thermals = []
        self._update_events(dt)
        self._update_stats()

    # ---------------- thermals -----------------
    def _spawn_thermal(self) -> Optional[Thermal]:
        if not self.thermals_enabled:
            return None
        if self.use_regions and self.regions:
            th = spawn_random_thermal(
                area_bounds=self.bounds,
                existing_thermals=self.thermals,
                now=self.sim_time,
                regions=self.regions,
                weight_mode="density",
                alpha=0.7,
                aoi_polygon=self.aoi_polygon,  # clip region sampling to AOI
                # hotspot-aware sampling
                hotspots=(self._spawner_hotspots if self._spawner_hotspots else None),
                hotspot_csv_path=self.hotspot_csv_path,
                p_hotspot=self.p_hotspot,
                hotspot_weight_mode=self.hotspot_weight_mode,
                hotspot_alpha=self.hotspot_alpha,
            )
        else:
            th = spawn_random_thermal(
                area_bounds=self.bounds,
                existing_thermals=self.thermals,
                now=self.sim_time,
                aoi_polygon=self.aoi_polygon,
                # hotspot-aware sampling (CSV discovery will be used if not attached)
                hotspots=(self._spawner_hotspots if self._spawner_hotspots else None),
                hotspot_csv_path=self.hotspot_csv_path,
                p_hotspot=self.p_hotspot,
                hotspot_weight_mode=self.hotspot_weight_mode,
                hotspot_alpha=self.hotspot_alpha,
            )

        if th:
            self.thermals.append(th)
            self.stats["total_thermals_spawned"] += 1
            self.logger.info(f"Thermal @ ({th.center[0]:.0f},{th.center[1]:.0f}) R={th.radius:.0f}m cond={th.condition}")
        return th

    def _update_thermals(self, dt: float):
        if not self.thermals_enabled:
            self.thermals = []
            return
        self.thermals = [t for t in self.thermals if t.active(self.sim_time)]
        if len(self.thermals) < self.max_thermals:
            if np.random.random() < self.thermal_spawn_rate * dt:
                self._spawn_thermal()

    # ---------------- events -------------------
    def _update_events(self, dt: float):
        if self.event_generator:
            prev_count = len(self.event_generator.events)
            self.event_generator.update(dt, self.sim_time)
            new_count = len(self.event_generator.events)
            self.stats["total_events_spawned"] += max(0, new_count - prev_count)
        else:
            # fallback list maintenance
            self.events = [e for e in self.events if e.active(self.sim_time)]
            if np.random.random() < 0.01 * dt:
                ev = spawn_random_event(self.bounds, existing_events=self.events)
                if ev:
                    ev.t_gen = self.sim_time
                    self.events.append(ev)
                    self.stats["total_events_spawned"] += 1

    # --------------- queries -------------------
    def get_active_thermals(self) -> List[Thermal]:
        if not self.thermals_enabled:
            return []
        return [t for t in self.thermals if t.active(self.sim_time)]

    def get_active_events(self) -> List[GroundEvent]:
        if self.event_generator:
            return self.event_generator.get_active_events(self.sim_time)
        return [e for e in self.events if e.active(self.sim_time)]

    def get_nearby_thermals(self, pos, max_dist_m):
        out = []
        for th in self.get_active_thermals():
            dx = th.center[0] - pos[0]
            dy = th.center[1] - pos[1]
            if (dx*dx + dy*dy) ** 0.5 <= max_dist_m:
                out.append(th)
        return out

    def get_updraft_at_position(self, pos) -> float:
        if not self.thermals_enabled:
            return 0.0
        vz = 0.0
        for th in self.get_active_thermals():
            dx = th.center[0] - pos[0]
            dy = th.center[1] - pos[1]
            dist = (dx*dx + dy*dy) ** 0.5
            if dist <= th.radius and th.base_height <= pos[2] <= th.top_height:
                vz += th.w(pos, self.sim_time)
        return vz

    # --------------- stats/metrics -------------
    def _update_stats(self):
        self.stats["active_thermals"] = len(self.get_active_thermals()) if self.thermals_enabled else 0
        self.stats["active_events"] = len(self.get_active_events())

    def get_metrics(self):
        th = self.get_active_thermals()
        ev = self.get_active_events()

        thermal_coverage = 0.0
        if th:
            width = self.bounds[1] - self.bounds[0]
            height = self.bounds[3] - self.bounds[2]
            total_area = width * height
            thermal_area = sum(np.pi * t.radius**2 for t in th)
            thermal_coverage = (thermal_area / total_area) * 100.0

        event_density = 0.0
        if ev:
            width = self.bounds[1] - self.bounds[0]
            height = self.bounds[3] - self.bounds[2]
            area_km2 = (width * height) / 1_000_000.0
            if area_km2 > 0:
                event_density = len(ev) / area_km2

        sim_t = max(1.0, self.sim_time)
        return {
            "simulation_time": self.sim_time,
            "thermal_coverage_percent": thermal_coverage,
            "event_density_per_km2": event_density,
            "thermal_spawn_rate": self.stats["total_thermals_spawned"] / sim_t,
            "event_spawn_rate": self.stats["total_events_spawned"] / sim_t,
            "active_thermal_ratio": len(th) / max(1, self.stats["total_thermals_spawned"]),
            "active_event_ratio": len(ev) / max(1, self.stats["total_events_spawned"]),
        }

    # --------------- snapshots -----------------
    def save_snapshot(self, filename: str = "world_snapshot.json"):
        snapshot = {
            "sim_time": self.sim_time,
            "bounds": self.bounds,
            "stats": self.stats,
            "thermals": [
                {
                    "center": list(t.center),
                    "radius": t.radius,
                    "strength": t.strength,
                    "condition": t.condition,
                    "base_height": t.base_height,
                    "top_height": t.top_height,
                    "remaining_time": t.time_remaining(self.sim_time)
                } for t in self.get_active_thermals()
            ],
            "events": [
                {
                    "id": e.id,
                    "level": e.level,
                    "position": [e.cx, e.cy],
                    "radius": e.radius,
                    "age": e.age(self.sim_time)
                } for e in self.get_active_events()
            ]
        }
        with open(filename, "w") as f:
            json.dump(snapshot, f, indent=2)
        self.logger.info(f"Saved world snapshot to {filename}")

    def load_snapshot(self, filename: str = "world_snapshot.json") -> bool:
        try:
            with open(filename, "r") as f:
                snap = json.load(f)
            self.sim_time = float(snap["sim_time"])
            self.bounds = tuple(snap["bounds"])
            self.stats = dict(snap["stats"])
            self.logger.info(f"Loaded world snapshot from {filename}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load snapshot: {e}")
            return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    w = SimulationWorld(bounds=None, use_regions=True, selected_boroughs=None, enable_weather=False)
    for _ in range(60):
        w.update(1.0)
    w.save_snapshot("test_world.json")
