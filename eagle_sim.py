#!/usr/bin/env python3
"""
eagle_sim.py - Simulation runner (agents + loop)
Owns: agents, comms, collision checks, stop conditions, light viz, sim results.
Delegates ALL environment logic to world.SimulationWorld.
"""

from __future__ import annotations
import glob
import json
import logging
import os
import shutil
import time
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import math
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from collections import defaultdict
import pandas as pd  # for optional hotspot CSV overlay
import csv
from shapely.geometry import Point as _SPoint, LineString as _SLine, MultiLineString as _SMultiLine
from rasterio.crs import CRS as _CRS
import rasterio as _rio
import pyproj as _pyproj

# NEW: prob-map config + runtime
from config import (
    PhoenixConfig,
    PROBMAP_META_PATH,
    PROBMAP_PROB_PATH,
    PROBMAP_LC_RASTER,
    WAYPOINTS_PLANNING_PATH,
    WAYPOINTS_AGENT_TEMPLATE,
)
from probmap import ProbMapRuntime, ProbabilisticThermalMap
from config import (
    PROBMAP_ENABLED, PROBMAP_LOW_BATT_PCT, PROBMAP_MIN_PROB,
    PROBMAP_SPAWN_BASE, PROBMAP_SPAWN_GAIN, PROBMAP_COOLDOWN_S,
    PROBMAP_NEAR_RADIUS_M, PROBMAP_JITTER_SIGMA_M,
    pm_meta, pm_prob, pm_lc
)
from communication import CommunicationNetwork
from eagle_agent import EAGLEAgent, FlightState
from world import SimulationWorld
from mission_logging import MissionRunAggregator


# ===================== Master feature toggle =====================
# False = Path-only mode (UAVs strictly follow waypoints; NO events/thermals)
# True  = Full mode (events, thermals, handovers enabled)
ENABLE_ADVANCED_FEATURES = True
# Colors for live overlays
EVENT_COLORS   = {"High": "crimson", "Medium": "gold", "Low": "lightskyblue"}
THERMAL_COLORS = {"High": "#7a0177", "Medium": "#c51b8a", "Low": "#f768a1"}  # magenta family (distinct from events)
# ================================================================

# Visualization toggles
SHOW_ONLY_WITHIN_AOI = True  # set False to see all events/thermals regardless of AOI

# Designated regions filter (display only inside these boroughs)
DESIGNATED_BOROUGHS = [
    "Ahuntsic-Cartierville",
    "Villeray-Saint-Michel-Parc-Extension",
    "Rosemont-La Petite-Patrie",
    "Le Plateau-Mont-Royal",
]

# Proximity threshold to planned path/waypoints (meters)
PATH_PROXIMITY_M = 600.0


# -------- helpers --------
def waypoint_files() -> List[str]:
    """Return list of waypoint agent JSON files.

    We first try the template path exactly as provided (relative to CWD).
    If none are found and the template is a relative path, we retry relative
    to the directory of this script (so running from repo root still works).
    """
    pattern_primary = WAYPOINTS_AGENT_TEMPLATE.replace("{uav_id}", "*")
    files = sorted(glob.glob(pattern_primary))
    if not files:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # If the template is absolute we already tried it; only adjust if relative
        if not os.path.isabs(WAYPOINTS_AGENT_TEMPLATE):
            pattern_alt = os.path.join(script_dir, WAYPOINTS_AGENT_TEMPLATE).replace("{uav_id}", "*")
            files = sorted(glob.glob(pattern_alt))
    return files

def planned_uav_count() -> int:
    files = waypoint_files()
    if files:
        return len(files)
    # Try to resolve planning file relative to script directory if missing
    planning_paths = [WAYPOINTS_PLANNING_PATH]
    if not os.path.isabs(WAYPOINTS_PLANNING_PATH):
        planning_paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), WAYPOINTS_PLANNING_PATH))
    for pp in planning_paths:
        if os.path.exists(pp):
            try:
                with open(pp, "r", encoding="utf-8") as f:
                    meta = json.load(f).get("meta", {})
                    if "total_uavs" in meta:
                        return int(meta["total_uavs"])
            except Exception:
                pass
    return 0


class EAGLESimulation:
    def __init__(self,
                 num_agents: Optional[int] = None,
                 dt: float = 1.0,
                 enable_visualization: bool = True,
                 overlay_hotspots: bool = True,
                 probmap_explore_enabled: bool = False,
                 thermals_enabled: bool = True,
                 max_wall_clock_hours: Optional[float] = None):
        # runtime
        self.dt = float(dt)
        # Allow env var override for visualization: EAGLE_VIZ=0/1/true/false
        _viz_env = str(os.environ.get("EAGLE_VIZ", "")).strip().lower()
        if _viz_env in ("0", "false", "no", "off"):
            self.enable_viz = False
        elif _viz_env in ("1", "true", "yes", "on"):
            self.enable_viz = True
        else:
            self.enable_viz = bool(enable_visualization)
        # Hotspot overlay (prob map or CSV) toggle
        self.overlay_hotspots = bool(overlay_hotspots)
        # Enable probabilistic map exploration for low-battery fallback
        self.enable_probmap_explore = bool(probmap_explore_enabled)
        # Global switch: enable/disable thermals entirely in world
        self.thermals_enabled = bool(thermals_enabled)
        if not self.thermals_enabled:
            # Ensure overlays tied to probmap are off when thermals are disabled
            self.overlay_hotspots = False
        self.current_time = 0.0
        self._wall_cap = float("inf") if max_wall_clock_hours is None else max_wall_clock_hours * 3600.0

        # feature mode
        self.features = bool(ENABLE_ADVANCED_FEATURES)

        # --- run folder ---
        self.out_dir = os.path.join("runs", time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(os.path.join(self.out_dir, "plots"), exist_ok=True)
        os.makedirs(os.path.join(self.out_dir, "json"), exist_ok=True)
        os.makedirs(os.path.join(self.out_dir, "plan"), exist_ok=True)

        # logging -> file inside run folder
        log_path = os.path.join(self.out_dir, "eagle_sim.log")
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        )
        self.logger = logging.getLogger("EAGLE_Sim")

        # modules
        self.config = PhoenixConfig()
        self.config.wind_enu = np.zeros(3)  # keep wind zeroed
        self.comm = CommunicationNetwork()
        # self.avoid = CollisionAvoidance()  # Collision avoidance disabled

        # agents
        self.agents: List[EAGLEAgent] = []
        
        # AOI holders
        self.aoi_bounds = None            # (minx, maxx, miny, maxy)
        self.selected_boroughs = []       # names coming from waypoint JSONs
        self._planned_path_geom = None    # shapely MultiLineString of planned paths
        
        self._create_agents_from_waypoints(num_agents)

        # environment (fully owned by world.py) — constrain to AOI + designated boroughs
        self.world = SimulationWorld(
            bounds=self.aoi_bounds,
            use_regions=True,
            selected_boroughs=DESIGNATED_BOROUGHS,
            enable_weather=False,
            enable_thermals=self.thermals_enabled
        )
        # Override selected_boroughs to designated list for clarity/logging
        self.selected_boroughs = list(DESIGNATED_BOROUGHS)

        # --- Optional: static hotspot-circle overlays from CSV ---
        self.hotspot_circles = []
        try:
            # Attempt to infer simulation CRS from waypoints
            def _infer_sim_crs_from_waypoints():
                xs, ys = [], []
                for a in self.agents:
                    for wp in getattr(a, 'waypoints', []) or []:
                        if len(wp) >= 2:
                            xs.append(float(wp[0])); ys.append(float(wp[1]))
                if not xs or not ys:
                    return None
                mx, my = float(np.mean(xs)), float(np.mean(ys))
                # Heuristics: UTM18N (EPSG:32618) ~ x 300k-700k, y 4.5M-5.5M
                if 300000.0 <= mx <= 800000.0 and 4.0e6 <= my <= 6.0e6:
                    return _CRS.from_epsg(32618)
                # Montreal local grid (EPSG:3979) looks like x ~ 1.6e6 and y ~ -1e5
                if 1.3e6 <= mx <= 1.8e6 and -3.0e5 <= my <= 3.0e5:
                    return _CRS.from_epsg(3979)
                return None

            sim_crs = _infer_sim_crs_from_waypoints()

            # Prefer paths relative to configured probmap outputs, then fall back to known absolute paths
            csv_candidates = []
            try:
                # same directory as probmap metadata/probability files
                if PROBMAP_META_PATH:
                    csv_candidates.append(os.path.join(os.path.dirname(PROBMAP_META_PATH), "hotspots_circles_SELECTED.csv"))
                if PROBMAP_PROB_PATH and os.path.dirname(PROBMAP_PROB_PATH) != os.path.dirname(PROBMAP_META_PATH):
                    csv_candidates.append(os.path.join(os.path.dirname(PROBMAP_PROB_PATH), "hotspots_circles_SELECTED.csv"))
            except Exception:
                pass
            # common workspace location for generated probmap outputs
            csv_candidates.append(r"C:\code\baseline\assets\probmap_out\hotspots_circles_SELECTED.csv")
            # legacy fallbacks
            csv_candidates.extend([
                "/mnt/data/hotspots_circles_SELECTED.csv",
                r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\probmap\probmap_output\hotspots_circles_SELECTED.csv",
                r"C:\ETS\research-3\probmap2.0\project_montreal_v5.2\probmap\hotspots_circles_SELECTED.csv",
            ])
            csv_path = next((p for p in csv_candidates if os.path.isfile(p)), None)
            if csv_path:
                df = pd.read_csv(csv_path)

                def pick(cands):
                    for c in cands:
                        if c in df.columns:
                            return c
                    return None

                cx_col = pick(["x_center_600m","x","cx","center_x","lon","lng","easting"])
                cy_col = pick(["y_center_600m","y","cy","center_y","lat","northing"])
                r_col  = pick(["radius_m","radius","r"])

                if not (cx_col and cy_col):
                    self.logger.info(f"[hotspots] CSV found but missing coordinate cols; cols={list(df.columns)}")
                else:
                    default_r = 338.6
                    try:
                        if os.path.isfile(PROBMAP_META_PATH):
                            with open(PROBMAP_META_PATH, 'r') as _mf:
                                _meta = json.load(_mf)
                                default_r = float(_meta.get('hotspot_radius_m', default_r))
                    except Exception:
                        pass
                    # Determine CRS of hotspot CSV from landcover raster (probmap grid)
                    src_crs = None
                    try:
                        with _rio.open(PROBMAP_LC_RASTER) as _ds:
                            src_crs = _ds.crs
                    except Exception:
                        pass
                    transformer = None
                    try:
                        if src_crs is not None and sim_crs is not None and (src_crs != sim_crs):
                            transformer = _pyproj.Transformer.from_crs(src_crs, sim_crs, always_xy=True)
                    except Exception:
                        transformer = None
                    recs = []
                    for _, row in df.iterrows():
                        try:
                            cx = float(row[cx_col]); cy = float(row[cy_col])
                            if transformer is not None:
                                cx, cy = transformer.transform(cx, cy)
                            r_val = None
                            if r_col and r_col in row and not pd.isna(row[r_col]):
                                r_val = float(row[r_col])
                            if r_val is None or r_val <= 0:
                                r_val = default_r
                            recs.append({"center": (cx, cy), "radius_m": r_val})
                        except Exception:
                            continue
                    self.hotspot_circles = recs
                    tr_msg = " (reprojected to sim CRS)" if transformer is not None else ""
                    self.logger.info(f"[hotspots] Loaded {len(self.hotspot_circles)} hotspot circles from {csv_path}{tr_msg}")
            else:
                self.logger.info(f"[hotspots] CSV not found; tried: {csv_candidates}")
        except Exception as e:
            self.logger.info(f"[hotspots] Failed to load hotspot circles: {e}")

        # --- Try to attach probabilistic thermal map (optional but recommended)
        # Unified probmap attach (single path set)
        if PROBMAP_ENABLED and self.thermals_enabled:
            try:
                have_paths = (
                    os.path.isfile(PROBMAP_META_PATH)
                    and os.path.isfile(PROBMAP_PROB_PATH)
                )
                if have_paths and hasattr(self.world, "attach_probmap"):
                    pm_cfg = ProbMapRuntime(meta_path=PROBMAP_META_PATH,
                                            prob_path=PROBMAP_PROB_PATH,
                                            lc_raster_path=PROBMAP_LC_RASTER)
                    self.world.attach_probmap(ProbabilisticThermalMap(pm_cfg))
                    # Diagnostics: log hotspot ingestion
                    hs = getattr(self.world, 'hotspots', [])
                    if hs:
                        sample = ", ".join(f"({h.get('center')[0]:.0f},{h.get('center')[1]:.0f})" for h in hs[:3] if h.get('center'))
                        self.logger.info(f"[probmap] Map attached with {len(hs)} hotspots. First centers: {sample}")
                    else:
                        self.logger.info("[probmap] Map attached but 0 hotspots loaded.")
                else:
                    self.logger.info("[probmap] Map files missing; running without probmap.")
            except Exception as e:
                self.logger.info(f"[probmap] attach failed: {e}")
        elif not self.thermals_enabled:
            self.logger.info("[probmap] Skipped attachment (thermals disabled). Running without probmap/thermals.")

        # Initialize mission logging aggregator
        self.mission_aggregator = MissionRunAggregator(
            run_name=os.path.basename(self.out_dir),
            base_dir="flight_logs"
        )
        # Register agent loggers with aggregator
        for agent in self.agents:
            try:
                self.mission_aggregator.add_uav_logger(agent.flight_logger)
                self.mission_aggregator.set_uav_waypoints(agent.uav_id, getattr(agent, 'planned_route', None) or getattr(agent, 'waypoints', None))
            except Exception:
                pass
            # Propagate probmap-explore toggle into agents
            try:
                setattr(agent, 'enable_probmap_explore', bool(self.enable_probmap_explore))
            except Exception:
                pass

        # sim-level metrics (agent-originated only)
        self.metrics = {
            "events_detected": 0,
            "events_investigated": 0,
            "thermals_exploited": 0,
            "total_energy_saved": 0.0,
            "collisions": 0,
            "messages_sent": 0
        }

        # runtime traces
        self.traces = defaultdict(list)   # uav_id -> [{time_s, mode, x,y,z, wp_index}]
        self.mode_transitions = defaultdict(list)  # uav_id -> [(t, from, to)]
        self._last_mode = {}

        # live thermal tracking sets
        self._seen_exploited_thermals = set()
        self._seen_discovered_thermals = set()

        if self.enable_viz:
            # Ensure interactive mode and show the window
            try:
                plt.ion()
            except Exception:
                pass
            self.fig, self.ax = plt.subplots(figsize=(12, 10))
            try:
                self.fig.canvas.manager.set_window_title("EAGLE Simulation")
            except Exception:
                pass
            try:
                plt.show(block=False)
            except Exception:
                pass
            # Try to raise the GUI window to the foreground (TkAgg)
            try:
                manager = getattr(self.fig, 'canvas', None)
                if manager is not None:
                    manager = getattr(manager, 'manager', None)
                win = getattr(manager, 'window', None)
                if win is not None:
                    try:
                        # briefly set topmost to bring to front, then unset
                        win.wm_attributes('-topmost', 1)
                        win.wm_attributes('-topmost', 0)
                    except Exception:
                        pass
                # ensure initial draw
                try:
                    self.fig.canvas.draw_idle()
                except Exception:
                    pass
            except Exception:
                pass

    # ---------- agent setup ----------
    def _create_agents_from_waypoints(self, num_agents_opt: Optional[int]):
        n = planned_uav_count() if num_agents_opt is None else int(num_agents_opt)
        files = waypoint_files()

        if files and n != len(files):
            self.logger.info(f"[info] Overriding num_agents={n} -> {len(files)} (from waypoint files)")
            n = len(files)

        # running AOI bounds
        minx = miny =  float("inf")
        maxx = maxy = -float("inf")
        region_set = set()

        if not files and n == 0:
            raise RuntimeError("No waypoints found. Run coverage planner first or pass num_agents>0.")

        if not files:
            # default patrol(s)
            for i in range(n):
                agent_id = f"EAGLE_{i+1}"
                a = EAGLEAgent(self.config, agent_id, self.comm)
                a.battery_critical_pct = 8.0
                a.follow_plan_strict = not self.features
                bx = 2000 + (i % 3) * 3000
                by = 2000 + (i // 3) * 3000
                wps = [[bx, by, 400], [bx+2000, by, 400], [bx+2000, by+2000, 400], [bx, by+2000, 400], [bx, by, 400]]
                a.set_waypoints(wps)
                
                # after a.set_waypoints(wps) in the "default patrol(s)" branch
                try:
                    self.comm.register_agent(agent_id, a.pos)
                except Exception:
                    pass
                
                # optional: initialize pos for comms before first update
                try:
                    self.comm.update_agent_position(agent_id, a.pos)
                except Exception:
                    pass
                
                # AOI expand
                for x,y,_ in wps:
                    minx = min(minx, x); maxx = max(maxx, x)
                    miny = min(miny, y); maxy = max(maxy, y)
                self.agents.append(a)
                self.logger.info(f"Created {agent_id} (default route).")
        else:
            for i, fp in enumerate(files):
                with open(fp, "r") as f:
                    data = json.load(f)
                agent_id = data.get("mission_info", {}).get("uav_id", f"EAGLE_{i+1}")
                a = EAGLEAgent(self.config, agent_id, self.comm)
                a.battery_critical_pct = 8.0
                a.follow_plan_strict = not self.features
                wps = [[wp["x"], wp["y"], wp["z"]] for wp in data["waypoints"]]
                a.set_waypoints(wps)

                # >>> NEW: ensure comms network knows this agent for delivery
                try:
                    self.comm.register_agent(agent_id, a.pos)
                except Exception:
                    pass
                
                # optional: initialize pos for comms before first update
                try:
                    self.comm.update_agent_position(agent_id, a.pos)
                except Exception:
                    pass
                # <<< NEW

                # AOI expand + region
                for x,y,_ in wps:
                    minx = min(minx, x); maxx = max(maxx, x)
                    miny = min(miny, y); maxy = max(maxy, y)
                reg = data.get("mission_info", {}).get("region")
                if reg: region_set.add(reg)
                a.home_region = reg
                self.agents.append(a)
                self.logger.info(f"Created {agent_id} from {os.path.basename(fp)}.")

            # stash planner JSONs
            try:
                for fp in waypoint_files():
                    shutil.copy2(fp, os.path.join(self.out_dir, "plan", os.path.basename(fp)))
                if os.path.exists(WAYPOINTS_PLANNING_PATH):
                    shutil.copy2(WAYPOINTS_PLANNING_PATH, os.path.join(self.out_dir, "plan", "waypoints_planning.json"))
            except Exception as e:
                self.logger.info(f"[info] could not copy planner files: {e}")

        # finalize AOI with padding
        if math.isfinite(minx):
            pad = 500.0  # meters padding around all waypoints
            self.aoi_bounds = (minx - pad, maxx + pad, miny - pad, maxy + pad)  # (minx,maxx,miny,maxy)
        else:
            self.aoi_bounds = None
        # --- NEW: extend AOI using planning JSON full-region bounds if available ---
        try:
            planning_paths = [WAYPOINTS_PLANNING_PATH]
            if not os.path.isabs(WAYPOINTS_PLANNING_PATH):
                planning_paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), WAYPOINTS_PLANNING_PATH))
            for _pp in planning_paths:
                if os.path.exists(_pp):
                    with open(_pp, 'r', encoding='utf-8') as _pf:
                        _planning = json.load(_pf)
                    meta = _planning.get('meta', {})
                    # Prefer explicit aoi_bounds_xy (minx,maxx,miny,maxy)
                    p_bounds = meta.get('aoi_bounds_xy') or meta.get('aoi_bounds')
                    if p_bounds and isinstance(p_bounds, (list, tuple)) and len(p_bounds) == 4:
                        pminx, pmaxx, pminy, pmaxy = map(float, p_bounds)
                        if self.aoi_bounds is None:
                            self.aoi_bounds = (pminx, pmaxx, pminy, pmaxy)
                            self.logger.info(f"[AOI] Adopted planning bounds {self.aoi_bounds} from {os.path.basename(_pp)}")
                        else:
                            cminx, cmaxx, cminy, cmaxy = self.aoi_bounds
                            u_bounds = (min(cminx, pminx), max(cmaxx, pmaxx), min(cminy, pminy), max(cmaxy, pmaxy))
                            if u_bounds != self.aoi_bounds:
                                self.logger.info(f"[AOI] Expanded waypoint-derived AOI {self.aoi_bounds} -> {u_bounds} (union with planning bounds)")
                                self.aoi_bounds = u_bounds
                        break  # stop after first successful planning file
        except Exception as _e:
            try:
                self.logger.info(f"[AOI] Could not extend AOI from planning JSON: {_e}")
            except Exception:
                pass
        self.selected_boroughs = sorted(region_set)

        # Build planned path geometry (union of all agent waypoint segments)
        try:
            segs = []
            for a in self.agents:
                wps = getattr(a, "waypoints", []) or []
                if len(wps) < 2:
                    continue
                for i in range(len(wps) - 1):
                    (x1, y1, _z1) = wps[i]
                    (x2, y2, _z2) = wps[i + 1]
                    if (x1, y1) != (x2, y2):
                        segs.append(_SLine([(float(x1), float(y1)), (float(x2), float(y2))]))
            if segs:
                self._planned_path_geom = _SMultiLine(segs)
                self.logger.info(f"[path] Planned path geometry built with {len(segs)} segments.")
            else:
                self._planned_path_geom = None
        except Exception as _e:
            try:
                self.logger.info(f"[path] Could not build planned-path geometry: {_e}")
            except Exception:
                pass

    # ---------- run loop ----------
    def run(self):
        self.logger.info(f"Starting simulation with {len(self.agents)} agents.")

        for a in self.agents:
            a.arm()              # optional
            # a.takeoff(target_alt_m=400.0)  # keep disabled

        t0 = time.time()
        step = 0

        while not self._all_uavs_down():
            self.comm.set_sim_time(self.current_time)

            # environment step (spawn/expire events/thermals) – only in full mode
            if self.features:
                self.world.update(self.dt)
                if (step % 50 == 0):
                    try:
                        evs = self.world.get_active_events() or []
                        ths = self.world.get_active_thermals() or []
                        self.logger.info(f"[viz] active events={len(evs)} thermals={len(ths)}; AOI={self.aoi_bounds} boroughs={self.selected_boroughs}")
                    except Exception:
                        pass
                # Register newly spawned events and thermals with mission aggregator
                for event in self.world.get_active_events():
                    self.mission_aggregator.register_event_appearance(
                        event_id=getattr(event, 'id', f"event_{event.cx}_{event.cy}"),
                        spawn_t=self.current_time,
                        priority=getattr(event, 'level', 'Medium'),
                        region_id=getattr(event, 'region_id', "unknown"),
                        in_aoi=True,  # events in world are already within AOI
                        center=(float(event.cx), float(event.cy)),
                        radius=float(getattr(event, 'radius', 50.0))
                    )
                for thermal in self.world.get_active_thermals():
                    self.mission_aggregator.register_event_appearance(
                        event_id=getattr(thermal, 'id', f"thermal_{thermal.center[0]}_{thermal.center[1]}"),
                        spawn_t=self.current_time,
                        priority=thermal.condition,
                        region_id=getattr(thermal, 'region_id', "unknown"),
                        in_aoi=True,  # thermals in world are already within AOI
                        center=(float(thermal.center[0]), float(thermal.center[1])),
                        radius=float(getattr(thermal, 'radius', 50.0))
                    )

            # agent step
            self._update_agents()

            # comms
            self.comm.process_communications(self.current_time)

            # collisions
            self._check_collisions()

            # metrics (agents only)
            self._update_metrics()

            # viz/log
            if self.enable_viz and step % 10 == 0:
                self._draw()
            if self.features and step % 100 == 0:
                wm = self.world.get_metrics()
                self.logger.info(
                    f"world: actT={self.world.stats['active_thermals']} actE={self.world.stats['active_events']} "
                    f"EvDen={wm['event_density_per_km2']:.2f}/km²"
                )

            self.current_time += self.dt
            step += 1

        self.logger.info("Stop: all UAVs landed (battery critical).")
        self._save_results()

    # ---------- helpers ----------
    def _within_aoi(self, x: float, y: float) -> bool:
        if not self.aoi_bounds:
            return True
        minx, maxx, miny, maxy = self.aoi_bounds
        return (minx <= x <= maxx) and (miny <= y <= maxy)

    def _all_uavs_down(self) -> bool:
        return all(
            (a.flight_state == FlightState.LANDING and a.pos[2] <= 0.05) or (not a.is_active)
            for a in self.agents
        )

    def _render_mode(self, agent, avoidance_active: bool) -> str:
        """Map agent state (plus avoidance flag) to a render-mode label."""
        try:
            state = agent.flight_state.name.upper()
        except Exception:
            state = str(getattr(agent, "flight_state", "UNKNOWN")).upper()

        if avoidance_active:
            return "AVOID"
        if "INVEST" in state:                  # EVENT_INVESTIGATION
            return "INVEST"
        s = state
        if any(k in s for k in ("SOAR", "THERM", "GLID", "EXPLOIT")):
            return "THERMAL"                   # SOARING_*, GLIDING, EXPLOITATION
        if "LAND" in state:
            return "LAND"
        if "TAKE" in state:
            return "TAKEOFF"
        return "PATROL"

    def _log_sample(self, a, mode_label: str):
        wp_index = getattr(a, "current_wp_index", None)
        self.traces[a.uav_id].append({
            "time_s": float(self.current_time),
            "uav_id": a.uav_id,
            "mode": mode_label,
            "x": float(a.pos[0]), "y": float(a.pos[1]), "z": float(a.pos[2]),
            "wp_index": int(wp_index) if wp_index is not None else -1,
        })
        last = self._last_mode.get(a.uav_id)
        if last != mode_label:
            self.mode_transitions[a.uav_id].append(
                {"time_s": float(self.current_time), "from": last, "to": mode_label}
            )
            self._last_mode[a.uav_id] = mode_label

    def _live_counts(self):
        """Return (events_detected, hp_investigated, thermals_discovered, thermals_exploited)."""
        ev_detected, hp_investigated = set(), set()

        for a in self.agents:
            # events (use each UAV's event_value_log so it's real-time)
            for eid, rec in (a.event_value_log or {}).items():
                if rec.get("detected"):
                    ev_detected.add(eid)
                if rec.get("investigated") and str(rec.get("priority","")).lower() in ("high","hp","critical"):
                    hp_investigated.add(eid)

            # thermals discovered (union of all detected thermal IDs)
            self._seen_discovered_thermals |= set(getattr(a, "detected_thermal_ids", set()))

            # thermals exploited (capture entry into SOARING_EXPLOITATION)
            if a.flight_state == FlightState.SOARING_EXPLOITATION and a.current_thermal is not None:
                th_key = a._thermal_key(a.current_thermal.center,
                                        a.current_thermal.top_height,
                                        a.current_thermal.radius)
                self._seen_exploited_thermals.add(th_key)

        return (len(ev_detected),
                len(hp_investigated),
                len(self._seen_discovered_thermals),
                len(self._seen_exploited_thermals))

    def _update_agents(self):
        # Feed environment only in full mode
        if self.features:
            thermals = self.world.get_active_thermals()
            events = self.world.get_active_events()
            world_arg = self.world
        else:
            thermals, events, world_arg = [], [], None

        for i, a in enumerate(self.agents):
            # neighbors for collision avoidance (disabled)
            avoidance_active = False

            # lock per-tick plan strictness to the chosen mode
            a.follow_plan_strict = not self.features

            a.update(self.dt, self.current_time, thermals, events, world_arg)

            # --- On-demand probmap materialization for low-battery UAVs ---
            try:
                if self.thermals_enabled and (self.world.probmap is not None) and (a.battery_pct() <= PROBMAP_LOW_BATT_PCT):
                    # simple "summer afternoon" context; replace with real date-time if you have it
                    now_month, now_hour = 7, 14
                    self.world.ensure_prob_thermal_near(
                        xy=(float(a.pos[0]), float(a.pos[1])),
                        now_month=now_month,
                        now_hour=now_hour,
                        p_min=PROBMAP_MIN_PROB,
                        base=PROBMAP_SPAWN_BASE,
                        gain=PROBMAP_SPAWN_GAIN,
                        cooldown_s=PROBMAP_COOLDOWN_S,
                        near_radius_m=PROBMAP_NEAR_RADIUS_M,
                        jitter_sigma_m=PROBMAP_JITTER_SIGMA_M
                    )
            except Exception:
                pass

            # >>> NEW: keep comms position table current (enables delivery & range)
            try:
                self.comm.update_agent_position(a.uav_id, a.pos)
            except Exception:
                pass
            # <<< NEW

            if self.current_time % 10 < self.dt:
                a.broadcast_state()

            # log after update
            mode_label = self._render_mode(a, avoidance_active)
            self._log_sample(a, mode_label)

    def _check_collisions(self):
        d_safe = 100.0  # Default safe distance since CollisionAvoidance is disabled
        for i, a1 in enumerate(self.agents):
            for j in range(i + 1, len(self.agents)):
                a2 = self.agents[j]
                d = float(np.linalg.norm(a1.pos - a2.pos))
                if d < d_safe:
                    self.logger.warning(f"NEAR MISS: {a1.uav_id} vs {a2.uav_id} @ {d:.1f} m")
                    self.metrics["collisions"] += 1

    def _update_metrics(self):
        det, inv = set(), set()
        thermals = 0
        for a in self.agents:
            det.update(a.detected_event_ids)
            inv.update(a.investigated_event_ids)
            thermals += len(a.exploited_thermal_ids)
        self.metrics.update({
            "events_detected": len(det),
            "events_investigated": len(inv),
            "thermals_exploited": thermals,
            "messages_sent": self.comm.get_network_stats().get("delivered", 0),
            "total_energy_saved": float(sum(a.egain_J for a in self.agents)),
        })

    def _passes_aoi(self, x: float, y: float) -> bool:
        """Return True if (x,y) should be rendered given AOI toggle."""
        return self._within_aoi(x, y) if SHOW_ONLY_WITHIN_AOI else True

    def _inside_designated_regions(self, x: float, y: float) -> bool:
        """Check if a point lies inside any of the designated region polygons (if available)."""
        try:
            regs = getattr(self.world, "regions", []) or []
            if not regs:
                # If region shapes aren't available, fall back to name filter via world.selected_boroughs
                return True
            pt = _SPoint(float(x), float(y))
            for r in regs:
                name = getattr(r, "name", None)
                if name not in DESIGNATED_BOROUGHS:
                    continue
                geom = getattr(r, "geom", None)
                if geom is not None and geom.buffer(0).contains(pt):
                    return True
            return False
        except Exception:
            return True

    def _close_to_planned(self, x: float, y: float) -> bool:
        """Check proximity to the planned path geometry within PATH_PROXIMITY_M."""
        try:
            if self._planned_path_geom is None:
                # If no geometry, don't filter by proximity
                return True
            pt = _SPoint(float(x), float(y))
            d = float(self._planned_path_geom.distance(pt))
            return d <= float(PATH_PROXIMITY_M)
        except Exception:
            return True

    def _draw(self):
        self.ax.clear()

        mode_color = {
            "PATROL":  "#1f77b4",
            "INVEST":  "#2ca02c",
            "THERMAL": "#ff7f0e",
            "AVOID":   "#d62728",
            "TAKEOFF": "#7f7f7f",
            "LAND":    "#7f7f7f",
        }

        # ----- set AOI view window -----
        if self.aoi_bounds:
            minx,maxx,miny,maxy = self.aoi_bounds
            self.ax.set_xlim(minx, maxx)
            self.ax.set_ylim(miny, maxy)
            # draw AOI rectangle outline
            rect = mpatches.Rectangle((minx, miny), maxx-minx, maxy-miny,
                                      fill=False, ec="#444444", lw=1.5, ls="--", alpha=0.5)
            self.ax.add_patch(rect)

        # ----- UAV routes and traces -----
        for a in self.agents:
            if a.waypoints:
                xs = [wp[0] for wp in a.waypoints]
                ys = [wp[1] for wp in a.waypoints]
                self.ax.plot(xs, ys, "g--", alpha=0.30)

            samples = self.traces.get(a.uav_id, [])
            if samples:
                seg_start = 0
                for i in range(1, len(samples)+1):
                    if i == len(samples) or samples[i]["mode"] != samples[i-1]["mode"]:
                        seg = samples[seg_start:i]
                        col = mode_color.get(samples[seg_start]["mode"], "#1f77b4")
                        self.ax.plot([p["x"] for p in seg], [p["y"] for p in seg],
                                     linewidth=2.0, alpha=0.9, color=col)
                        seg_start = i

            self.ax.plot(a.pos[0], a.pos[1], "ko", markersize=5)
            L = 200.0
            dx, dy = L * np.sin(a.psi), L * np.cos(a.psi)
            self.ax.arrow(a.pos[0], a.pos[1], dx, dy, head_width=40, head_length=40,
                          fc="black", ec="black", alpha=0.6, length_includes_head=True)

            current_mode = self._render_mode(a, False)
            self.ax.text(a.pos[0]+80, a.pos[1],
                         f"{a.uav_id}\n{a.battery_pct():.0f}%\n{current_mode}",
                         fontsize=8,
                         bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.7))

        # ----- LIVE overlays (clipped to AOI) -----
        if self.features:
            # Events (filter: inside designated regions AND close to planned path)
            try:
                events = self.world.get_active_events() or []
                total_events = len(events)
                rendered_events = 0
                for e in events:
                    cx = float(getattr(e, "cx", getattr(e, "x", 0.0)))
                    cy = float(getattr(e, "cy", getattr(e, "y", 0.0)))
                    # Spatial filters
                    if not self._passes_aoi(cx, cy):
                        continue
                    if not self._inside_designated_regions(cx, cy):
                        continue
                    if not self._close_to_planned(cx, cy):
                        continue
                    rad = float(getattr(e, "radius", 50.0))
                    level = str(getattr(e, "level", "Medium"))
                    color = {"High":"crimson","Medium":"gold","Low":"lightskyblue"}.get(level, "gold")
                    t0  = float(getattr(e, "start_time", getattr(e, "start_time_s",
                                 getattr(e, "spawn_time", self.current_time))))
                    dur = float(getattr(e, "duration", getattr(e, "duration_s", 3600.0)))
                    age = max(0.0, self.current_time - t0)
                    life = max(1.0, dur)
                    alpha = float(np.clip(1.0 - age/life, 0.25, 0.9))
                    ring = mpatches.Circle((cx, cy), rad, fill=False, ec=color, lw=2.0, alpha=alpha, zorder=8)
                    self.ax.add_patch(ring)
                    self.ax.text(cx, cy, f"E:{level[0]}", fontsize=7, ha="center", va="center",
                                 color=color, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.6, ec="none"),
                                 zorder=9)
                    rendered_events += 1
                if total_events > 0 and rendered_events == 0:
                    self.logger.warning(f"[viz] {total_events} active events but 0 rendered inside AOI {self.aoi_bounds}; consider SHOW_ONLY_WITHIN_AOI=False")
            except Exception:
                pass

            # Thermals (filter: inside designated regions AND close to planned path)
            try:
                thermals = self.world.get_active_thermals() or []
                total_thermals = len(thermals)
                rendered_thermals = 0
                for th in thermals:
                    if hasattr(th, "center"):
                        cx, cy = float(th.center[0]), float(th.center[1])
                    else:
                        cx = float(getattr(th, "x", 0.0)); cy = float(getattr(th, "y", 0.0))
                    # Spatial filters
                    if not self._passes_aoi(cx, cy):
                        continue
                    if not self._inside_designated_regions(cx, cy):
                        continue
                    if not self._close_to_planned(cx, cy):
                        continue
                    r   = float(getattr(th, "radius", getattr(th, "radius_m", 150.0)))
                    cond = str(getattr(th, "condition", "Medium"))
                    color = {"High":"#7a0177","Medium":"#c51b8a","Low":"#f768a1"}.get(cond, "#c51b8a")
                    t0   = float(getattr(th, "spawn_time", getattr(th, "birth_time", self.current_time)))
                    life = float(getattr(th, "lifetime", getattr(th, "fade_time", 600.0)))
                    age  = max(0.0, self.current_time - t0)
                    alpha_edge = float(np.clip(1.0 - age/max(1.0, life), 0.25, 0.85))
                    fill_alpha = 0.10 + (0.20 if cond == "High" else 0.14 if cond == "Medium" else 0.08)
                    disk = mpatches.Circle((cx, cy), r, fc=color, ec="none", alpha=fill_alpha, zorder=6)
                    self.ax.add_patch(disk)
                    outline = mpatches.Circle((cx, cy), r, fill=False, ec=color, lw=1.5, alpha=alpha_edge, zorder=7)
                    self.ax.add_patch(outline)
                    self.ax.text(cx, cy, f"T:{cond[0]}", fontsize=7, ha="center", va="center",
                                 color="white", bbox=dict(boxstyle="round,pad=0.15", facecolor=color, alpha=0.6, ec="none"),
                                 zorder=9)
                    rendered_thermals += 1
                if total_thermals > 0 and rendered_thermals == 0:
                    self.logger.warning(f"[viz] {total_thermals} active thermals but 0 rendered inside AOI {self.aoi_bounds}; consider SHOW_ONLY_WITHIN_AOI=False")
            except Exception:
                pass

            # Hotspot circles (probmap) overlay
            try:
                if self.thermals_enabled and self.overlay_hotspots and getattr(self.world, 'hotspots', None):
                    for hs in self.world.hotspots:
                        ctr = hs.get('center'); r = hs.get('radius_m') or 0.0
                        if not ctr or r <= 0:
                            continue
                        cx, cy = float(ctr[0]), float(ctr[1])
                        if not self._passes_aoi(cx, cy):
                            continue
                        circ = mpatches.Circle((cx, cy), r, fill=False, ec='#222222', lw=2.0, ls='--', alpha=0.7, zorder=3)
                        self.ax.add_patch(circ)
                        self.ax.text(cx, cy, 'HS', fontsize=7, ha='center', va='center',
                                     color='black', bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.5, ec='none'),
                                     zorder=4)
            except Exception:
                pass

            # Static hotspot-circle overlays from CSV (if loaded)
            try:
                if self.thermals_enabled and self.overlay_hotspots and getattr(self, "hotspot_circles", None):
                    for hs in self.hotspot_circles:
                        (cx, cy) = hs["center"]; r = float(hs["radius_m"])
                        if not self._passes_aoi(cx, cy):
                            continue
                        circ = mpatches.Circle((cx, cy), r, fill=False, ec="#0044cc", lw=2.0, ls="--", alpha=0.8, zorder=3)
                        self.ax.add_patch(circ)
                        self.ax.text(cx, cy, 'HS', fontsize=7, ha='center', va='center',
                                     color='white', bbox=dict(boxstyle='round,pad=0.15', facecolor="#0044cc", alpha=0.65, ec='none'),
                                     zorder=4)
            except Exception:
                pass

            # legend
            legend_evt = [plt.Line2D([0],[0], color=c, lw=2, label=f"Event {k}")
                          for k,c in (("High","crimson"),("Medium","gold"),("Low","lightskyblue"))]
            legend_th  = [plt.Line2D([0],[0], color=c, lw=2, label=f"Thermal {k}")
                          for k,c in (("High","#7a0177"),("Medium","#c51b8a"),("Low","#f768a1"))]
            self.ax.legend(handles=legend_evt + legend_th, loc="upper left", fontsize=8, framealpha=0.85)

        ev_det, hp_inv, th_disc, th_expl = self._live_counts()
        self.ax.set_title(
            f"EAGLE – t={self.current_time:.0f}s | "
            f"Events: {ev_det} detected, {hp_inv} HP investigated | "
            f"Thermals: {th_disc} discovered, {th_expl} exploited"
        )
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.grid(True, alpha=0.2)
        plt.pause(0.001)

    def _save_results(self):
        # metrics
        with open(os.path.join(self.out_dir, "json", "eagle_metrics.json"), "w") as f:
            json.dump(self.metrics, f, indent=2)

        # comms file (try to save into folder; else move if writer uses fixed name)
        try:
            self.comm.save_message_log(os.path.join(self.out_dir, "json", "eagle_comms.json"))
        except TypeError:
            self.comm.save_message_log()
            for name in ("eagle_comms.json", "message_log.json"):
                if os.path.exists(name):
                    shutil.move(name, os.path.join(self.out_dir, "json", name))

        # trajectory log
        with open(os.path.join(self.out_dir, "json", "trajectory_log.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["time_s","uav_id","mode","x","y","z","wp_index"])
            wr.writeheader()
            for uid, samples in self.traces.items():
                for s in samples:
                    wr.writerow(s)

        # per-UAV CSVs
        for uid, samples in self.traces.items():
            with open(os.path.join(self.out_dir, "json", f"{uid}_trajectory.csv"), "w", newline="") as f2:
                wr2 = csv.DictWriter(f2, fieldnames=["time_s","uav_id","mode","x","y","z","wp_index"])
                wr2.writeheader()
                for s in samples:
                    wr2.writerow(s)

        # mode transitions
        with open(os.path.join(self.out_dir, "json", "mode_transitions.json"), "w") as f:
            json.dump(self.mode_transitions, f, indent=2)

        # final snapshot
        snap = {
            "simulation_time": self.current_time,
            "metrics": self.metrics,
            "agents": [
                {
                    "id": a.uav_id,
                    "position": [float(a.pos[0]), float(a.pos[1]), float(a.pos[2])],
                    "battery_pct": float(a.battery_pct()),
                    "events_detected": len(a.detected_event_ids),
                    "events_investigated": len(a.investigated_event_ids),
                    "thermals_exploited": len(a.exploited_thermal_ids),
                    "state": a.flight_state.value
                } for a in self.agents
            ]
        }
        with open(os.path.join(self.out_dir, "json", "eagle_final_snapshot.json"), "w") as f:
            json.dump(snap, f, indent=2)

        # plots
        self._save_3d_plot()          # global
        self._save_per_uav_3d_plots() # per UAV

        # Export mission aggregator results
        self.mission_aggregator.export_all()

        self.logger.info(f"Results saved in: {self.out_dir}")

    def _save_3d_plot(self):
        # color map for render modes
        mode_color = {
            "PATROL":  "#1f77b4",   # blue
            "INVEST":  "#2ca02c",   # green
            "THERMAL": "#ff7f0e",   # orange
            "AVOID":   "#d62728",   # red
            "TAKEOFF": "#7f7f7f",   # gray
            "LAND":    "#7f7f7f",   # gray
        }

        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection="3d")

        # planned routes: dashed gray through waypoints
        for a in self.agents:
            if a.waypoints:
                xs = [wp[0] for wp in a.waypoints]
                ys = [wp[1] for wp in a.waypoints]
                zs = [wp[2] for wp in a.waypoints]
                ax.plot(xs, ys, zs, linestyle="--", linewidth=1.2, color="#555555", alpha=0.7)
                ax.scatter(xs, ys, zs, s=6, c="black")  # small waypoint dots

        # actual segmented trajectories by mode
        for a in self.agents:
            samples = self.traces.get(a.uav_id, [])
            if not samples:
                continue
            # mark start and end
            ax.scatter(samples[0]["x"], samples[0]["y"], samples[0]["z"], marker="*", s=80, c="k")
            ax.scatter(samples[-1]["x"], samples[-1]["y"], samples[-1]["z"], marker="s", s=40, c="k")

            # segment by mode
            seg_start = 0
            for i in range(1, len(samples)+1):
                if i == len(samples) or samples[i]["mode"] != samples[i-1]["mode"]:
                    seg = samples[seg_start:i]
                    color = mode_color.get(samples[seg_start]["mode"], "#1f77b4")
                    ax.plot([p["x"] for p in seg], [p["y"] for p in seg], [p["z"] for p in seg],
                            linewidth=2.0, alpha=0.9, color=color, label=None)
                    seg_start = i

        # overlays only in full mode
        if self.features:
            # active events at end as ground rings
            try:
                final_events = self.world.get_active_events()
                for e in final_events:
                    level = getattr(e, "level", "Low")
                    rad = float(getattr(e, "radius", 50.0))
                    cx = float(getattr(e, "cx", getattr(e, "x", 0.0)))
                    cy = float(getattr(e, "cy", getattr(e, "y", 0.0)))
                    color = {"High":"crimson","Medium":"gold","Low":"lightgray"}.get(level, "lightgray")
                    theta = np.linspace(0, 2*np.pi, 64)
                    ax.plot(cx + rad*np.cos(theta), cy + rad*np.sin(theta), np.zeros_like(theta),
                            linewidth=1.0, alpha=0.5, color=color)
            except Exception:
                pass

            # active thermals at end as translucent cylinders
            try:
                finals = self.world.get_active_thermals()
                for th in finals:
                    cx = float(getattr(th, "cx", getattr(th, "x", 0.0)))
                    cy = float(getattr(th, "cy", getattr(th, "y", 0.0)))
                    r  = float(getattr(th, "radius_m", getattr(th, "radius", 150.0)))
                    z0 = float(getattr(th, "z_base_m", getattr(th, "z_base", 0.0)))
                    z1 = float(getattr(th, "z_top_m",  getattr(th, "z_top", 1000.0)))
                    tt = np.linspace(0, 2*np.pi, 40)
                    zz = np.linspace(z0, z1, 2)
                    for z in zz:
                        ax.plot(cx + r*np.cos(tt), cy + r*np.sin(tt), z*np.ones_like(tt),
                                linewidth=0.8, alpha=0.35, color="#ff7f0e")
            except Exception:
                pass

        # optional hotspot ground outlines
        try:
            if self.overlay_hotspots and getattr(self.world, 'hotspots', None):
                for hs in self.world.hotspots:
                    ctr = hs.get('center'); r = hs.get('radius_m') or 0.0
                    if not ctr or r <= 0:
                        continue
                    cx, cy = float(ctr[0]), float(ctr[1])
                    tt = np.linspace(0, 2*np.pi, 100)
                    ax.plot(cx + r*np.cos(tt), cy + r*np.sin(tt), np.zeros_like(tt),
                            color="#222222", linestyle='--', linewidth=1.2, alpha=0.7)
        except Exception:
            pass

        # static hotspot ground outlines from CSV
        try:
            if self.overlay_hotspots and getattr(self, "hotspot_circles", None):
                tt = np.linspace(0, 2*np.pi, 100)
                for hs in self.hotspot_circles:
                    cx, cy = hs["center"]; r = float(hs["radius_m"])
                    ax.plot(cx + r*np.cos(tt), cy + r*np.sin(tt), np.zeros_like(tt),
                            color="#0044cc", linestyle="--", linewidth=1.6, alpha=0.8)
        except Exception:
            pass

        # legend for modes
        mode_lines = [plt.Line2D([0],[0], color=c, lw=3, label=k.title()) for k,c in mode_color.items()]
        planned_line = plt.Line2D([0],[0], color="#555555", lw=1.2, ls="--", label="Planned route")
        wp_dot = plt.Line2D([0],[0], color="black", marker="o", lw=0, markersize=4, label="Waypoints")
        hotspot_patch = plt.Line2D([0],[0], color="#222222", lw=2, ls='--', label='Hotspot (probmap)')
        legend_handles = [planned_line, wp_dot] + ([hotspot_patch] if self.overlay_hotspots else []) + mode_lines
        ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

        ax.set_title(f"UAV Flight Paths (3D) – t={self.current_time:.0f}s")
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        try: ax.set_box_aspect([1,1,0.4])
        except Exception: pass
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "plots", "flight_paths_3d.png"), dpi=180)
        plt.close(fig)

    def _save_per_uav_3d_plots(self):
        mode_color = {
            "PATROL":  "#1f77b4",
            "INVEST":  "#2ca02c",
            "THERMAL": "#ff7f0e",
            "AVOID":   "#d62728",
            "TAKEOFF": "#7f7f7f",
            "LAND":    "#7f7f7f",
        }

        for a in self.agents:
            samples = self.traces.get(a.uav_id, [])
            if not samples:
                continue

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")

            # planned route for this UAV
            if a.waypoints:
                xs = [wp[0] for wp in a.waypoints]
                ys = [wp[1] for wp in a.waypoints]
                zs = [wp[2] for wp in a.waypoints]
                ax.plot(xs, ys, zs, linestyle="--", linewidth=1.4, color="#555555", alpha=0.9, label="Planned")
                ax.scatter(xs, ys, zs, s=10, c="black", label="Waypoints")

            # actual segmented by mode
            seg_start = 0
            for i in range(1, len(samples)+1):
                if i == len(samples) or samples[i]["mode"] != samples[i-1]["mode"]:
                    seg = samples[seg_start:i]
                    col = mode_color.get(samples[seg_start]["mode"], "#1f77b4")
                    ax.plot([p["x"] for p in seg], [p["y"] for p in seg], [p["z"] for p in seg],
                            linewidth=2.2, alpha=0.95, color=col)
                    seg_start = i

            # start/end markers
            ax.scatter(samples[0]["x"], samples[0]["y"], samples[0]["z"], marker="*", s=90, c="k")
            ax.scatter(samples[-1]["x"], samples[-1]["y"], samples[-1]["z"], marker="s", s=60, c="k")

            # cosmetics
            ax.set_title(f"{a.uav_id} – Planned vs Actual (3D)")
            ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
            try: ax.set_box_aspect([1,1,0.5])
            except Exception: pass

            # legend (compact)
            legend_lines = [
                plt.Line2D([0],[0], color="#555555", lw=1.4, ls="--", label="Planned"),
                plt.Line2D([0],[0], color="black", marker="o", lw=0, markersize=5, label="Waypoints"),
            ] + [plt.Line2D([0],[0], color=c, lw=3, label=k.title()) for k,c in mode_color.items()]
            ax.legend(handles=legend_lines, fontsize=7, loc="upper right")

            plt.tight_layout()
            fname = os.path.join(self.out_dir, "plots", f"{a.uav_id}_3d.png")
            plt.savefig(fname, dpi=180)
            plt.close(fig)


if __name__ == "__main__":
    # Ask whether to run without thermals (thermal-free baseline)
    try:
        ans_no_therm = input(
            "Do you want me to run the simulation without thermal? (yes/no): "
        ).strip().lower()
    except Exception:
        ans_no_therm = "no"
    thermals_enabled = not (ans_no_therm in ("y", "yes", "true", "1"))

    try:
        ans_overlay = input(
            "Do you want to enable the prob map overlay (hotspot overlay)?\n"
            "Type yes to enable it, or no to disable it: "
        ).strip().lower()
    except Exception:
        ans_overlay = "yes"
    overlay_hotspots = (ans_overlay in ("y", "yes", "true", "1")) and thermals_enabled

    # Blocking yes/no for probabilistic map exploration feature
    prob_ans = None
    while prob_ans not in ("yes", "no"):
        try:
            prob_ans = input(
                "Enable probabilistic map search for low-battery with no live/peer thermal? (yes/no): "
            ).strip().lower()
        except Exception:
            # default to 'no' if stdin not available
            prob_ans = "no"
    probmap_explore_enabled = (prob_ans == "yes")

    try:
        ans_gui = input(
            "Do you want to run the simulation with GUI or without GUI?\n"
            "Type GUI to run with the graphical interface, or type WITHOUT to run headless (no GUI): "
        ).strip().lower()
    except Exception:
        ans_gui = "gui"

    enable_gui = ans_gui in ("gui", "with", "with gui", "y", "yes", "1", "true")

    # Respect explicit user choice via env for downstream code
    os.environ["EAGLE_VIZ"] = "1" if enable_gui else "0"
    # Configure plotting mode
    if enable_gui:
        os.environ["EAGLE_PLOTS_HEADLESS"] = "0"
        # Try to force an interactive backend if available
        try:
            import matplotlib
            matplotlib.use("TkAgg", force=True)
        except Exception:
            pass
    else:
        os.environ["EAGLE_PLOTS_HEADLESS"] = "1"

    sim = EAGLESimulation(
        num_agents=None,
        dt=1.0,
        enable_visualization=enable_gui,
        overlay_hotspots=overlay_hotspots,
        probmap_explore_enabled=probmap_explore_enabled,
        thermals_enabled=thermals_enabled,
        max_wall_clock_hours=None
    )
    try:
        sim.run()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")