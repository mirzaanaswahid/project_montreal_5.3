#!/usr/bin/env python3

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple, Set, Any

from config import PhoenixConfig, UTM_CRS, PROBMAP_META_PATH
from communication import CommunicationNetwork, MessageType, Message
from thermals import Thermal, load_hotspots_from_csv
import os, json
try:
    import pyproj
except Exception:  # pragma: no cover
    pyproj = None
from events import GroundEvent
from mission_logging import FlightLogger

# ========================= Enums & dataclasses =========================

class FlightState(Enum):
    """UAV Flight States as defined in Section 3"""
    TAKEOFF = "TAKEOFF"
    NOMINAL_PATROL = "NOMINAL_PATROL"
    EVENT_INVESTIGATION = "EVENT_INVESTIGATION"
    SOARING_EXPLORATION = "SOARING_EXPLORATION"
    SOARING_EXPLOITATION = "SOARING_EXPLOITATION"
    GLIDING = "GLIDING"
    LANDING = "LANDING"  # Safe or Emergency


class AgentTier(Enum):
    """Agent health tiers used for eligibility gates"""
    HEALTHY_NOMINAL_STATE = "healthy_nominal_state"   # UAVs at operational altitude, healthy, nominal flight
    HEALTHY_SOARING       = "healthy_soaring"         # UAVs healthy but currently soaring


class ThermalPolicy(Enum):
    STRICT_ALT = 0   # no net Δh; motor-off savings only
    ALT_BAND   = 1   # allow Δh within [hmin, hmax]


@dataclass
class TaskOffer:
    """Tracks a one-shot task offer (request–accept, not an auction)"""
    task_id: str
    task_type: str  # "EVENT" or "THERMAL"
    payload: Any    # GroundEvent or Thermal (or dict)
    initiator_id: str
    start_time: float
    deadline_s: float
    tier_gate: str  # AgentTier.value
    accepts: List[Tuple[str, float, str]]  # [(agent_id, metric, tier)]
    resolved: bool = False
    assignee: Optional[str] = None


# =============================== Agent =================================

class EAGLEAgent:
    """
    EAGLE UAV agent with 7-state flight model and cooperative decision framework.
    """

    def __init__(self,
                 cfg: PhoenixConfig,
                 uav_id: str,
                 comm_network: CommunicationNetwork,
                 home_region: Optional[str] = None):

        # Basic identification
        self.cfg = cfg
        self.uav_id = uav_id
        self.home_region = home_region
        
        # Flight logging
        self.log = FlightLogger(self.uav_id)
        self.flight_logger = FlightLogger(uav_id=self.uav_id)
        self._last_state_str = None

        # Core flight state - using new state model
        self.flight_state = FlightState.TAKEOFF  # Start with takeoff
        self.pos = np.zeros(3)  # [x, y, z] position (m, UTM CRS)
        self.V_h = 0.0          # horizontal airspeed (m/s)
        self.vz = 0.0           # vertical speed (m/s)
        self.psi = 0.0          # heading (rad)
        self.t = 0.0            # sim time (s)
        self.energy_wh = cfg.batt_capacity_wh
        self.throttle = 0.0
        self.P_elec = 0.0             # no avionics baseline

        # Navigation
        self.waypoints: List[np.ndarray] = []
        self.current_wp_index = -1
        self.target_alt = cfg.altitude_ref_m  # 400m nominal
        self.target_speed = 0.0
        self.target_heading = 0.0
        self.heading = self.psi
        self.dt = 1.0

        # Ping-pong waypoint navigation
        self.ping_pong = True
        self.wp_dir = +1                    # +1 forward, −1 backward
        self.wp_accept_radius_m = 100.0     # 50–150 m is typical
        self.land_on_route_end = False      # prevent "land at end of list"
        self.follow_plan_strict = False     # allow thermal exploitation and event investigation

        # Environment
        self.current_thermals: List[Thermal] = []
        self.current_events: List[GroundEvent] = []

        # State sets
        self.detected_event_ids: Set[str] = set()
        self.investigated_event_ids: Set[str] = set()
        self.detected_thermal_ids: Set[str] = set()
        self.exploited_thermal_ids: Set[str] = set()

        # Agent lifecycle management
        self.is_active: bool = True
        self.armed: bool = False
        self.landing_started_at: Optional[float] = None
        self.assume_land_after_s: float = getattr(cfg, "assumed_landing_time_s", 10.0)
        self.mission_completed: bool = False

        # --- Hotspot fallback knobs (optional cfg) ---
        self.hotspot_csv_path: Optional[str] = getattr(cfg, 'hotspot_csv_path', None)
        self.hotspot_search_radius_m: float = float(getattr(cfg, 'hotspot_search_radius_m', 800.0))
        self.hotspot_loiter_radius_m: float = float(getattr(cfg, 'hotspot_loiter_radius_m', 300.0))
        self.hotspot_loiter_timeout_s: float = float(getattr(cfg, 'hotspot_loiter_timeout_s', 60.0))
        self.hotspot_max_orbits: int = int(getattr(cfg, 'hotspot_max_orbits', 2))
        self.hotspot_rank_mode: str = str(getattr(cfg, 'hotspot_rank_mode', 'prob_then_dist'))

        # One-time hotspot load (centers in sim CRS)
        try:
            self.hotspots = self._load_hotspots_in_sim_crs(self.hotspot_csv_path)
        except Exception:
            self.hotspots = []
        # Runtime toggle: enable using probabilistic map for exploration
        self.enable_probmap_explore: bool = False
        # Hotspot navigation plan and state
        self._hotspot_plan = None  # {"targets": [(cx,cy,r,p), ...], "i": 0}
        self._hotspot_prev_angle = None
        self._hotspot_accum_angle = 0.0
        self._hotspot_orbits_completed = 0
        self._hotspot_loiter_started_at: Optional[float] = None
        self._world = None  # set each update for AOI checks

        # Event investigation
        self.event_center: Optional[np.ndarray] = None
        self.event_radius = 50.0  # default loiter radius (m)
        self.current_event: Optional[GroundEvent] = None
        self._is_fallback: bool = False
        self._orbit_prev_angle: Optional[float] = None   # angle around event center (rad)
        self._orbit_accum_angle: float = 0.0            # accumulated absolute turn (rad)

        # Thermal exploitation
        self.current_thermal: Optional[Thermal] = None
        self.exploitation_start_time = 0.0
        self._inside_thermal = False
        self._thermal_candidate: Optional[Thermal] = None  # For exploration phase
        self._open_thermal_offer_id: Optional[str] = None

        # Route
        self.planned_route: List[np.ndarray] = []

        # Communication
        self.comm = comm_network
        self.comm.register_agent(uav_id, self.pos)
        self.peer_states: Dict[str, Dict[str, Any]] = {}

        # ===== Task offers (replaces auctions) =====
        self.active_offers: Dict[str, TaskOffer] = {}
        self.offer_deadline_default = getattr(cfg, 'eagle_offer_deadline_s', 5.0)
        self.offer_tier_sequence = [
            AgentTier.HEALTHY_NOMINAL_STATE.value,
            AgentTier.HEALTHY_SOARING.value,
        ]

        # Assignments
        self.assigned_event: Optional[GroundEvent] = None
        self.assigned_thermal: Optional[Thermal] = None

        # EAGLE parameters
        self.benefit_threshold = getattr(cfg, 'eagle_benefit_threshold_j', 500.0)

        # Thermal broadcast timer
        self._last_th_broadcast = -1e9

        # Thermal policy
        self.thermal_policy = ThermalPolicy.STRICT_ALT
        self.alt_band = (self.cfg.altitude_ref_m - self.cfg.alt_band_m,
                         self.cfg.altitude_ref_m + self.cfg.alt_band_m)

        # Realistic gliding characteristics (configurable)
        # Typical small fixed-wing L/D ~ 10–15; best-glide near V_range_opt.
        self.glide_ratio = float(getattr(self.cfg, "glide_ratio", 12.0))
        self.V_best_glide = float(getattr(self.cfg, "V_best_glide",
                                          getattr(self.cfg, "V_range_opt",
                                                  getattr(self.cfg, "cruise_speed", 15.0))))
        # Sink rate bounds to keep dynamics reasonable (m/s)
        self.min_sink_rate = float(getattr(self.cfg, "min_sink_rate", 0.5))
        self.max_sink_rate = float(getattr(self.cfg, "max_sink_rate", 1.0))

        # Energy management thresholds
        self.battery_critical_pct = 10.0  # Emergency landing
        self.battery_low_pct = 50.0       # Followers consider thermals at/below 50%
        self.battery_proactive_pct = 50.0 # keep same so "proactive" is effectively off

        # Objectives accounting
        self.cmotor_J = 0.0  # Σ u * P_shaft * dt when motor-on
        self.egain_J  = 0.0  # Σ claimed thermal benefit
        self._thermal_gain_booked = False

        # Mission value parameters & log (Objective 1)
        self.obj1_weights = {
            "Low": 1.0, "L": 1.0,
            "Medium": 2.0, "M": 2.0,
            "High": 4.0, "H": 4.0, "HP": 4.0, "Critical": 4.0
        }
        self.obj1_alpha = 1.0
        self.obj1_beta  = 2.0
        self.obj1_lambda = 0.1

        # Reference powered-flight baseline for benefit score
        self.V_ref = getattr(cfg, "V_range_opt", cfg.cruise_speed)  # [m/s]
        self.P_ref = self._cruise_power(self.V_ref)                 # [W]

        self.event_value_log: Dict[str, Dict[str, Any]] = {}

        # Probabilistic map placeholders
        self._probmap_loaded = False
        self._probmap_meta = None
        self._probmap = None
        self._avg_metrics = None
        self._lc_ds = None
        self._grid_affine = None
        self._grid_crs = None
        self._season_map = None
        self._tod_map = None
        self._lc_code_to_idx = None
        self._to_grid_transform = None
        self._regions_catalog = None
        self._home_region_poly = None
        self._neighbor_regions = None

        # Thermal detection margin for proximity-based discovery
        self.thermal_detect_margin_m = getattr(self.cfg, "thermal_detect_margin_m", 50.0)
        
        # Cache of peer-broadcast thermals (keyed by thermal_id)
        self.peer_thermals: Dict[str, dict] = {}
        # use cfg override for TTL if present
        self.peer_thermal_ttl_s = getattr(self.cfg, "peer_thermal_ttl_s", 120.0)
        
        # distance gates & spacing (new)
        self.healthy_distance_gate_m = getattr(cfg, "healthy_distance_gate_m", 150.0)
        self.low_distance_gate_m     = getattr(cfg, "low_distance_gate_m", 1000.0)
        self.coex_spacing_m          = getattr(cfg, "coex_spacing_m", 25.0)

        # ========================= Patrol handover (task-offer style) =========================
        # --- 1) state holder ---
        self._handover_ctx = None  # {"task_id":str,"deadline":float,"offers":[(aid,dist,batt)]}

    def _load_hotspots_in_sim_crs(self, csv_path_opt: Optional[str]):
        hs = load_hotspots_from_csv(csv_path_opt) or []
        if not hs:
            return []
        # If pyproj and metadata are available, transform from raster_crs -> UTM_CRS
        try:
            if pyproj is None:
                return hs
            meta_path = PROBMAP_META_PATH
            if meta_path and os.path.isfile(meta_path):
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                raster_crs = meta.get('raster_crs') or meta.get('grid_crs')
                if raster_crs and str(raster_crs) != str(UTM_CRS):
                    tr = pyproj.Transformer.from_crs(raster_crs, UTM_CRS, always_xy=True)
                    out = []
                    for h in hs:
                        try:
                            cx = float(h.get('cx', h.get('x')))
                            cy = float(h.get('cy', h.get('y')))
                            tx, ty = tr.transform(cx, cy)
                            r = float(h.get('radius_m', h.get('radius', 338.6)))
                            pm = h.get('prob_mean')
                            out.append({'cx': tx, 'cy': ty, 'radius_m': r, 'prob_mean': pm})
                        except Exception:
                            continue
                    return out
        except Exception:
            return hs
        return hs

    # --------------------------- Properties ----------------------------
    @property
    def vel(self) -> np.ndarray:
        return np.array([self.V_h * math.sin(self.psi),
                         self.V_h * math.cos(self.psi),
                         self.vz])

    @property
    def wind_xy(self) -> np.ndarray:
        return np.zeros(2)

    @property
    def tnow(self) -> float:
        return self.t

    def ground_speed(self, airspeed: float) -> float:
        return max(1.0, airspeed)

    def battery_pct(self) -> float:
        return 100.0 * self.energy_wh / max(self.cfg.batt_capacity_wh, 1e-6)

    def _battery_band(self) -> str:
        """Return 'CRITICAL' (<=10%), 'LOW' (10–50%], or 'HEALTHY' (>50%)."""
        pct = float(self.battery_pct())
        if pct <= self.battery_critical_pct:
            return "CRITICAL"
        if pct <= self.battery_low_pct:
            return "LOW"
        return "HEALTHY"

    def _low_batt_peers_in_thermal(self, th) -> int:
        """Count low-battery peers already circling this thermal (≈inside its radius)."""
        c = np.array(th.center[:2], dtype=float)
        r = float(getattr(th, "radius", 50.0))
        count = 0
        for aid, ps in (self.peer_states or {}).items():
            if aid == self.uav_id:
                continue
            pos = ps.get("position")
            if pos is None:
                continue
            d = float(np.linalg.norm(np.array(pos[:2], dtype=float) - c))
            if d <= (r + self.coex_spacing_m):
                batt = float(ps.get("battery_pct") or ps.get("battery_level") or 0.0)
                if 10.0 < batt <= 50.0:
                    count += 1
        return count

    # ------------------------- State Transitions -------------------------
    def _can_transition(self, from_state: FlightState, to_state: FlightState) -> bool:
        """Validate state transitions according to the state machine."""
        valid_transitions = {
            FlightState.TAKEOFF: [FlightState.NOMINAL_PATROL, FlightState.LANDING],

            # allow direct exploit when a thermal is nearby
            FlightState.NOMINAL_PATROL: [
                FlightState.EVENT_INVESTIGATION,
                FlightState.SOARING_EXPLORATION,
                FlightState.SOARING_EXPLOITATION,  # <-- ADDED
                FlightState.LANDING
            ],

            FlightState.EVENT_INVESTIGATION: [FlightState.NOMINAL_PATROL, FlightState.SOARING_EXPLORATION, FlightState.LANDING],
            FlightState.SOARING_EXPLORATION: [
                FlightState.SOARING_EXPLOITATION,
                FlightState.NOMINAL_PATROL,
                FlightState.LANDING
            ],
            FlightState.SOARING_EXPLOITATION: [
                FlightState.GLIDING,
                FlightState.EVENT_INVESTIGATION,
                FlightState.LANDING
            ],

            # allow grabbing a thermal while gliding through it
            FlightState.GLIDING: [
                FlightState.NOMINAL_PATROL,
                FlightState.SOARING_EXPLORATION,
                FlightState.SOARING_EXPLOITATION,  # <-- ADDED
                FlightState.LANDING
            ],

            FlightState.LANDING: []
        }
        return to_state in valid_transitions.get(from_state, [])

    def _thermal_here(self) -> Optional[Thermal]:
        """Return a thermal we are currently inside (range + altitude), else None."""
        for th in (self.current_thermals or []):
            if hasattr(th, "active") and not th.active(self.t):
                continue
            dist_xy = float(np.linalg.norm(self.pos[:2] - np.array(th.center)))
            alt_ok = (self.pos[2] >= float(getattr(th, "base_height", 0.0))) and (self.pos[2] <= float(th.top_height))
            if dist_xy <= float(getattr(th, "radius", 50.0)) and alt_ok:
                return th
        return None

    def _thermal_detectable(self, th, margin_m: float = None) -> bool:
        """Check if a thermal is detectable by proximity (within radius + margin)."""
        m = self.thermal_detect_margin_m if margin_m is None else float(margin_m)
        if hasattr(th, "active") and not th.active(self.t):
            return False
        dist_xy = float(np.linalg.norm(self.pos[:2] - np.array(th.center)))
        radius = float(getattr(th, "radius", 50.0))
        # Detect if we are inside OR within margin distance of the boundary
        return dist_xy <= (radius + m)

    def _nearby_thermal_for_auto_exploit(self, proximity_m: float = 100.0) -> Optional[Thermal]:
        """If any live thermal is within (radius + proximity_m) and altitude band, return it."""
        for th in (self.current_thermals or []):
            if hasattr(th, "active") and not th.active(self.t):
                continue
            dist_xy = float(np.linalg.norm(self.pos[:2] - np.array(th.center)))
            if dist_xy <= float(getattr(th, "radius", 50.0)) + float(proximity_m):
                alt_ok = (self.pos[2] >= float(getattr(th, "base_height", 0.0))) and (self.pos[2] <= float(th.top_height))
                if alt_ok:
                    return th
        return None

    def _purge_expired_peer_thermals(self, t: float):
        """Remove stale/expired peer thermals."""
        kill: List[str] = []
        for th_id, d in self.peer_thermals.items():
            end_t   = float(d.get("end_time", 1e12))
            recv_at = float(d.get("received_at", -1e12))
            if t >= end_t or (t - recv_at) > float(self.peer_thermal_ttl_s):
                kill.append(th_id)
        for k in kill:
            self.peer_thermals.pop(k, None)

    def _get_best_peer_thermal(self, t: float) -> Optional[Thermal]:
        """Pick a peer-broadcast thermal if it passes band distance + benefit gates."""
        self._purge_expired_peer_thermals(t)

        band = self._battery_band()
        if band == "CRITICAL":
            return None  # landing; ignore thermals

        # distance gate by band
        d_gate = self.healthy_distance_gate_m if band == "HEALTHY" else self.low_distance_gate_m

        best_msg = None
        best_B = -1e18

        for th_id, d in self.peer_thermals.items():
            # live window
            t0 = float(d.get("spawn_time", -1e12)); t1 = float(d.get("end_time", 1e12))
            if not (t0 <= t < t1):
                continue

            # distance to center
            center = np.array(d.get("position", self.pos[:2]), dtype=float)
            dist_m = float(np.linalg.norm(self.pos[:2] - center))
            if dist_m > d_gate:
                continue  # too far for my band

            # benefit gate
            B = float(self.calculate_thermal_benefit(d))
            if B < float(self.benefit_threshold):
                continue

            if B > best_B:
                best_B = B
                best_msg = d

        if best_msg is None:
            return None
        return self._deserialize_task_payload("THERMAL", best_msg)

    def _transition_to_state(self, new_state: FlightState):
        """Execute state transition with proper cleanup and initialization."""
        if not self._can_transition(self.flight_state, new_state):
            return  # Invalid transition

        # Exit current state cleanup
        if self.flight_state == FlightState.SOARING_EXPLOITATION:
            self._thermal_gain_booked = False
            self._inside_thermal = False
            self._open_thermal_offer_id = None

        # Enter new state initialization
        old_state = self.flight_state
        self.log.state_change(self.tnow, old_state.value, new_state.value, self.pos, self.battery_pct())
        self.flight_state = new_state

        if new_state == FlightState.TAKEOFF:
            self.target_alt = self.cfg.altitude_ref_m
            self.target_speed = self.cfg.cruise_speed

        elif new_state == FlightState.NOMINAL_PATROL:
            self.current_event = None
            self.assigned_event = None
            self.current_thermal = None
            self._thermal_candidate = None
            self._open_thermal_offer_id = None
            self._orbit_prev_angle = None
            self._orbit_accum_angle = 0.0
            if self.waypoints and 0 <= self.current_wp_index < len(self.waypoints):
                self.target_speed = self.cfg.cruise_speed

        elif new_state == FlightState.EVENT_INVESTIGATION:
            if self.assigned_event:
                self.current_event = self.assigned_event
                REOIR = self.cfg.sensor_slant_max_m
                dx = self.pos[0] - self.current_event.cx
                dy = self.pos[1] - self.current_event.cy
                slant = math.sqrt(dx*dx + dy*dy + (self.pos[2]**2))
                # If already seeing it, circle here; else go to event center
                if slant <= REOIR:
                    self.event_center = self.pos[:2].copy()
                else:
                    self.event_center = np.array([self.current_event.cx, self.current_event.cy])
            self._orbit_prev_angle = None
            self._orbit_accum_angle = 0.0

        elif new_state == FlightState.SOARING_EXPLORATION:
            # Begin search for thermals
            pass

        elif new_state == FlightState.SOARING_EXPLOITATION:
            if self._thermal_candidate:
                self.current_thermal = self._thermal_candidate
                self.exploitation_start_time = self.t
                self._inside_thermal = False
                
                # Log thermal entry with flight_logger
                th = self.current_thermal
                th_key = self._thermal_key(th.center, th.top_height, th.radius)
                self.log.thermal_entry(self.tnow, th_key, self.pos[2])
                self.flight_logger.thermal_entry(t=self.t, thermal_id=th_key, z=float(self.pos[2]))
                
                # Book expected benefit
                if not self._thermal_gain_booked:
                    b = max(0.0, float(self.calculate_thermal_benefit(self.current_thermal)))
                    self.egain_J += b
                    self._thermal_gain_booked = True

                # NEW: broadcast once immediately on entry
                try:
                    th = self.current_thermal
                    th_key = self._thermal_key(th.center, th.top_height, th.radius)
                    self.comm.broadcast(self.uav_id, MessageType.THERMAL_DISCOVERED, {
                        "thermal_id": th_key,
                        "position": list(th.center),
                        "strength": float(getattr(th, "strength", 1.0)),
                        "radius": float(getattr(th, "radius", 50.0)),
                        "top_height": float(th.top_height),
                        "base_height": float(getattr(th, "base_height", 0.0)),
                        "spawn_time": float(getattr(th, "spawn_time", self.t)),
                        "end_time": float(getattr(th, "end_time", self.t + 300.0))
                    })
                    self.log.thermal_inc_broadcast()
                    self.flight_logger.thermal_inc_broadcast()
                    self.log.message(self.tnow, "THERMAL_DISCOVERED", {"thermal_id": th_key})
                    self._last_th_broadcast = self.t  # so periodic broadcasts resume after 3s
                    
                    # NEW: log detection once
                    if th_key not in self.detected_thermal_ids and hasattr(self, "flight_logger"):
                        self.detected_thermal_ids.add(th_key)
                        self.flight_logger.thermal_detected(
                            t=self.tnow, thermal_id=th_key,
                            x=float(th.center[0]), y=float(th.center[1]),
                            radius=float(getattr(th, "radius", 50.0)),
                            base_height=float(getattr(th, "base_height", 0.0)),
                            top_height=float(th.top_height),
                            strength=float(getattr(th, "strength", 1.0)),
                            source="self"
                        )
                except Exception:
                    pass

        elif new_state == FlightState.GLIDING:
            self.target_speed = getattr(self.cfg, "V_best_glide", self.cfg.V_cmd_min)
            self._glide_started_at = self.t

        elif new_state == FlightState.LANDING:
            self.target_alt = 0.0
            self.target_speed = self.cfg.landing_speed

    # ------------------------- Top-level update -------------------------
    def update(self, dt: float, t: float,
               thermals: List[Thermal],
               events: List[GroundEvent],
               world=None):
        """Single public entry point each sim step."""
        if not self.is_active:
            return
            
        self.dt = dt
        self.t = t
        self.current_thermals = thermals or []
        self.current_events = events or []

        # Passive live-thermal detection by proximity (runs every tick)
        self._announce_discoveries(self.current_thermals, self.current_events, t)

        # Pull wind from world - use updraft for vertical component
        if world is not None:
            self._world = world
            if hasattr(world, 'get_wind_at_position'):
                _, _, vz = world.get_wind_at_position(self.pos)
                self.cfg.wind_enu[:] = [0.0, 0.0, vz]
            elif hasattr(world, 'get_updraft_at_position'):
                vz = world.get_updraft_at_position(self.pos)
                self.cfg.wind_enu[:] = [0.0, 0.0, vz]
            else:
                self.cfg.wind_enu[:] = [0.0, 0.0, 0.0]

        # Update mission log for Objective 1
        self._log_event_detections(self.current_events, t)

        # Process messages
        messages = self.comm.get_messages(self.uav_id, t)
        self._process_messages(messages, t)

        # State-based decision making
        self._execute_state_logic(dt, t)

        if not self.is_active:
            return

        # Physics update
        self._update_physics(dt)

        # Communication
        self.comm.update_agent_position(self.uav_id, self.pos)
        self.broadcast_state()
        
        # Per-tick snapshot logging
        wind_w = float(self.cfg.wind_enu[2]) if hasattr(self.cfg, "wind_enu") else 0.0
        curr_th_key = None
        if self.current_thermal is not None:
            curr_th_key = self._thermal_key(self.current_thermal.center, self.current_thermal.top_height, self.current_thermal.radius)
        curr_evt_id = self.current_event.id if self.current_event else None
        self.log.tick(self.t, self.dt, self.pos, self.V_h, self.vz, self.psi,
                      self.flight_state.value, self.battery_pct(), self.P_elec,
                      self.cmotor_J, self.egain_J, wind_w,
                      getattr(self, "_inside_thermal", False), curr_th_key, curr_evt_id)

        # Flight logger tick with state transition tracking
        state_str = self.flight_state.value  # Use enum value which should match expected strings
        
        # State transition logging
        if self._last_state_str != state_str:
            self.flight_logger.state_change(
                t=self.t, old_state=(self._last_state_str or ""), new_state=state_str,
                pos=self.pos, battery_pct=self.battery_pct()
            )
            self._last_state_str = state_str

        # Per-tick logging
        self.flight_logger.tick(
            t=self.t
            , dt=dt, pos=self.pos, V_h=self.V_h, vz=self.vz, psi=self.psi,
            state=state_str, battery_pct=self.battery_pct(),
            P_elec=self.P_elec, cmotor_J=self.cmotor_J, egain_J=self.egain_J,
            wind_w=wind_w,
            inside_thermal=getattr(self, "_inside_thermal", False),
            thermal_id=curr_th_key,
            current_event_id=curr_evt_id,
            energy_wh_remaining=getattr(self, "energy_wh", None),
            net_energy_J=float(self.cmotor_J - self.egain_J)
        )

        # ========================= Patrol handover integration =========================
        # (a) if about to land or critically low, start handover
        if (self.flight_state.name.startswith("LAND")
            or self.battery_pct() <= self.battery_critical_pct + 1.0):
            self._begin_patrol_handover(t)

        # (b) read inbox once per tick and route messages
        # Replace the second fetch with reuse:
        # inbox = self.comm.get_messages(self.uav_id, t)
        inbox = messages
        self._collect_handover_offers(inbox, t)
        for m in inbox:
            if m.msg_type == MessageType.PATROL_HANDOVER_REQUEST:
                self._maybe_volunteer_for_handover(m, t)
            elif m.msg_type == MessageType.TASK_ASSIGN and m.data.get("task_type") == "PATROL_HANDOVER":
                self._on_patrol_assignment(m, t)

        # (c) close selection window deterministically
        self._finalize_handover_if_due(t)

    # ========================= Patrol handover methods =========================

    # --- 2) start a handover window when we're about to land / critical battery ---
    def _begin_patrol_handover(self, now: float):
        if self._handover_ctx is not None:
            return
        task_id = f"patrol_{getattr(self, 'home_region', 'unknown')}"
        self._handover_ctx = {"task_id": task_id,
                              "deadline": now + getattr(self.cfg, "eagle_auction_timeout_s", 20.0),
                              "offers": []}
        start_idx = int(getattr(self, "current_wp_index", 0) or 0)
        donor_wps = (self.waypoints[start_idx:] + self.waypoints[:start_idx]) if self.waypoints else []
        msg = self.comm.factory.create_patrol_handover_request(
            sender_id=self.uav_id,
            patrol_area_id=getattr(self, "home_region", ""),
            current_waypoints=donor_wps,
            reason="low_battery_or_landing",
            task_position=[float(self.pos[0]), float(self.pos[1]), float(self.pos[2])],
            timestamp=now
        )
        self.comm.send_message(msg)
        if hasattr(self, "flight_logger"):
            self.flight_logger.message(now, "PATROL_HANDOVER_REQUEST", {"task_id": task_id})

    # --- 3) decide to volunteer for someone else's handover (adjacent-first) ---
    def _maybe_volunteer_for_handover(self, req_msg, now: float):
        donor_wps = req_msg.data.get("current_waypoints", []) or []
        if not donor_wps:
            return
        if self.battery_pct() < 15.0:  # guardrail
            return

        import numpy as np
        cur = np.array([self.pos[0], self.pos[1]], dtype=float)
        arr = np.array([[wp[0], wp[1]] for wp in donor_wps], dtype=float)
        dists = np.linalg.norm(arr - cur[None, :], axis=1)
        entry_idx = int(np.argmin(dists))
        dist_m = float(dists[entry_idx])

        acc = self.comm.factory.create_task_accept(
            sender_id=self.uav_id,
            task_id=f"patrol_{req_msg.data.get('patrol_area_id','')}",
            task_type="PATROL_HANDOVER",
            timestamp=now
        )
        acc.data.update({
            "accepted_by": self.uav_id,
            "dist_to_entry_m": dist_m,
            "battery_pct": float(self.battery_pct()),
            "entry_index": entry_idx
        })
        self.comm.send_message(acc)
        if hasattr(self, "flight_logger"):
            self.flight_logger.message(now, "TASK_ACCEPT", {
                "task_id": acc.data["task_id"],
                "dist_to_entry_m": dist_m, "battery_pct": float(self.battery_pct())
            })

    # --- 4) collect accepts for OUR handover window ---
    def _collect_handover_offers(self, inbox_msgs, now: float):
        ctx = self._handover_ctx
        if not ctx:
            return
        for m in inbox_msgs:
            if (m.msg_type == MessageType.TASK_ACCEPT
                and m.data.get("task_type") == "PATROL_HANDOVER"
                and m.data.get("task_id") == ctx["task_id"]):
                aid = m.data.get("accepted_by", m.sender_id)
                dist = float(m.data.get("dist_to_entry_m", 1e9))
                batt = float(m.data.get("battery_pct", 0.0))
                ctx["offers"].append((aid, dist, batt))

    # --- 5) choose winner at deadline: tie-break by (nearest, higher battery, id) ---
    def _finalize_handover_if_due(self, now: float):
        ctx = self._handover_ctx
        if not ctx or now < ctx["deadline"]:
            return
        offers = sorted(ctx["offers"], key=lambda r: (r[1], -r[2], r[0]))  # nearest, higher batt, id
        if offers:
            winner = offers[0][0]

            # Assign winner
            payload = {
                "patrol_area_id": getattr(self, "home_region", ""),
                "donor_waypoints": self.waypoints,
                "donor_current_index": int(getattr(self, "current_wp_index", 0) or 0)
            }
            msg = self.comm.factory.create_task_assign(
                sender_id=self.uav_id,
                task_id=ctx["task_id"],
                task_type="PATROL_HANDOVER",
                timestamp=now,
                recipients={winner},
                payload=payload,
                priority=1
            )
            self.comm.send_message(msg)

            # Build cancel set:
            losers = {aid for (aid, _, _) in offers[1:]}
            # Optionally inform same/neighbor region agents (no hard-coding)
            regional_listeners = self._candidate_recipients_by_region(
                include_neighbors=True,
                max_range_m=None,              # or a number if you want a cap
                require_connectivity=True,
                tier_gate=None                 # or "healthy_nominal_state" if you want a gate
            )
            cancel_targets = losers | (regional_listeners - {winner})

            cancel_payload = {
                "task_id": ctx["task_id"],
                "task_type": "PATROL_HANDOVER",
                "reason": f"assigned_to:{winner}"
            }
            self._whisper_many(MessageType.TASK_CANCEL, cancel_payload, cancel_targets, priority=0)

            if hasattr(self, "flight_logger"):
                self.flight_logger.message(now, "TASK_ASSIGN",
                                           {"task_id": ctx["task_id"], "winner": winner,
                                            "notified": list(cancel_targets)})
        self._handover_ctx = None

    # --- 6) when we're assigned: adopt donor loop; join at nearest waypoint ---
    def _on_patrol_assignment(self, assign_msg, now: float):
        donor_wps = assign_msg.data.get("donor_waypoints", []) or []
        if not donor_wps:
            return
        start_idx = int(assign_msg.data.get("donor_current_index", 0) or 0)
        donor_loop = donor_wps[start_idx:] + donor_wps[:start_idx]

        import numpy as np
        cur = np.array([self.pos[0], self.pos[1]], dtype=float)
        # Handle single or malformed points robustly
        try:
            arr = np.array([[float(wp[0]), float(wp[1])] for wp in donor_loop], dtype=float)
        except Exception:
            return
        if arr.size == 0:
            return
        entry = 0
        if len(arr) > 1:
            dists = np.linalg.norm(arr - cur[None, :], axis=1)
            entry = int(np.argmin(dists))
        donor_ordered = donor_loop[entry:] + donor_loop[:entry]

        # Normalize waypoints to numpy arrays [x, y, z]
        new_route = []
        alt_fallback = float(getattr(self.cfg, "altitude_ref_m", 400.0))
        for wp in donor_ordered:
            try:
                x = float(wp[0]); y = float(wp[1])
                z = float(wp[2]) if len(wp) >= 3 and wp[2] is not None else alt_fallback
                new_route.append(np.array([x, y, z], dtype=float))
            except Exception:
                # Skip invalid waypoint entries
                continue
        if not new_route:
            return

        # Adopt donor route directly; start at the nearest entry
        self.waypoints = new_route
        self.planned_route = list(self.waypoints)
        self.current_wp_index = 0
        self.wp_dir = +1

        # Nudge heading/altitude toward the adopted first waypoint
        tx, ty, tz = self.waypoints[0]
        self._goto(float(tx), float(ty))
        self.target_alt = float(tz)

        if hasattr(self, "flight_logger"):
            self.flight_logger.message(now, "PATROL_ADOPT_DONOR_ROUTE",
                                       {"donor": assign_msg.sender_id, "waypoints": len(self.waypoints)})

    # === Example 2: when you want to "whisper" an offer/request to all agents in same/neighbor regions
    def _announce_patrol_need(self, now: float):
        recipients = self._candidate_recipients_by_region(include_neighbors=True,
                                                          require_connectivity=True)
        msg = self.comm.factory.create_patrol_handover_request(
            sender_id=self.uav_id,
            patrol_area_id=getattr(self, "home_region", ""),
            current_waypoints=self.waypoints or [],
            reason="low_battery_or_landing",
            task_position=[float(self.pos[0]), float(self.pos[1]), float(self.pos[2])],
            timestamp=now
        )
        # Convert factory message to many whispers:
        for rid in recipients:
            # reuse the same data; SEND_TO keeps it targeted
            self.comm.send_to(self.uav_id, rid, msg.msg_type, msg.data, priority=msg.priority)

    # --- Put these helpers inside EAGLEAgent -------------------------------------

    def _resolve_region(self, pos_xy: np.ndarray) -> str:
        """Return region name for a 2D position. Falls back to home_region or 'unknown'."""
        if hasattr(self, "_region_of") and callable(self._region_of):
            try:
                return str(self._region_of(float(pos_xy[0]), float(pos_xy[1])) or "unknown")
            except Exception:
                pass
        return str(self.home_region or "unknown")

    def _candidate_recipients_by_region(self,
                                        include_neighbors: bool = True,
                                        max_range_m: float = None,
                                        require_connectivity: bool = True,
                                        tier_gate: str = None) -> set:
        """
        Auto-select peers:
          - in my region, plus optional neighbor regions
          - optionally within a range & connected
          - optionally filtered by tier_gate (e.g., 'healthy_nominal_state')
        """
        my_region = str(self.home_region or "unknown")
        allowed_regions = {my_region}

        # include neighbor regions if configured
        if include_neighbors and getattr(self, "_neighbor_regions", None):
            nbrs = self._neighbor_regions.get(my_region, [])
            allowed_regions.update(map(str, nbrs))

        # my position for distance checks
        my_pos = np.array(self.pos[:2], dtype=float)

        recipients: set = set()
        for aid, pstate in (self.peer_states or {}).items():
            if aid == self.uav_id:
                continue

            # position (prefer comm table; fall back to last AGENT_STATE)
            p = None
            if hasattr(self.comm, "agent_positions") and aid in self.comm.agent_positions:
                p = self.comm.agent_positions[aid]
            elif pstate.get("position") is not None:
                p = np.array(pstate["position"], dtype=float)
            if p is None:
                continue

            # region check
            region = self._resolve_region(np.array(p[:2], dtype=float))
            if region not in allowed_regions:
                continue

            # connectivity / range check if requested
            if require_connectivity:
                if hasattr(self.comm, "check_connectivity"):
                    if not self.comm.check_connectivity(self.uav_id, aid):
                        continue
            if max_range_m is not None:
                if float(np.linalg.norm(np.array(p[:2], dtype=float) - my_pos)) > float(max_range_m):
                    continue

            # optional tier filter
            if tier_gate is not None:
                peer_tier = str(pstate.get("tier") or pstate.get("tier_status") or "").lower()
                if peer_tier != str(tier_gate).lower():
                    continue

            recipients.add(aid)

        return recipients

    def _whisper_many(self, msg_type, data: dict, recipients: set, priority: int = 0):
        """Send the same message to many specific agents (safe, scalable)."""
        if not recipients:
            return
        for rid in recipients:
            self.comm.send_to(self.uav_id, rid, msg_type, data, priority=priority)

    # --- end helpers -------------------------------------------------------------

    def _execute_state_logic(self, dt: float, t: float):
        """Execute behavior based on current flight state."""

        # Critical battery check — simple timed landing and retire
        if self.battery_pct() <= self.battery_critical_pct:  # <= matches _battery_band()
            if self.landing_started_at is None:
                self._abort_current_task(t)                      # clear offers/tasks
                self.landing_started_at = t
                self._transition_to_state(FlightState.LANDING)
            self.SafeLanding()                                   # descend each tick
            # assume touchdown after fixed timeout
            if (t - self.landing_started_at) >= self.assume_land_after_s:
                self._finalize_landing()
            return

        # State-specific logic
        if self.flight_state == FlightState.TAKEOFF:
            self._handle_takeoff()

        elif self.flight_state == FlightState.NOMINAL_PATROL:
            self._handle_nominal_patrol(dt, t)

        elif self.flight_state == FlightState.EVENT_INVESTIGATION:
            self._handle_event_investigation(dt, t)

        elif self.flight_state == FlightState.SOARING_EXPLORATION:
            self._handle_soaring_exploration(t)

        elif self.flight_state == FlightState.SOARING_EXPLOITATION:
            self._handle_soaring_exploitation()

        elif self.flight_state == FlightState.GLIDING:
            self._handle_gliding()

        elif self.flight_state == FlightState.LANDING:
            self._handle_landing()

        # Resolve/assign task offers
        self._update_offers(t)

    def _handle_takeoff(self):
        """Execute takeoff to nominal altitude."""
        self.vz = self.cfg.climb_rate
        self.V_h = self.cfg.cruise_speed

        # Transition to nominal patrol when altitude reached
        if self.pos[2] >= 0.95 * self.cfg.altitude_ref_m:
            self._transition_to_state(FlightState.NOMINAL_PATROL)

    def _handle_nominal_patrol(self, dt: float, t: float):
        """Follow lawnmower by default; exploit only when inside thermal; detour only on peer intel."""
        # --- Exploit only when actually inside a thermal (i.e., experiencing it)
        th_here = self._thermal_here()
        if th_here is not None:
            self._thermal_candidate = th_here
            self._transition_to_state(FlightState.SOARING_EXPLOITATION)
            return

        # (Keep your existing event behavior exactly as-is)
        if not self.follow_plan_strict:
            hp_event = self._check_for_high_priority_events(self.current_events, t)
            if hp_event:
                self.assigned_event = hp_event
                self._transition_to_state(FlightState.EVENT_INVESTIGATION)
                return

        # --- Detour to thermals ONLY if we received a peer broadcast and it's beneficial
        peer_best = self._get_best_peer_thermal(t)
        if peer_best is not None:
            self._thermal_candidate = peer_best
            self._transition_to_state(FlightState.SOARING_EXPLOITATION)
            return

        # --- Additive fallback: LOW battery & no live thermal → consult prob-map (optional) + hotspots
        try:
            if (self._battery_band() == "LOW") and (th_here is None) and (peer_best is None):
                if self._hotspot_plan is None or not self._hotspot_plan.get("targets"):
                    cands = self._build_combined_explore_candidates(t)
                    if cands:
                        self._hotspot_plan = {"targets": cands, "i": 0}
                        # Log: starting hotspot exploration
                        if hasattr(self, "flight_logger"):
                            self.flight_logger.message(self.tnow, "HOTSPOT_PLAN_START",
                                                       {"targets": len(cands)})
                    else:
                        self._hotspot_plan = None
                if self._hotspot_plan is not None and self._hotspot_plan.get("targets"):
                    self._transition_to_state(FlightState.SOARING_EXPLORATION)
                    return
        except Exception:
            pass

        # Stay on plan
        self._track_waypoints(dt)

    def _loiter_around_point(self, x: float, y: float, radius: float):
        """Orbit around a point at specified radius."""
        vec = np.array([x, y]) - self.pos[:2]
        dist = float(np.linalg.norm(vec))

        if dist > radius:
            # Fly toward the point
            self.target_heading = math.atan2(vec[0], vec[1])
        else:
            # Circle around the point (tangent vector for clockwise orbit)
            tangent = np.array([-vec[1], vec[0]])
            n = float(np.linalg.norm(tangent))
            if n > 1e-6:
                tangent = tangent / n
                self.target_heading = math.atan2(tangent[0], tangent[1])
            else:
                self.target_heading = self.psi + 0.1

        self.psi = self.target_heading
        self.V_h = self.cfg.V_loiter
        self.vz = 0.0

    def _handle_event_investigation(self, dt: float, t: float):
        if self.assigned_event is None:
            self._transition_to_state(FlightState.NOMINAL_PATROL)
            return

        if self.event_center is None and self.assigned_event is not None:
            self.event_center = np.array([self.assigned_event.cx, self.assigned_event.cy], dtype=float)

        cx, cy = float(self.event_center[0]), float(self.event_center[1])
        self._loiter_around_point(cx, cy, self.event_radius)

        vec = self.pos[:2] - np.array([cx, cy])
        dist = float(np.linalg.norm(vec))
        if dist > 1.2 * self.event_radius:
            self._orbit_prev_angle = None
            self._orbit_accum_angle = 0.0
            # Optional: if low battery and no nearby/peer thermal, pivot to exploration
            try:
                th_here = self._thermal_here()
                peer_best = self._get_best_peer_thermal(t)
                if (self._battery_band() == "LOW") and (th_here is None) and (peer_best is None):
                    if self._hotspot_plan is None or not self._hotspot_plan.get("targets"):
                        cands = self._build_combined_explore_candidates(t)
                        if cands:
                            self._hotspot_plan = {"targets": cands, "i": 0}
                            if hasattr(self, "flight_logger"):
                                self.flight_logger.message(self.tnow, "HOTSPOT_PLAN_START", {"targets": len(cands)})
                    if self._hotspot_plan is not None and self._hotspot_plan.get("targets"):
                        self._transition_to_state(FlightState.SOARING_EXPLORATION)
                        return
            except Exception:
                pass
            return

        ang = math.atan2(vec[1], vec[0])
        if self._orbit_prev_angle is None:
            self._orbit_prev_angle = ang
            return
        dtheta = (ang - self._orbit_prev_angle + math.pi) % (2*math.pi) - math.pi
        self._orbit_accum_angle += abs(dtheta)
        self._orbit_prev_angle = ang

        if self._orbit_accum_angle >= 2*math.pi * 0.95:
            if hasattr(self.assigned_event, 'investigated'):
                self.assigned_event.investigated = True
            self.investigated_event_ids.add(self.assigned_event.id)
            self._log_event_investigation(self.assigned_event.id)
            self.assigned_event = None
            self.current_event = None
            self._orbit_prev_angle = None
            self._orbit_accum_angle = 0.0
            self._transition_to_state(FlightState.NOMINAL_PATROL)

    def _exit_thermal_to(self, next_state: FlightState):
        """Clean thermal exit with consistent logging and state cleanup."""
        if self.current_thermal is not None:
            th_key = self._thermal_key(self.current_thermal.center,
                                       self.current_thermal.top_height,
                                       self.current_thermal.radius)
            P_ref = self._cruise_power(self.cfg.cruise_speed)
            self.log.thermal_exit(self.tnow, self.pos[2], P_ref=P_ref)
            self.flight_logger.thermal_exit(t=self.t, z=float(self.pos[2]), P_ref=float(P_ref))
        self._open_thermal_offer_id = None
        self._transition_to_state(next_state)

    def _handle_soaring_exploration(self, t: float):
        """Search for thermal opportunities."""
        if self.follow_plan_strict:
            self._transition_to_state(FlightState.NOMINAL_PATROL)
            return
        # First, if a strong live opportunity exists, take it (unchanged behavior)
        best_thermal = self._find_best_thermal_opportunity(t)
        if best_thermal:
            self._thermal_candidate = best_thermal
            self._transition_to_state(FlightState.SOARING_EXPLOITATION)
            return

        # If a hotspot plan exists (fallback), work through it; else back to patrol
        plan = self._hotspot_plan if isinstance(self._hotspot_plan, dict) else None
        if not plan or not plan.get("targets"):
            self._transition_to_state(FlightState.NOMINAL_PATROL)
            return

        targets = plan["targets"]
        i = int(plan.get("i", 0))
        if i >= len(targets):
            self._hotspot_plan = None
            self._transition_to_state(FlightState.NOMINAL_PATROL)
            return

        cx, cy, r, p = targets[i]

        # While en-route or loitering, if a beneficial peer thermal appears, exploit it
        peer = self._get_best_peer_thermal(t)
        if peer is not None:
            self._thermal_candidate = peer
            self._transition_to_state(FlightState.SOARING_EXPLOITATION)
            return

        # Navigate to hotspot center
        vec = np.array([cx, cy]) - self.pos[:2]
        dist = float(np.linalg.norm(vec))
        if dist > self.hotspot_loiter_radius_m * 0.9:
            self._goto(cx, cy)
            self.target_speed = self.cfg.cruise_speed
            self._fly_towards_target()
            # Log en-route to hotspot
            if hasattr(self, "flight_logger") and (step := int((self.t * 10) % 50)) == 0:
                self.flight_logger.message(self.tnow, "HOTSPOT_ENROUTE",
                                           {"cx": float(cx), "cy": float(cy), "dist_m": float(dist)})
            # opportunistic: if we happen to be inside any thermal along the way
            th_here = self._thermal_here()
            if th_here is not None:
                self._thermal_candidate = th_here
                self._transition_to_state(FlightState.SOARING_EXPLOITATION)
            return

        # Arrived: begin loiter around hotspot
        if self._hotspot_loiter_started_at is None:
            self._hotspot_loiter_started_at = self.t
            self._hotspot_prev_angle = None
            self._hotspot_accum_angle = 0.0

        self._loiter_around_point(cx, cy, self.hotspot_loiter_radius_m)

        # Update orbit completion tracking
        rel = self.pos[:2] - np.array([cx, cy])
        ang = math.atan2(rel[1], rel[0])
        if self._hotspot_prev_angle is None:
            self._hotspot_prev_angle = ang
        else:
            dtheta = (ang - self._hotspot_prev_angle + math.pi) % (2*math.pi) - math.pi
            self._hotspot_accum_angle += abs(dtheta)
            self._hotspot_prev_angle = ang
            if self._hotspot_accum_angle >= 2*math.pi * 0.95:
                self._hotspot_orbits_completed += 1
                self._hotspot_accum_angle = 0.0

        # During loiter, if a thermal is here or detectable nearby, exploit it
        th_here = self._thermal_here()
        if th_here is not None:
            self._thermal_candidate = th_here
            self._transition_to_state(FlightState.SOARING_EXPLOITATION)
            if hasattr(self, "flight_logger"):
                self.flight_logger.message(self.tnow, "HOTSPOT_FOUND_THERMAL",
                                           {"cx": float(cx), "cy": float(cy)})
            return
        for th in (self.current_thermals or []):
            if self._thermal_detectable(th):
                self._thermal_candidate = th
                self._transition_to_state(FlightState.SOARING_EXPLOITATION)
                return

        # Stop loitering when timeout or max orbits hit
        if ((self.t - (self._hotspot_loiter_started_at or self.t)) >= self.hotspot_loiter_timeout_s
            or self._hotspot_orbits_completed >= int(max(0, self.hotspot_max_orbits))):
            # Move to next hotspot in plan
            plan["i"] = i + 1
            self._hotspot_prev_angle = None
            self._hotspot_accum_angle = 0.0
            self._hotspot_orbits_completed = 0
            self._hotspot_loiter_started_at = None
            # Log outcome at hotspot
            if hasattr(self, "flight_logger"):
                self.flight_logger.message(self.tnow, "HOTSPOT_LOITER_DONE",
                                           {"cx": float(cx), "cy": float(cy),
                                            "found_thermal": bool(self._thermal_candidate is not None),
                                            "orbits": int(0)})
            if plan["i"] >= len(targets):
                self._hotspot_plan = None
                self._transition_to_state(FlightState.NOMINAL_PATROL)
            # else remain in exploration and proceed to next target on next tick
        # else: remain loitering

    def _build_hotspot_candidates(self) -> List[Tuple[float, float, float, float]]:
        """Build and rank hotspot candidates near current position (within AOI if available)."""
        if not getattr(self, 'hotspots', None):
            return []
        x, y = float(self.pos[0]), float(self.pos[1])
        # Optional AOI bounds from world
        minx = miny = maxx = maxy = None
        try:
            w = self._world
            if w is not None and getattr(w, 'bounds', None):
                bx0, bx1, by0, by1 = w.bounds
                minx, maxx, miny, maxy = float(bx0), float(bx1), float(by0), float(by1)
        except Exception:
            pass

        def in_aoi(cx, cy):
            if None in (minx, maxx, miny, maxy):
                return True
            return (minx <= cx <= maxx) and (miny <= cy <= maxy)

        # gather nearby within search radius
        nearby = []
        R = float(max(0.0, self.hotspot_search_radius_m))
        for h in self.hotspots:
            try:
                cx = float(h.get('cx', h.get('x')))
                cy = float(h.get('cy', h.get('y')))
                r  = float(h.get('radius_m', h.get('radius', 338.6)))
                pm = h.get('prob_mean')
                p  = float(pm) if pm is not None and pm == pm else 0.0  # NaN-safe
                if not in_aoi(cx, cy):
                    continue
                d = float(np.hypot(cx - x, cy - y))
                if d <= R:
                    nearby.append((cx, cy, r, p, d))
            except Exception:
                continue

        if not nearby:
            return []

        mode = (self.hotspot_rank_mode or 'prob_then_dist').lower()
        if mode == 'prob_then_dist':
            nearby.sort(key=lambda t: (-t[3], t[4]))
        elif mode == 'dist':
            nearby.sort(key=lambda t: t[4])
        else:
            nearby.sort(key=lambda t: (-t[3], t[4]))

        # strip distance for plan
        return [(cx, cy, r, p) for (cx, cy, r, p, _d) in nearby]

    def _build_probmap_candidates(self, t: float) -> List[Tuple[float, float, float, float]]:
        """Build candidates from probabilistic map around current position (if loaded)."""
        out: List[Tuple[float, float, float, float]] = []
        try:
            th = self._search_probabilistic_map(t) if self.enable_probmap_explore else None
            if th is not None:
                # Use medium default radius; embed a synthetic probability weight via benefit score
                p_synth = float(max(0.0, min(1.0, self.calculate_thermal_benefit(th) / (self.cfg.batt_capacity_wh * 3600.0))))
                out.append((float(th.center[0]), float(th.center[1]), float(getattr(th, 'radius', 300.0)), p_synth))
        except Exception:
            return []
        return out

    def _build_combined_explore_candidates(self, t: float) -> List[Tuple[float, float, float, float]]:
        """Combine probmap-derived and hotspot CSV candidates, rank by prob then distance."""
        # Gather
        hp = self._build_hotspot_candidates() or []
        pm = self._build_probmap_candidates(t) if getattr(self, 'enable_probmap_explore', False) else []

        if not hp and not pm:
            return []

        x, y = float(self.pos[0]), float(self.pos[1])
        merged: List[Tuple[float, float, float, float, float]] = []
        for cx, cy, r, p in (hp + pm):
            d = float(np.hypot(cx - x, cy - y))
            merged.append((cx, cy, r, float(p or 0.0), d))

        # Rank: probability desc, distance asc
        merged.sort(key=lambda t: (-t[3], t[4]))
        return [(cx, cy, r, p) for (cx, cy, r, p, _d) in merged]

    def _handle_soaring_exploitation(self):
        """Motor-off circling in thermal."""
        if self.current_thermal is None:
            self._exit_thermal_to(FlightState.GLIDING)
            return

        th = self.current_thermal
        elapsed = self.t - self.exploitation_start_time

        if (elapsed > self.cfg.max_thermal_dwell_s or
            not th.active(self.t) or
            self.pos[2] >= min(self.cfg.altitude_max_soar_m, th.top_height)):
            self._exit_thermal_to(FlightState.GLIDING)
            return

        hp_event = self._check_for_high_priority_events(self.current_events, self.t)
        if hp_event:
            self.assigned_event = hp_event
            self._exit_thermal_to(FlightState.EVENT_INVESTIGATION)
            return

        if self.t - self._last_th_broadcast >= 3.0 and self.current_thermal:
            th = self.current_thermal
            th_key = self._thermal_key(th.center, th.top_height, th.radius)
            self.comm.broadcast(self.uav_id, MessageType.THERMAL_DISCOVERED, {
                "thermal_id": th_key,
                "position": list(th.center),
                "strength": float(getattr(th, "strength", 1.0)),
                "radius": float(getattr(th, "radius", 50.0)),
                "top_height": float(th.top_height),
                "base_height": float(getattr(th, "base_height", 0.0)),
                "spawn_time": float(getattr(th, "spawn_time", self.t)),
                "end_time": float(getattr(th, "end_time", self.t + 300.0))
            })
            self.log.thermal_inc_broadcast()
            self.flight_logger.thermal_inc_broadcast()
            self.log.message(self.tnow, "THERMAL_DISCOVERED", {"thermal_id": th_key})
            self._last_th_broadcast = self.t

        dist_xy = float(np.linalg.norm(self.pos[:2] - np.array(th.center)))
        alt_ok = (self.pos[2] >= getattr(th, "base_height", 0.0)) and (self.pos[2] <= th.top_height)

        # pick commanded radius
        r_cmd = 0.8 * th.radius
        if self._battery_band() == "LOW":
            k = self._low_batt_peers_in_thermal(th)
            r_cmd = min(0.8 * th.radius + k * self.coex_spacing_m,
                        th.radius + 3 * self.coex_spacing_m)

        # consider "inside" if we're within the commanded ring (with small slack)
        margin = max(2.0, 0.2 * self.coex_spacing_m)
        self._inside_thermal = (dist_xy <= r_cmd + margin) and alt_ok

        if not self._inside_thermal:
            # go to center, slow
            self._goto(th.center[0], th.center[1])
            self.target_speed = self.cfg.V_cmd_min
            self._fly_towards_target()
        else:
            # orbit follower: tangent + radial correction (smooth, no zig-zag)
            c = np.array(th.center, dtype=float)
            p = self.pos[:2]
            vec = p - c
            d = float(np.linalg.norm(vec)) + 1e-6
            u_r = vec / d                          # radial out
            u_t = np.array([-u_r[1], u_r[0]])      # CCW tangent
            e_r = r_cmd - d                        # radial error (positive if inside)
            k_r = 0.8 / max(r_cmd, 1.0)            # gentle pull to the ring
            v_dir = u_t + k_r * e_r * u_r
            self.target_heading = math.atan2(v_dir[0], v_dir[1])
            self.psi = self.target_heading
            self.V_h = self.cfg.V_cmd_min
            self.vz = 0.0

    def _handle_gliding(self):
        """Motor-off descent to return to patrol with realistic sink."""
        # If gliding through a thermal, exploit it immediately
        th_here = self._thermal_here()
        if th_here is not None:
            self._thermal_candidate = th_here
            self._transition_to_state(FlightState.SOARING_EXPLOITATION)
            return

        # Optional: low-battery exploration trigger while gliding if no live/peer thermal
        try:
            peer_best = self._get_best_peer_thermal(self.t)
            if (self._battery_band() == "LOW") and (th_here is None) and (peer_best is None):
                if self._hotspot_plan is None or not self._hotspot_plan.get("targets"):
                    cands = self._build_combined_explore_candidates(self.t)
                    if cands:
                        self._hotspot_plan = {"targets": cands, "i": 0}
                        if hasattr(self, "flight_logger"):
                            self.flight_logger.message(self.tnow, "HOTSPOT_PLAN_START", {"targets": len(cands)})
                if self._hotspot_plan is not None and self._hotspot_plan.get("targets"):
                    self._transition_to_state(FlightState.SOARING_EXPLORATION)
                    return
        except Exception:
            pass

        # Horizontal guidance back to patrol route without forcing altitude
        if self.waypoints and 0 <= self.current_wp_index < len(self.waypoints):
            tx, ty, _tz = self.waypoints[self.current_wp_index]
            vec = np.array([tx, ty]) - self.pos[:2]
            if np.linalg.norm(vec) > 1.0:
                psi_cmd = math.atan2(vec[0], vec[1])
                err = (psi_cmd - self.psi + math.pi) % (2*math.pi) - math.pi
                psi_dot_max = getattr(self.cfg, "psi_dot_max", 0.6)
                self.psi += np.clip(err, -psi_dot_max * self.dt, psi_dot_max * self.dt)

        # Fly at best-glide speed (bounded by cmd limits)
        V_min = getattr(self.cfg, "V_cmd_min", 5.0)
        V_max = getattr(self.cfg, "V_cmd_max", 30.0)
        V_bg = float(getattr(self.cfg, "V_best_glide", getattr(self, "V_best_glide", V_min)))
        self.V_h = float(np.clip(V_bg, V_min, V_max))

        # Realistic sink: Vz ≈ -V_h / (L/D), clamped
        gr = max(3.0, float(getattr(self.cfg, "glide_ratio", getattr(self, "glide_ratio", 12.0))))
        sink_mag = float(self.V_h / gr)
        sink_min = float(getattr(self.cfg, "glide_sink_min", getattr(self, "min_sink_rate", 0.5)))
        sink_max = float(getattr(self.cfg, "glide_sink_max", getattr(self, "max_sink_rate", 1.0)))
        sink_mag = float(np.clip(sink_mag, sink_min, sink_max))
        self.vz = -sink_mag

        # Transition back only after band reached and min duration elapsed
        hmin, hmax = (self.cfg.altitude_ref_m - self.cfg.alt_band_m,
                      self.cfg.altitude_ref_m + self.cfg.alt_band_m)
        min_glide_s = float(getattr(self.cfg, "glide_min_duration_s", 0.0))
        in_band = (self.pos[2] >= hmin) and (self.pos[2] <= hmax)
        long_enough = (self.t - getattr(self, "_glide_started_at", self.t)) >= min_glide_s
        if in_band and long_enough:
            self._transition_to_state(FlightState.NOMINAL_PATROL)

    def _handle_landing(self):
        """Terminal descent to ground."""
        self.SafeLanding()

    # ----------------------- Physics & Power -----------------------
    def _update_physics(self, dt: float):
        """Update position and energy based on current state."""
        v_air = np.array([self.V_h * math.sin(self.psi),
                          self.V_h * math.cos(self.psi),
                          self.vz])
        v_enu = v_air + np.array([0.0, 0.0, self.cfg.wind_enu[2]])
        self.pos += v_enu * dt
        if self.pos[2] < 0.0:
            self.pos[2] = 0.0
            self.vz = 0.0

        self._update_power()
        self.energy_wh = max(self.energy_wh - self.P_elec * dt / 3600.0, 0.0)

        motor_on = self.flight_state not in (FlightState.SOARING_EXPLOITATION, FlightState.GLIDING)
        if self.flight_state == FlightState.SOARING_EXPLOITATION:
            motor_on = not self._inside_thermal

        if motor_on:
            self.cmotor_J += float(self.P_elec) * dt

    def _update_power(self):
        """Compute electrical power: propulsion only, no avionics baseline."""
        if self.flight_state == FlightState.GLIDING:
            self.throttle = 0.0
            self.P_elec = 0.0
            return
        if self.flight_state == FlightState.SOARING_EXPLOITATION and self._inside_thermal:
            self.throttle = 0.0
            self.P_elec = 0.0
            return
        if self.V_h < 0.1:
            self.throttle = 0.0
            self.P_elec = 0.0
            return

        rho = self.cfg.air_density
        S   = self.cfg.wing_area
        CD0 = self.cfg.CD0
        k   = self.cfg.induced_drag_k
        W   = self.cfg.mass * 9.81
        eta = max(self.cfg.prop_eta, 1e-3)
        V   = max(self.V_h, 0.1)
        q   = 0.5 * rho * V**2

        D_par  = q * S * CD0
        D_ind  = k * W**2 / (q * S)
        P_aero = (D_par + D_ind) * V
        self.P_elec = P_aero / eta

    # ----------------------- Decision Support -----------------------
    def _check_for_high_priority_events(self, events: List[GroundEvent], t: float) -> Optional[GroundEvent]:
        """Identify and return highest priority event needing investigation."""
        REOIR = self.cfg.sensor_slant_max_m

        for e in events or []:
            if getattr(e, "level", "Medium") not in ("High", "HP", "Critical"):
                continue
            if e.id in self.investigated_event_ids:
                continue

            dx = self.pos[0] - e.cx
            dy = self.pos[1] - e.cy
            slant = math.sqrt(dx*dx + dy*dy + (self.pos[2]**2))
            if slant > REOIR:
                continue

            # Can we afford it?
            cost = self.calculate_investigation_cost(e)
            reserve_J = getattr(self.cfg, "battery_reserve_J", 0.0)
            bi_J = self.energy_wh * 3600.0
            feasible = (bi_J - cost) >= reserve_J

            if feasible:
                # Directly self-assign & broadcast claim (back-compat)
                self.comm.broadcast(self.uav_id, MessageType.TASK_CLAIMED,
                                    {"task_id": e.id, "task_type": "EVENT",
                                     "claimed_by": self.uav_id, "winning_bid": cost}, priority=1)
                return e
            else:
                # Create a TaskOffer for others
                self._broadcast_task_offer(
                    task_id=getattr(e, "id", f"evt_{round(e.cx,1)}_{round(e.cy,1)}"),
                    task_type="EVENT",
                    payload=e,
                    tier_gate=self.offer_tier_sequence[0],
                    deadline_s=self.offer_deadline_default,
                    t=t
                )
        return None

    def _evaluate_thermal_opportunities(self, t: float) -> bool:
        """Evaluate if there are thermal opportunities worth exploring."""
        candidates = self._rank_live_thermal_opportunities(t)
        for th, benefit, src in candidates:
            if benefit > self.benefit_threshold:
                return True
        return False

    def _find_best_thermal_opportunity(self, t: float) -> Optional[Thermal]:
        """Find best thermal from live detections or probabilistic map."""
        candidates = self._rank_live_thermal_opportunities(t)
        if candidates:
            best_th, best_benefit, _ = candidates[0]
            if best_benefit > self.benefit_threshold:
                return best_th

        # --- disable probabilistic map fallback ---
        # probmap_thermal = self._search_probabilistic_map(t)
        # if probmap_thermal:
        #     return probmap_thermal
        # --- end disable ---

        return None

    # ----------------------- Task Management -----------------------
    def _abort_current_task(self, t: float):
        """Abort any current task and cancel active offers."""
        # cancel any offers I initiated
        for task_id, offer in list(self.active_offers.items()):
            if offer.initiator_id == self.uav_id and not offer.resolved:
                self.comm.broadcast(self.uav_id, MessageType.TASK_CANCEL, {"task_id": task_id})
            del self.active_offers[task_id]

        # clear current/assigned tasks and local flags
        self.assigned_event = None
        self.assigned_thermal = None
        self.current_event = None
        self.current_thermal = None
        self._thermal_candidate = None
        self._investigation_start_time = None
        self._open_thermal_offer_id = None

    def SafeLanding(self):
        """Ensure landing state and command a safe terminal descent."""
        # ensure landing state and command a safe terminal descent
        if self.flight_state != FlightState.LANDING:
            self._transition_to_state(FlightState.LANDING)
        self.vz = self.cfg.landing_descent_rate
        self.V_h = max(0.0, self.V_h - 1.0 * self.dt)
        if self.pos[2] <= 0.05:
            self.pos[2] = 0.0
            self.V_h = 0.0
            self.vz = 0.0

    def _finalize_landing(self):
        """Finalize landing sequence and retire the agent."""
        # clamp to ground and stop motion
        self.pos[2] = 0.0
        self.V_h = 0.0
        self.vz = 0.0
        self.landing_target_xy = None
        
        # optional: tell the network once
        try:
            tier = self.get_tier()
            tier_str = tier.value if tier is not None else "ineligible"
            
            self.comm.broadcast(self.uav_id, MessageType.TASK_CANCEL, {"task_id": "__ALL__"})
            self.comm.broadcast(self.uav_id, MessageType.AGENT_STATE, {
                "agent_id": self.uav_id,
                "position": self.pos.tolist(),
                "battery_level": float(self.battery_pct()),
                "flight_state": FlightState.LANDING.value,
                "health_status": "OFFLINE",
                "tier_status": tier_str,
                "timestamp": self.tnow
            })
            # if the network supports deregistration, use it
            if hasattr(self.comm, "deregister_agent"):
                self.comm.deregister_agent(self.uav_id)
        except Exception:
            pass
            
        # retire the agent
        self.mission_completed = True
        self.is_active = False

    # ----------------------- Navigation Helpers -----------------------
    def _update_waypoint_navigation(self):
        """Navigate through waypoint sequence with ping-pong pattern."""
        if not self.waypoints or self.current_wp_index < 0:
            return
        if self.current_wp_index >= len(self.waypoints):
            return

        wp = self.waypoints[self.current_wp_index]
        vec = wp[:2] - self.pos[:2]
        dist = float(np.linalg.norm(vec))

        if dist < self.cfg.waypoint_tol:
            if self.ping_pong:
                # Ping-pong navigation: 0→1→...→N-1→N-2→...→1→0
                if self.wp_dir == 1:  # Moving forward
                    if self.current_wp_index == len(self.waypoints) - 1:
                        # Reached end, reverse direction
                        self.wp_dir = -1
                        self.current_wp_index -= 1
                    else:
                        self.current_wp_index += 1
                else:  # Moving backward (wp_dir == -1)
                    if self.current_wp_index == 0:
                        # Reached start, reverse direction
                        self.wp_dir = 1
                        self.current_wp_index += 1
                    else:
                        self.current_wp_index -= 1
            else:
                # Standard sequential navigation
                self.current_wp_index += 1
        else:
            self.target_heading = math.atan2(vec[0], vec[1])
            self.target_alt = float(wp[2])
            self.target_speed = self.cfg.cruise_speed
            self._fly_towards_target()

    def _goto(self, x: float, y: float):
        """Set heading toward target position."""
        vec = np.array([x, y]) - self.pos[:2]
        if np.linalg.norm(vec) > 1.0:
            self.target_heading = math.atan2(vec[0], vec[1])

    def _goto_patrol_route(self):
        """Navigate back to patrol route."""
        if self.waypoints and 0 <= self.current_wp_index < len(self.waypoints):
            wp = self.waypoints[self.current_wp_index]
            self._goto(wp[0], wp[1])
            # Do not snap target altitude during gliding; let vertical dynamics handle it
            if self.flight_state != FlightState.GLIDING:
                self.target_alt = self.cfg.altitude_ref_m

    def _fly_towards_target(self):
        """Update heading and speed toward targets."""
        err = math.atan2(math.sin(self.target_heading - self.psi),
                         math.cos(self.target_heading - self.psi))
        self.psi += np.clip(self.cfg.k_psi * err, -self.cfg.psi_dot_max, self.cfg.psi_dot_max) * self.dt
        self.V_h += np.clip(self.target_speed - self.V_h, -1.0, 1.0) * 0.1 * self.dt
        self.V_h = np.clip(self.V_h, self.cfg.V_cmd_min, self.cfg.V_cmd_max)
        alt_err = self.target_alt - self.pos[2]
        vz_cmd = np.clip(0.2 * alt_err, self.cfg.descent_rate, self.cfg.climb_rate)
        if self.flight_state != FlightState.GLIDING and vz_cmd < 0.0:
            vz_cap = -abs(getattr(self.cfg, "vz_down_cap_non_glide", 0.4))
            vz_cmd = max(vz_cmd, vz_cap)
        self.vz = vz_cmd

    def _track_waypoints(self, dt):
        """Deterministic patrol tracker with proper heading and altitude control.
           Convention: Vx = V_h * sin(psi), Vy = V_h * cos(psi)."""
        if not self.waypoints or self.current_wp_index < 0:
            return
        n = len(self.waypoints)
        self.current_wp_index = max(0, min(self.current_wp_index, n - 1))

        tx, ty, tz = self.waypoints[self.current_wp_index]
        dx, dy = tx - self.pos[0], ty - self.pos[1]
        dist = float(np.hypot(dx, dy))

        # heading to target (x first, then y)
        psi_cmd = float(np.arctan2(dx, dy))
        psi_dot_max = getattr(self.cfg, "psi_dot_max", 0.6)
        err = (psi_cmd - self.psi + np.pi) % (2*np.pi) - np.pi
        self.psi += np.clip(err, -psi_dot_max * dt, psi_dot_max * dt)

        # speed and altitude
        self.target_alt = float(tz)
        self.V_h = max(getattr(self.cfg, "cruise_speed", 12.0), 0.1)
        alt_err = self.target_alt - self.pos[2]
        vz_cmd = np.clip(0.2 * alt_err, self.cfg.descent_rate, self.cfg.climb_rate)
        if self.flight_state != FlightState.GLIDING and vz_cmd < 0.0:
            vz_cap = -abs(getattr(self.cfg, "vz_down_cap_non_glide", 0.4))
            vz_cmd = max(vz_cmd, vz_cap)
        self.vz = vz_cmd

        # waypoint acceptance + ping-pong
        if dist <= self.wp_accept_radius_m:
            self.current_wp_index += self.wp_dir
            if self.ping_pong:
                if self.current_wp_index >= n:
                    self.wp_dir = -1
                    self.current_wp_index = n - 2 if n >= 2 else 0
                elif self.current_wp_index < 0:
                    self.wp_dir = +1
                    self.current_wp_index = 1 if n >= 2 else 0
            else:
                if self.current_wp_index >= n:
                    self.current_wp_index = 0

    # ----------------------- Cost/Benefit Calculations -----------------------
    def calculate_investigation_cost(self, event: GroundEvent) -> float:
        """Calculate energy cost to investigate an event."""
        p0 = self.pos.copy()
        pe = np.array([event.cx, event.cy, p0[2]])
        d_xy = float(np.linalg.norm(p0[:2] - pe[:2]))
        V_cruise = self.cfg.V_range_opt
        leg_vector = pe[:2] - p0[:2]
        spec_e = self._specific_energy_per_meter(V_cruise, None, leg_vector)
        E_transit = spec_e * d_xy

        # Loiter energy
        phi = self.cfg.loiter_bank_deg * np.pi/180.0
        n = 1.0 / max(np.cos(phi), 0.2)
        V_loiter = self.cfg.V_loiter
        rho, S, CD0, k, W, eta = (self.cfg.air_density, self.cfg.wing_area,
                                  self.cfg.CD0, self.cfg.induced_drag_k,
                                  self.cfg.mass*9.81, self.cfg.prop_eta)
        q = 0.5 * rho * V_loiter**2
        D_par = q * S * CD0
        D_ind = n**2 * k * W**2 / (q * S)
        P_turn = (D_par + D_ind) * V_loiter / max(eta, 1e-3)
        R = V_loiter**2 / (9.81 * np.tan(phi))
        T_orbit = (2*np.pi*R) / max(self.ground_speed(V_loiter), 1.0)
        E_loiter = P_turn * T_orbit
        return float(E_transit + E_loiter)

    def calculate_thermal_benefit(self, thermal_or_msg: Any) -> float:
        """
        Benefit score B_i(t) with fixed cruise references:
        B = m g (h_max - h_i) + P_ref * Δt_th - (P_ref / V_ref) * [ d(p_i, p_t) + d(p_t, p_next) ].
        """
        p = self.pos.copy()

        # Extract thermal parameters and time remaining
        if isinstance(thermal_or_msg, dict):
            center = np.array(thermal_or_msg.get("position", [p[0], p[1]]), dtype=float)
            top_height = float(thermal_or_msg.get("top_height", p[2] + 50.0))
            base_height = float(thermal_or_msg.get("base_height", 0.0))
            t0 = float(thermal_or_msg.get("spawn_time", -1e12))
            t1 = float(thermal_or_msg.get("end_time", 1e12))
            if not (t0 <= self.tnow < t1):
                return -np.inf
            time_remaining = t1 - self.tnow
        else:
            th: Thermal = thermal_or_msg
            center = np.array(th.center[:2], dtype=float)
            top_height = float(th.top_height)
            base_height = float(getattr(th, "base_height", 0.0))
            time_remaining = float(th.time_remaining(self.tnow))

        if p[2] > top_height:
            return -np.inf

        r_xy = float(np.linalg.norm(p[:2] - center))
        t_entry = r_xy / max(self.ground_speed(self.V_ref), 1.0)

        max_dwell = float(self.cfg.max_thermal_dwell_s)
        dt_th = min(max_dwell, time_remaining - t_entry)
        if dt_th <= 0.0:
            return -np.inf

        h_policy_max = self.alt_band[1] if self.thermal_policy is ThermalPolicy.ALT_BAND else p[2]
        h_max = float(min(h_policy_max, top_height))
        dh = max(0.0, h_max - p[2])

        m = float(self.cfg.mass)
        g = 9.81
        E_gain = m * g * dh
        E_saved = self.P_ref * dt_th

        d_detour = self._incremental_detour_length(center)
        E_detour = (self.P_ref / max(self.V_ref, 1.0)) * d_detour

        return float(E_gain + E_saved - E_detour)

    def _specific_energy_per_meter(self, V_air: float, wind_xy: np.ndarray=None, u_hat: Optional[np.ndarray]=None) -> float:
        """Calculate energy per meter traveled."""
        rho = self.cfg.air_density
        S   = self.cfg.wing_area
        CD0 = self.cfg.CD0
        k   = self.cfg.induced_drag_k
        W   = self.cfg.mass * 9.81
        eta = max(self.cfg.prop_eta, 1e-3)
        q = 0.5 * rho * V_air**2
        D_par = q * S * CD0
        D_ind = k * W**2 / (q * S)
        P = (D_par + D_ind) * V_air / eta

        if u_hat is None:
            track = self.vel[:2]
            track = track / (np.linalg.norm(track) + 1e-6)
        else:
            track = u_hat / (np.linalg.norm(u_hat) + 1e-6)

        V_gnd = V_air
        return float(P / V_gnd)

    def _expected_wair(self, thermal_or_msg: Any, pos_xy: np.ndarray) -> float:
        """Expected vertical air velocity in thermal."""
        x, y, z = pos_xy[0], pos_xy[1], self.pos[2]
        if hasattr(thermal_or_msg, "w"):
            return max(0.0, float(thermal_or_msg.w((x, y, z), self.tnow)))
        if isinstance(thermal_or_msg, dict):
            return max(0.0, float(self._expected_wair_from_metrics(thermal_or_msg, x, y, z, self.tnow)))
        return 0.0

    def _expected_wair_from_metrics(self, th_msg: dict, x: float, y: float, z: float, t: float) -> float:
        """Calculate expected updraft from thermal metrics."""
        cx, cy = th_msg.get("position", [x, y])
        cx = float(cx); cy = float(cy)
        radius = float(th_msg.get("radius", 50.0))
        strength = float(th_msg.get("strength", 1.0))
        z_base = float(th_msg.get("base_height", 0.0))
        z_top  = float(th_msg.get("top_height", z + 50.0))
        t0 = float(th_msg.get("spawn_time", -1e12))
        t1 = float(th_msg.get("end_time",  1e12))

        if not (t0 <= t < t1):
            return 0.0
        if z < z_base or z > z_top:
            return 0.0

        dist = math.hypot(x - cx, y - cy)
        if dist > radius:
            return 0.0

        radial = max(0.0, 1.0 - dist / max(radius, 1e-6))
        span = max(1e-6, z_top - z_base)
        hz = (z - z_base) / span
        height = hz/0.7 if hz <= 0.7 else (1.0 - hz) / 0.3
        height = max(0.0, min(1.0, height))
        return float(strength * radial * height)

    def _cruise_power(self, V: float) -> float:
        """Baseline shaft/electrical power in straight-and-level flight at speed V."""
        rho = self.cfg.air_density
        S   = self.cfg.wing_area
        CD0 = self.cfg.CD0
        k   = self.cfg.induced_drag_k
        W   = self.cfg.mass * 9.81
        eta = max(self.cfg.prop_eta, 1e-3)
        q = 0.5 * rho * V**2
        D_par = q * S * CD0
        D_ind = k * W**2 / (q * S)
        return float((D_par + D_ind) * V / eta)

    def _loiter_power_in_still_air(self) -> float:
        """Power required for loitering."""
        phi = self.cfg.loiter_bank_deg * np.pi/180.0
        n = 1.0 / max(np.cos(phi), 0.2)
        V_loiter = self.cfg.V_loiter
        rho, S, CD0, k, W, eta = (self.cfg.air_density, self.cfg.wing_area,
                                  self.cfg.CD0, self.cfg.induced_drag_k,
                                  self.cfg.mass*9.81, self.cfg.prop_eta)
        q = 0.5 * rho * V_loiter**2
        D_par = q * S * CD0
        D_ind = n**2 * k * W**2 / (q * S)
        P_turn = (D_par + D_ind) * V_loiter / max(eta, 1e-3)
        return float(P_turn)

    def _incremental_detour_length(self, thermal_pos_xy: np.ndarray) -> float:
        """Detour: d(p_i, p_t) + d(p_t, p_next); fallback to d(p_i, p_t)."""
        p_xy = self.pos[:2]
        d_to_th = float(np.linalg.norm(p_xy - thermal_pos_xy))

        next_wp_xy = self._next_waypoint_xy()
        if next_wp_xy is not None:
            d_th_to_next = float(np.linalg.norm(thermal_pos_xy - next_wp_xy))
            return d_to_th + d_th_to_next

        return d_to_th

    def _next_waypoint_xy(self) -> Optional[np.ndarray]:
        if self.waypoints and 0 <= self.current_wp_index < len(self.waypoints):
            return self.waypoints[self.current_wp_index][:2]
        if self.planned_route and 0 <= self.current_wp_index < len(self.planned_route):
            return self.planned_route[self.current_wp_index][:2]
        return None

    def _thermal_confidence(self, thermal_or_msg: Any) -> float:
        """Get confidence factor for thermal."""
        if isinstance(thermal_or_msg, dict):
            return 0.7
        return float(np.clip(getattr(thermal_or_msg, "confidence", 0.7), 0.0, 1.0))

    def _thermal_key(self, center, top_height, radius) -> str:
        """Generate unique key for thermal."""
        x, y = np.round(center[0], 1), np.round(center[1], 1)
        th, r = round(top_height, 0), round(radius, 1)
        return f"th_{x}_{y}_{th}_{r}"

    # ----------------------- Task Offers & Communication -----------------------
    def get_tier(self) -> Optional[AgentTier]:
        if self.battery_pct() < 35.0:     # below 35% → not eligible
            return None
        if self.flight_state == FlightState.SOARING_EXPLOITATION:
            return AgentTier.HEALTHY_SOARING
        return AgentTier.HEALTHY_NOMINAL_STATE

    def _broadcast_task_offer(self, task_id: str, task_type: str, payload: Any,
                              tier_gate: str, deadline_s: float, t: float):
        """Initiator broadcasts an offer; peers may accept once."""
        self.active_offers[task_id] = TaskOffer(
            task_id=task_id, task_type=task_type, payload=payload,
            initiator_id=self.uav_id, start_time=t, deadline_s=deadline_s,
            tier_gate=tier_gate, accepts=[]
        )
        self.comm.broadcast(self.uav_id, MessageType.TASK_OFFER, {
            "task_id": task_id,
            "task_type": task_type,
            "tier_gate": tier_gate,
            "deadline_s": deadline_s,
            "payload": self._serialize_task_payload(payload),
            "timestamp": t
        }, priority=1)

    # NOTE: Old _create_handover_request now emits a TaskOffer
    def _create_handover_request(self, event: GroundEvent, t: float):
        task_id = getattr(event, "id", f"evt_{round(event.cx,1)}_{round(event.cy,1)}")
        self._broadcast_task_offer(task_id, "EVENT", event,
                                   tier_gate=self.offer_tier_sequence[0],
                                   deadline_s=self.offer_deadline_default, t=t)

    # Old _handle_handover_requests becomes a no-op (accept is message-driven)
    def _handle_handover_requests(self, t: float) -> bool:
        return False

    def _rank_live_thermal_opportunities(self, t: float):
        """Rank available thermals by benefit (local/world only)."""
        ranked = []
        for th in (self.current_thermals or []):
            if hasattr(th, "active") and not th.active(t):
                continue
            b = float(self.calculate_thermal_benefit(th))
            ranked.append((th, b, "world"))
        ranked.sort(key=lambda r: r[1], reverse=True)
        return ranked

    def _announce_discoveries(self, thermals: List[Thermal], events: List[GroundEvent], t: float):
        """Announce newly discovered thermals when actually experiencing them."""
        for th in (thermals or []):
            if hasattr(th, "active") and not th.active(t):
                continue
            th_key = self._thermal_key(th.center, th.top_height, th.radius)
            if th_key in self.detected_thermal_ids:
                continue

            # Require true "experience": inside radius AND within altitude band
            dist_xy = float(np.linalg.norm(self.pos[:2] - np.array(th.center)))
            alt_ok = (self.pos[2] >= float(getattr(th, "base_height", 0.0))) and (self.pos[2] <= float(th.top_height))
            if dist_xy > float(getattr(th, "radius", 50.0)) or not alt_ok:
                continue

            self.detected_thermal_ids.add(th_key)

            # NEW: persist coordinates + meta for future database use
            if hasattr(self, "flight_logger"):
                self.flight_logger.thermal_detected(
                    t=t,
                    thermal_id=th_key,
                    x=float(th.center[0]),
                    y=float(th.center[1]),
                    radius=float(getattr(th, "radius", 50.0)),
                    base_height=float(getattr(th, "base_height", 0.0)),
                    top_height=float(getattr(th, "top_height", self.pos[2] + 50.0)),
                    strength=float(getattr(th, "strength", 1.0)),
                    source="self"
                )

            # Share it once when actually experiencing the thermal
            self.comm.broadcast(self.uav_id, MessageType.THERMAL_DISCOVERED, {
                "thermal_id": th_key,
                "position": list(th.center),
                "strength": float(getattr(th, "strength", 1.0)),
                "radius": float(getattr(th, "radius", 50.0)),
                "top_height": float(getattr(th, "top_height", self.pos[2] + 50.0)),
                "base_height": float(getattr(th, "base_height", 0.0)),
                "spawn_time": float(getattr(th, "spawn_time", t)),
                "end_time": float(getattr(th, "end_time", t + 300.0))
            })

    def _process_messages(self, messages: List[Message], t: float):
        """Process incoming messages."""
        for msg in messages or []:
            if msg.msg_type == MessageType.TASK_OFFER:
                self._handle_task_offer_msg(msg)
            elif msg.msg_type == MessageType.TASK_ACCEPT:
                self._handle_task_accept_msg(msg)
            elif msg.msg_type == MessageType.TASK_ASSIGN:
                self._handle_task_assign_msg(msg)
            elif msg.msg_type == MessageType.TASK_CANCEL:
                self._handle_task_cancel_msg(msg)
            elif msg.msg_type == MessageType.THERMAL_DISCOVERED:
                self._handle_thermal_discovered_msg(msg)
            elif msg.msg_type in (MessageType.AGENT_STATE, MessageType.HEARTBEAT):
                self._update_peer_state(msg)
            # Back-compat claims (not required by TaskOffer, but harmless)
            elif msg.msg_type == MessageType.TASK_CLAIMED:
                pass

    def _handle_task_offer_msg(self, msg: Message):
        """Peer receives an offer; compute metric and accept once if eligible."""
        data = msg.data

        # Ignore thermal offers entirely (thermals are not assignable tasks)
        if data.get("task_type") == "THERMAL":
            return

        task_id = data["task_id"]

        # Cache the offer shell if first time we see it
        if task_id not in self.active_offers:
            payload = self._deserialize_task_payload(data["task_type"], data.get("payload", {}))
            self.active_offers[task_id] = TaskOffer(
                task_id=task_id, task_type=data["task_type"], payload=payload,
                initiator_id=msg.sender_id, start_time=data.get("timestamp", self.tnow),
                deadline_s=float(data.get("deadline_s", self.offer_deadline_default)),
                tier_gate=str(data.get("tier_gate", AgentTier.HEALTHY_NOMINAL_STATE.value)),
                accepts=[], resolved=False, assignee=None
            )

        offer = self.active_offers[task_id]

        # Only EVENT offers are eligible
        tier = self.get_tier()
        if tier is None or tier.value != offer.tier_gate:
            return

        metric = self.calculate_investigation_cost(offer.payload)  # lower is better
        feasible = (self.energy_wh*3600.0 - metric) >= getattr(self.cfg, "battery_reserve_J", 0.0)
        if not feasible:
            return

        # Accept once
        self.comm.broadcast(self.uav_id, MessageType.TASK_ACCEPT, {
            "task_id": task_id,
            "agent_id": self.uav_id,
            "metric": float(metric),
            "tier": tier.value,
            "timestamp": self.tnow
        })

    def _handle_task_accept_msg(self, msg: Message):
        """Initiator collects accepts."""
        data = msg.data
        task_id = data["task_id"]
        offer = self.active_offers.get(task_id)
        if not offer or offer.resolved:
            return
        if msg.sender_id == offer.initiator_id:
            return
        offer.accepts.append((
            data.get("agent_id", msg.sender_id),
            float(data.get("metric", 0.0)),
            str(data.get("tier", AgentTier.HEALTHY_NOMINAL_STATE.value))
        ))

    def _handle_task_assign_msg(self, msg: Message):
        """Everyone learns who was assigned; assignee adopts."""
        d = msg.data
        task_id = d["task_id"]
        assignee = d.get("assignee")
        # hard ignore any thermal assignment messages
        if d.get("task_type") == "THERMAL":
            return

        offer = self.active_offers.get(task_id)
        if offer:
            offer.resolved, offer.assignee = True, assignee
        elif assignee == self.uav_id:
            # reconstruct minimal EVENT offer so we can adopt
            payload = self._deserialize_task_payload(d.get("task_type","EVENT"), d.get("payload", {}))
            offer = TaskOffer(task_id=task_id, task_type="EVENT", payload=payload,
                              initiator_id=msg.sender_id, start_time=self.tnow,
                              deadline_s=0.0, tier_gate=self.offer_tier_sequence[0],
                              accepts=[], resolved=True, assignee=assignee)

        if assignee == self.uav_id and offer:
            self._adopt_assignment(offer)

        if task_id in self.active_offers:
            del self.active_offers[task_id]

    def _handle_task_cancel_msg(self, msg: Message):
        data = msg.data
        task_id = data.get("task_id")
        if task_id in self.active_offers:
            del self.active_offers[task_id]

    def _handle_thermal_discovered_msg(self, msg: Message):
        """Cache peer thermal broadcasts for detour decisions."""
        d = dict(msg.data or {})
        if "thermal_id" not in d:
            return
        d["received_at"] = float(self.tnow)
        self.peer_thermals[d["thermal_id"]] = d

    def _update_peer_state(self, msg: Message):
        """Update peer state information."""
        peer_id = msg.sender_id
        d = msg.data or {}
        self.peer_states[peer_id] = {
            "position": d.get("position"),
            "battery_pct": d.get("battery_pct") or d.get("battery_level"),
            "tier": d.get("tier") or d.get("tier_status"),
            "mode": d.get("mode") or d.get("state"),
            "timestamp": msg.timestamp
        }

    def _update_offers(self, t: float):
        """Initiator resolves offers at deadline, assigns deterministically."""
        for task_id, offer in list(self.active_offers.items()):
            if offer.resolved:
                del self.active_offers[task_id]
                continue

            # Only initiator resolves
            if offer.initiator_id != self.uav_id:
                continue

            elapsed = t - offer.start_time
            if elapsed < offer.deadline_s:
                continue

            if offer.accepts:
                if offer.task_type == "EVENT":
                    agent_id, metric, _ = min(offer.accepts, key=lambda r: (r[1], r[0]))
                else:
                    agent_id, metric, _ = max(offer.accepts, key=lambda r: (r[1], r[0]))
                offer.assignee, offer.resolved = agent_id, True
                self.comm.broadcast(self.uav_id, MessageType.TASK_ASSIGN, {
                    "task_id": task_id,
                    "task_type": offer.task_type,
                    "assignee": agent_id,
                    "payload": self._serialize_task_payload(offer.payload)
                }, priority=1)

                # adopt if winner is self
                if agent_id == self.uav_id:
                    self._adopt_assignment(offer)
                else:
                    # back-off if we're the discoverer exploiting this same thermal
                    if offer.task_type == "THERMAL" and self.current_thermal is not None:
                        curr_key = self._thermal_key(self.current_thermal.center,
                                                     self.current_thermal.top_height,
                                                     self.current_thermal.radius)
                        if curr_key == task_id and self.flight_state == FlightState.SOARING_EXPLOITATION:
                            self._open_thermal_offer_id = None
                            self._transition_to_state(FlightState.GLIDING)
            else:
                # Optionally relax the gate and re-offer to next tier
                if offer.task_type == "EVENT":
                    try:
                        idx = self.offer_tier_sequence.index(offer.tier_gate)
                        if idx + 1 < len(self.offer_tier_sequence):
                            # re-offer with broader tier
                            offer.tier_gate = self.offer_tier_sequence[idx + 1]
                            offer.start_time = t
                            offer.accepts = []
                            self.comm.broadcast(self.uav_id, MessageType.TASK_OFFER, {
                                "task_id": task_id,
                                "task_type": offer.task_type,
                                "tier_gate": offer.tier_gate,
                                "deadline_s": offer.deadline_s,
                                "payload": self._serialize_task_payload(offer.payload),
                                "timestamp": t
                            }, priority=1)
                        else:
                            # fallback: initiator self-investigates the event
                            offer.resolved = True
                            self._is_fallback = True
                            offer.assignee = self.uav_id
                            self.comm.broadcast(self.uav_id, MessageType.TASK_ASSIGN, {
                                "task_id": task_id,
                                "task_type": offer.task_type,
                                "assignee": self.uav_id,
                                "payload": self._serialize_task_payload(offer.payload)
                            }, priority=1)
                            self._adopt_assignment(offer)
                    except ValueError:
                        # defensive: treat as no more tiers
                        offer.resolved = True
                        self._is_fallback = True
                        offer.assignee = self.uav_id
                        self.comm.broadcast(self.uav_id, MessageType.TASK_ASSIGN, {
                            "task_id": task_id,
                            "task_type": offer.task_type,
                            "assignee": self.uav_id,
                            "payload": self._serialize_task_payload(offer.payload)
                        }, priority=1)
                        self._adopt_assignment(offer)
                else:
                    # THERMAL: no tier relaxation. No acceptors ⇒ keep exploiting.
                    offer.resolved = True
                    # optional bookkeeping:
                    # self.comm.broadcast(self.uav_id, MessageType.TASK_CANCEL, {"task_id": task_id})

            if offer.resolved:
                # Also clear the flag if it matches
                if offer.task_type == "THERMAL" and self._open_thermal_offer_id == task_id:
                    self._open_thermal_offer_id = None
                del self.active_offers[task_id]

    def _adopt_assignment(self, offer: TaskOffer):
        """Local transition upon being assigned."""
        if offer is None:
            # No local offer record - ignore assignment
            return
            
        if offer.task_type == "EVENT":
            self.assigned_event = offer.payload
            self._transition_to_state(FlightState.EVENT_INVESTIGATION)
        else:  # "THERMAL"
            self._thermal_candidate = offer.payload
            self._transition_to_state(FlightState.SOARING_EXPLOITATION)

    def _serialize_task_payload(self, payload: Any) -> dict:
        if isinstance(payload, GroundEvent):
            return {"type": "EVENT", "cx": float(payload.cx), "cy": float(payload.cy),
                    "level": str(getattr(payload, "level", "High")), "id": getattr(payload, "id", "")}
        if isinstance(payload, Thermal):
            return {"type": "THERMAL", "position": [float(payload.center[0]), float(payload.center[1])],
                    "radius": float(getattr(payload, "radius", 50.0)),
                    "top_height": float(getattr(payload, "top_height", self.pos[2] + 50.0)),
                    "base_height": float(getattr(payload, "base_height", 0.0)),
                    "spawn_time": float(getattr(payload, "spawn_time", self.tnow)),
                    "end_time": float(getattr(payload, "spawn_time", self.tnow) + float(getattr(payload, "lifetime", 300.0)))}
        if isinstance(payload, dict):
            return payload
        return {}

    def _deserialize_task_payload(self, task_type: str, payload: dict) -> Any:
        if task_type == "EVENT":
            e = GroundEvent(cx=float(payload.get("cx", 0.0)),
                            cy=float(payload.get("cy", 0.0)),
                            level=str(payload.get("level", "High")))
            e.id = payload.get("id") or f"evt_{round(e.cx,1)}_{round(e.cy,1)}"
            return e
        if task_type == "THERMAL":
            th = Thermal(center=(float(payload.get("position",[0,0])[0]),
                                 float(payload.get("position",[0,0])[1])),
                         condition='Medium', t0=float(payload.get("spawn_time", self.tnow)))
            th.radius = float(payload.get("radius", 50.0))
            th.top_height = float(payload.get("top_height", self.pos[2]+50.0))
            th.base_height = float(payload.get("base_height", 0.0))
            th.spawn_time = float(payload.get("spawn_time", self.tnow))
            end_time = float(payload.get("end_time", th.spawn_time + 300.0))
            th.lifetime = max(1.0, end_time - th.spawn_time)
            return th
        return payload

    def broadcast_state(self):
        """Broadcast agent state to peers."""
        if not self.is_active:
            return
            
        tier = self.get_tier()
        tier_str = tier.value if tier is not None else "ineligible"
            
        self.comm.broadcast(
            self.uav_id,
            MessageType.AGENT_STATE,
            {
                "agent_id": self.uav_id,
                "position": self.pos.tolist(),
                "battery_level": float(self.battery_pct()),
                "battery_pct": float(self.battery_pct()),  # added for peers that read this key
                "flight_state": self.flight_state.value,
                "current_task": self.current_event.id if self.current_event else "",
                "health_status": "OK" if self.battery_pct() > self.battery_critical_pct else "CRITICAL",
                "tier_status": tier_str,
                "FEnergy_J": self.compute_FEnergy(),
                "J_value": self.mission_value_J(),
                "timestamp": self.tnow
            }
        )
        
        # Log communication with flight_logger
        self.flight_logger.message(
            t=self.t,
            kind="agent_state",
            payload={"from": self.uav_id, "to": "ALL", "timestamp": self.tnow}
        )

    # ----------------------- Objectives -----------------------
    def compute_FEnergy(self) -> float:
        """Objective 2: FEnergy = Σ u*P_shaft*dt - Σ B"""
        return float(self.cmotor_J - self.egain_J)

    def mission_value_J(self) -> float:
        """Objective 1: J(t) = Σ w_p(e)[α·D_e + β·I_e]·exp(-λΔt_e)"""
        total = 0.0
        for eid, rec in self.event_value_log.items():
            w = self.obj1_weights.get(rec.get("priority","Medium"), 1.0)
            D = 1.0 if rec.get("detected") else 0.0
            I = 1.0 if rec.get("investigated") else 0.0
            t_spawn = float(rec.get("t_spawn", self.t) or self.t)
            t_detect_raw = rec.get("t_detect", self.t) if rec.get("detected") else self.t
            t_detect = float(t_detect_raw or self.t)
            delta_t = max(0.0, t_detect - t_spawn)
            discount = math.exp(-self.obj1_lambda * delta_t)
            total += w * (self.obj1_alpha * D + self.obj1_beta * I) * discount
        return float(total)

    def _log_event_detections(self, events: List[GroundEvent], t: float):
        """Mark detections when within sensor range."""
        REOIR = self.cfg.sensor_slant_max_m
        for e in events or []:
            eid = getattr(e, "id", f"evt_{round(e.cx,1)}_{round(e.cy,1)}")
            if eid not in self.event_value_log:
                self.event_value_log[eid] = {
                    "detected": False,
                    "investigated": False,
                    "t_spawn": float(getattr(e, "spawn_time", t)),
                    "t_detect": None,
                    "priority": str(getattr(e, "level", "Medium"))
                }

            dx = self.pos[0] - e.cx
            dy = self.pos[1] - e.cy
            slant = math.sqrt(dx*dx + dy*dy + (self.pos[2]**2))
            if slant <= REOIR and not self.event_value_log[eid]["detected"]:
                self.event_value_log[eid]["detected"] = True
                self.event_value_log[eid]["t_detect"] = float(getattr(e, "detection_time", t))
                
                # Log event detection with flight_logger
                self.flight_logger.event_detected(
                    event_id=eid, t_detect=t, spawn_t=getattr(e, "spawn_time", t),
                    priority=str(getattr(e, "level", "Medium")), 
                    region_id=getattr(e, "region_id", ""),
                    in_aoi=True, detected_by=self.uav_id
                )
                
                # Log event detection
                region_id = getattr(self, "_region_of", lambda x,y: "")(e.cx, e.cy) if hasattr(self, "_region_of") else ""
                in_aoi = getattr(self, "_in_aoi", lambda x,y,t: True)(e.cx, e.cy, t) if hasattr(self, "_in_aoi") else True
                self.log.event_detected(eid,
                                        t_detect=self.event_value_log[eid]["t_detect"],
                                        spawn_t=self.event_value_log[eid]["t_spawn"],
                                        priority=self.event_value_log[eid]["priority"],
                                        region_id=region_id, in_aoi=in_aoi, detected_by=self.uav_id)

    def _log_event_investigation(self, event_id: str):
        """Mark investigation in J(t) log."""
        rec = self.event_value_log.get(event_id)
        if rec is None:
            self.event_value_log[event_id] = {
                "detected": True, "investigated": True,
                "t_spawn": self.t, "t_detect": self.t, "priority": "High"
            }
        else:
            rec["investigated"] = True
        
        # Log event investigation
        self.log.event_investigated(event_id, t_inv=self.tnow, by_uav=self.uav_id)
        
        # Log event investigation with flight_logger
        self.flight_logger.event_investigated(
            event_id=event_id, t_inv=self.tnow, by_uav=self.uav_id
        )

    # ----------------------- Probabilistic Map -----------------------
    def _search_probabilistic_map(self, t: float) -> Optional[Thermal]:
        """Search probabilistic map for thermal opportunities."""
        if not self._ensure_probmap_loaded():
            return None

        season_idx, tod_idx = self._context_indices_from_time(t)
        if season_idx is None or tod_idx is None:
            return None

        import numpy as _np
        aoi_half = float(getattr(self.cfg, 'probmap_aoi_half_width_m', 500.0))
        x, y = float(self.pos[0]), float(self.pos[1])

        if self._to_grid_transform:
            gx, gy = self._to_grid_transform(x, y)
        else:
            gx, gy = x, y

        min_x = gx - aoi_half; max_x = gx + aoi_half
        min_y = gy - aoi_half; max_y = gy + aoi_half

        try:
            import rasterio as _rio
            r_min, c_min = _rio.transform.rowcol(self._grid_affine, min_x, max_y)
            r_max, c_max = _rio.transform.rowcol(self._grid_affine, max_x, min_y)
        except Exception:
            return None

        grid_h = int(self._probmap_meta['grid_dimensions']['height'])
        grid_w = int(self._probmap_meta['grid_dimensions']['width'])
        r_min = max(0, r_min); c_min = max(0, c_min)
        r_max = min(grid_h - 1, r_max); c_max = min(grid_w - 1, c_max)

        if r_min > r_max or c_min > c_max:
            return None

        threshold = float(getattr(self.cfg, 'probmap_probability_threshold', 0.5))
        candidates = []

        for r in range(r_min, r_max + 1):
            for c in range(c_min, c_max + 1):
                cx_m, cy_m = self._grid_affine * (c + 0.5, r + 0.5)
                try:
                    lc = next(self._lc_ds.sample([(cx_m, cy_m)], indexes=1))[0]
                    if lc == self._lc_ds.nodata:
                        lc = 0
                except Exception:
                    lc = 0

                lc_idx = self._lc_code_to_idx.get(int(lc))
                if lc_idx is None:
                    continue

                try:
                    pprob = float(self._probmap[r, c, season_idx, tod_idx, lc_idx])
                except Exception:
                    pprob = 0.0

                if pprob >= threshold:
                    candidates.append(((r, c), pprob, (cx_m, cy_m)))

        if not candidates:
            return None

        to_utm = None
        if self._to_grid_transform is not None:
            try:
                import pyproj
                from config import UTM_CRS
                inv_transformer = pyproj.Transformer.from_crs(self._grid_crs, UTM_CRS, always_xy=True)
                to_utm = inv_transformer.transform
            except Exception:
                to_utm = None

        best = None
        best_score = -1e18
        for (_idx, prob, (_gx, _gy)) in candidates:
            if to_utm:
                ux, uy = to_utm(_gx, _gy)
            else:
                ux, uy = _gx, _gy

            th = Thermal(center=(ux, uy), condition='Medium', t0=t)
            benefit_J = float(self.calculate_thermal_benefit(th))
            score = benefit_J + 0.1 * prob * self.cfg.batt_capacity_wh * 3600.0

            if score > best_score and benefit_J > self.benefit_threshold:
                best = th
                best_score = score

        return best

    def _ensure_probmap_loaded(self) -> bool:
        """Load probabilistic map data."""
        if self._probmap_loaded:
            return True

        import os, json
        try:
            meta_path = getattr(self.cfg, 'probmap_meta_path', None)
            prob_path = getattr(self.cfg, 'probmap_prob_path', None)
            avg_npz_path = getattr(self.cfg, 'probmap_avg_npz_path', None)
            lc_raster_path = getattr(self.cfg, 'probmap_lc_raster_path', None)

            if not (meta_path and prob_path and lc_raster_path):
                return False
            if not (os.path.isfile(meta_path) and os.path.isfile(prob_path) and os.path.isfile(lc_raster_path)):
                return False

            with open(meta_path, 'r') as f:
                self._probmap_meta = json.load(f)

            import numpy as _np
            self._probmap = _np.load(prob_path)

            if avg_npz_path and os.path.isfile(avg_npz_path):
                self._avg_metrics = _np.load(avg_npz_path)

            import rasterio as _rio
            self._lc_ds = _rio.open(lc_raster_path)

            from rasterio import Affine as _Affine
            self._grid_affine = _Affine.from_gdal(*self._probmap_meta['grid_affine_transform_gdal'])
            self._grid_crs = str(self._probmap_meta['grid_crs'])
            self._season_map = self._probmap_meta['context_mappings']['season']
            self._tod_map = self._probmap_meta['context_mappings']['time_of_day']
            lc_map = self._probmap_meta['context_mappings']['land_cover_code_to_index']
            self._lc_code_to_idx = {int(k): v for k, v in (lc_map.items() if isinstance(lc_map, dict) else lc_map)}

            from config import UTM_CRS
            if str(UTM_CRS) != str(self._grid_crs):
                import pyproj
                transformer = pyproj.Transformer.from_crs(UTM_CRS, self._grid_crs, always_xy=True)
                self._to_grid_transform = transformer.transform
            else:
                self._to_grid_transform = None

            self._probmap_loaded = True
            return True
        except Exception:
            return False

    def _context_indices_from_time(self, timestamp: float) -> Tuple[Optional[int], Optional[int]]:
        """Get season and time-of-day indices."""
        import datetime as _dt
        base = _dt.datetime(2025, 6, 1, 12, 0, 0)
        current = base + _dt.timedelta(seconds=float(timestamp))

        season_name = None
        if current.month in [6, 7, 8]:
            season_name = "Summer"
        elif current.month in [5, 9]:
            season_name = "Spring/Fall"

        tod_name = None
        if 10 <= current.hour < 12:
            tod_name = "Morning"
        elif 12 <= current.hour < 16:
            tod_name = "Afternoon"
        elif 16 <= current.hour < 18:
            tod_name = "Late Afternoon"

        s_idx = self._season_map.get(season_name) if (self._season_map and season_name) else None
        t_idx = self._tod_map.get(tod_name) if (self._tod_map and tod_name) else None
        return s_idx, t_idx

    # ----------------------- Public Interface -----------------------
    def set_waypoints(self, wps: List[Tuple[float, float, float]]):
        """Set patrol waypoints and spawn aligned with first leg."""
        self.waypoints = [np.asarray(wp, dtype=float) for wp in wps]
        self.planned_route = self.waypoints.copy()
        if self.waypoints:
            # Spawn at WP0 in-air and face WP1 so psi is consistent immediately
            self.spawn_in_air_at_wp0_start_wp1()

    def spawn_at_first_waypoint(self):
        """Spawn the UAV at the first waypoint on the ground, facing the second waypoint."""
        assert self.waypoints
        x0, y0, z0 = self.waypoints[0]
        self.pos = np.array([float(x0), float(y0), 0.0])  # start on ground at WP0
        if len(self.waypoints) >= 2:
            x1, y1, _ = self.waypoints[1]
            dx, dy = (x1 - x0), (y1 - y0)
            self.psi = float(np.arctan2(dx, dy))          # heading toward WP1
        else:
            self.psi = 0.0

    def spawn_in_air_at_wp0_start_wp1(self):
        """Spawn UAV in the air at WP0 and set heading towards WP1."""
        if not self.waypoints:
            return
        x0, y0, z0 = self.waypoints[0]
        alt = float(z0) if z0 is not None else 400.0

        # position in air at WP0
        self.pos = np.array([float(x0), float(y0), alt], dtype=float)

        # heading toward WP1 (psi so that Vx=Vh*sin(psi), Vy=Vh*cos(psi))
        if len(self.waypoints) >= 2:
            x1, y1, _ = self.waypoints[1]
            self.psi = float(np.arctan2(x1 - x0, y1 - y0))
            self.current_wp_index = 0
        else:
            self.psi = 0.0
            self.current_wp_index = 0

        # initialize targets
        self.armed = True
        self.flight_state = FlightState.NOMINAL_PATROL
        self.vz = 0.0
        self.V_h = self.cfg.cruise_speed
        self.target_heading = self.psi
        self.target_speed = self.cfg.cruise_speed
        self.target_alt = alt

        # at the end of spawn_in_air_at_wp0_start_wp1():
        try:
            self.comm.update_agent_position(self.uav_id, self.pos)
        except Exception:
            pass

    def spawn_in_air_at_wp0(self):
        """Spawn at WP0 in air and start patrol"""
        x0, y0, z0 = self.waypoints[0]
        self.pos = np.array([float(x0), float(y0), float(z0)], dtype=float)
        self.psi = 0.0
        self.V_h = max(getattr(self.cfg, "cruise_speed", 12.0), 0.1)
        self.vz = 0.0
        self.current_wp_index = 0
        self.armed = True
        self.flight_state = FlightState.NOMINAL_PATROL

        # update comms position after spawn
        try:
            self.comm.update_agent_position(self.uav_id, self.pos)
        except Exception:
            pass

    def arm(self):
        """Arm the UAV for flight."""
        self.armed = True  # optional; keep if other code checks it

    def takeoff(self, target_alt_m: float = 400.0):
        """Takeoff to target altitude from current x,y position."""
        # no-op: we already spawned in-air at target altitude
        return

    def _distance_to(self, target_pos) -> float:
        """Calculate distance to target."""
        tp = np.array(target_pos, dtype=float)
        return float(np.linalg.norm(self.pos[:2] - tp[:2]))


# ======================= Collision Avoidance =======================
# class CollisionAvoidance:
#     """Artificial Potential Field collision avoidance."""
#
#     def __init__(self,
#                  d_safe: float = 100.0,
#                  d_obs_safe: float = 150.0,
#                  r_safe: float = 50.0,
#                  r_turn: float = 30.0):
#         self.d_safe = d_safe
#         self.d_obs_safe = d_obs_safe
#         self.r_safe = r_safe
#         self.r_turn = r_turn
#         self.r_a = math.sqrt((r_safe + r_turn)**2 - r_turn**2)
#
#     def calculate_avoidance_velocity(self,
#                                     own_pos: np.ndarray,
#                                     own_vel: np.ndarray,
#                                     goal_vel: np.ndarray,
#                                     neighbors: List[Dict[str, np.ndarray]],
#                                     obstacles: List[Dict[str, np.ndarray]] = None,
#                                     config: PhoenixConfig = None,
#                                     current_heading: float = 0.0,
#                                     dt: float = 1.0) -> np.ndarray:
#         # ----------------------------------------------------------
#         # COLLISION AVOIDANCE DISABLED
#         # Original avoidance logic is commented out below:
#         #
#         # --- original code start ---
#         # """Calculate collision-free velocity command."""
#         # v_cmd = goal_vel.copy()
#         #
#         # for neighbor in neighbors or []:
#         #     v_rep = self._repulsive_velocity(own_pos, own_vel, neighbor['pos'], neighbor['vel'], self.d_safe)
#         #     v_cmd += v_rep
#         #
#         # if obstacles:
#         #     for obstacle in obstacles:
#         #         v_rep = self._repulsive_velocity(own_pos, own_vel, obstacle['pos'], obstacle['vel'], self.d_obs_safe)
#         #         v_cmd += v_rep
#         #
#         # if config:
#         #     V_max = config.V_cmd_max
#         #     V_min = config.V_cmd_min
#         #     k_psi = config.k_psi
#         #     psi_dot_max = config.psi_dot_max
#         # else:
#         #     V_max = 25.0; V_min = 12.0; k_psi = 1.0; psi_dot_max = 0.5
#         #
#         # if np.linalg.norm(v_cmd) > V_max:
#         #     v_cmd = v_cmd / np.linalg.norm(v_cmd) * V_max
#         #
#         # psi_goal = math.atan2(v_cmd[0], v_cmd[1])
#         # psi_err  = np.arctan2(np.sin(psi_goal - current_heading), np.cos(psi_goal - current_heading))
#         # psi_dot  = np.clip(k_psi * psi_err, -psi_dot_max, psi_dot_max)
#         # V = np.clip(np.linalg.norm(v_cmd), V_min, V_max)
#         # psi_next = current_heading + psi_dot * dt
#         #
#         # return np.array([V * math.sin(psi_next), V * math.cos(psi_next), v_cmd[2]])
#         # --- original code end ---
#         #
#         # Now we bypass and return the commanded velocity directly.
#         # ----------------------------------------------------------
#         return goal_vel
#
#     def _repulsive_velocity(self,
#                            p_i: np.ndarray,
#                            v_i: np.ndarray,
#                            p_j: np.ndarray,
#                            v_j: np.ndarray,
#                            d_min: float) -> np.ndarray:
#         """Calculate repulsive velocity from another agent."""
#         r = p_i - p_j
#         d = float(np.linalg.norm(r))
#
#         if d > 2 * d_min:
#             return np.zeros(3)
#
#         v_rel = v_i - v_j
#         u_r = -np.dot(v_rel, r/d) if d > 1e-6 else np.linalg.norm(v_rel)
#
#         if u_r <= 0:
#             return np.zeros(3)
#
#         Q = 4 * np.pi * self.r_a**2 * u_r
#
#         if d > 1e-6:
#             v_ind = Q * r / (4 * np.pi * d**3)
#         else:
#             v_ind = np.array([Q/(4*np.pi), 0, 0])
#
#         v_cap = 10.0
#         v_ind = np.clip(v_ind, -v_cap, v_cap)
#         return v_ind