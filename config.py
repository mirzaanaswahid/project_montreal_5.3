from dataclasses import dataclass, field
import numpy as np
import unicodedata
import math
import os

# Project root (anchor all relative paths so they work from any CWD)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GEOJSON_PATH = os.path.join(BASE_DIR, "data", "limites-administratives-agglomeration-nad83.geojson")
UTM_CRS = "EPSG:32618"

# Probabilistic thermal map file paths (consolidated under probmap_files/assets)
PROBMAP_FILES_DIR = os.path.join(BASE_DIR, "probmap_files")
PROBMAP_ASSETS_DIR = os.path.join(PROBMAP_FILES_DIR, "assets")
PROBMAP_META_PATH = os.path.join(PROBMAP_ASSETS_DIR, "metadata_4boroughs.json")
PROBMAP_PROB_PATH = os.path.join(PROBMAP_ASSETS_DIR, "prob_map_4boroughs.npy")
PROBMAP_LC_RASTER = os.path.join(BASE_DIR, "files", "landcover-2020-classification.tif")  # land cover raster used to build map

# --- ProbMap runtime hooks (for low-battery assist) ---
PROBMAP_ENABLED = True
PROBMAP_LOW_BATT_PCT = 25.0        # trigger when UAV battery <= this %
PROBMAP_MIN_PROB = 0.60            # only act if cell prob >= this
PROBMAP_SPAWN_BASE = 0.05          # base chance to materialize per check
PROBMAP_SPAWN_GAIN = 0.90          # extra chance scaled by p (0..1)
PROBMAP_COOLDOWN_S = 20.0          # don't spawn again within this many seconds
PROBMAP_NEAR_RADIUS_M = 250.0      # cell search radius around UAV
PROBMAP_JITTER_SIGMA_M = 100.0     # small offset so it's not on exact cell center

# Normalized (legacy compatibility) aliases
pm_meta  = PROBMAP_META_PATH
pm_prob  = PROBMAP_PROB_PATH
pm_lc    = PROBMAP_LC_RASTER

# ============= Centralized File Paths =============
# Asset paths
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
IMAGES_DIR = os.path.join(ASSETS_DIR, "images")
WAYPOINTS_DIR = os.path.join(ASSETS_DIR, "waypoints")

# Data paths
DATA_DIR = os.path.join(BASE_DIR, "data")

# Config paths
CONFIG_DIR = os.path.join(BASE_DIR, "config")

# Specific file paths
WAYPOINTS_PLANNING_PATH = os.path.join(WAYPOINTS_DIR, "waypoints_planning.json")
WAYPOINTS_WGS84_PATH = os.path.join(WAYPOINTS_DIR, "waypoints_wgs84.json")
WAYPOINTS_AGENT_TEMPLATE = os.path.join(WAYPOINTS_DIR, "waypoints_agent__{uav_id}.json")
COVERAGE_PLOT_PATH = os.path.join(IMAGES_DIR, "coverage.png")
EAGLE_COMMS_CONFIG = os.path.join(CONFIG_DIR, "eagle_comms.json")
MODE_TRANSITIONS_CONFIG = os.path.join(CONFIG_DIR, "mode_transitions.json")
UAV_PATH_SUMMARY_CSV = os.path.join(DATA_DIR, "uav_path_summary.csv")

# ============================ Shared Utilities ============================
def normalize_region_key(s: str) -> str:
    """
    Convert Montréal borough names to normalized keys for consistent lookups.
    
    Normalizes: case-folding, accent-stripping, whitespace-trimming, and
    replaces fancy quotes with standard apostrophes.
    
    Examples:
        "Le Plateau-Mont-Royal" → "le plateau-mont-royal"
        "Ahuntsic-Cartierville" → "ahuntsic-cartierville"
        "Villeray-Saint-Michel-Parc-Extension" → "villeray-saint-michel-parc-extension"
    """
    s = s.replace("'", "'").replace("'", "'")
    return unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode().lower().strip()

@dataclass
class PhoenixConfig:
    """
    Platform & guidance parameters used by UAVAgent.
    Add the new cruise‑altitude entry so take‑off uses it.
    """
    # ─── flight envelope ─────────────────────────────────────
    cruise_speed        = 18.0      # m/s
    min_speed           = 12.0
    max_speed           = 25.0

    # turn, accel, climb limits …
    turn_rate_max       = math.radians(30)   # rad/s
    max_accel           = 1.5                # m/s²
    climb_rate          = 3.0                # m/s
    descent_rate        = -3.0               # m/s
    landing_descent_rate= -1.0               # m/s

    # power, aero, mass …
    mass: float = 1.50
    wing_area: float = 0.90
    aspect_ratio: float = 14.0
    oswald_e: float = 0.95
    cda0: float = 0.006
    cd0: float = 0.012
    max_roll_deg: float = 45.0
    landing_speed: float = 8.0
    waypoint_tol: float = 100.0  # Increased from 10.0 to 100.0 for large survey areas
    lookahead_dist: float = 120.0
    prop_radius: float = 0.18
    eta_v: float = 0.87
    t_max: float = 10.5
    max_motor_power_w: float = 400.0
    batt_capacity_ah: float = 5.20
    batt_nominal_v: float = 14.8
    rho: float = 1.225
    wind_enu: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def batt_capacity_wh(self) -> float:
        return self.batt_capacity_ah * self.batt_nominal_v
    
    # EAGLE-specific parameters
    eagle_tier_timeout_s: float = 5.0
    eagle_auction_timeout_s: float = 20.0
    eagle_benefit_threshold_j: float = 500.0
    
    # Aerodynamic parameters
    air_density: float = 1.225  # kg/m³
    CD0: float = 0.012  # Parasitic drag coefficient
    induced_drag_k: float = 0.04  # Induced drag factor
    prop_eta: float = 0.85  # Propeller efficiency
    
    # Operational parameters
    alt_band_m: float = 100.0  # Altitude band (±m)
    V_range_opt: float = 18.0  # Optimal range speed (m/s)
    V_loiter: float = 15.0  # Loiter speed (m/s)
    loiter_bank_deg: float = 30.0  # Bank angle for loiter
    
    # Thermal parameters
    max_thermal_dwell_s: float = 300.0  # Max time in thermal
    motor_cut_fraction: float = 0.9  # Fraction of power saved when motor off
    thermal_detect_margin_m: float = 1.0  # Thermal detection margin in meters
    
    # --- thermal gating & spacing (new) ---
    healthy_distance_gate_m: float = 150.0   # healthy drones chase only within 150 m
    low_distance_gate_m: float     = 1000.0  # low-battery drones may chase within 1 km
    coex_spacing_m: float          = 25.0    # spacing between low-battery co-exploiters
    peer_thermal_ttl_s: float      = 120.0   # keep peer thermal logs for 2 minutes
    
    # Control parameters
    V_cmd_min: float = 12.0
    V_cmd_max: float = 25.0
    k_psi: float = 1.0  # Heading control gain
    psi_dot_max: float = 0.5  # Max heading rate (rad/s)
    
    # Soaring parameters
    altitude_ref_m: float = 400.0  # Reference altitude for soaring (m)
    altitude_max_soar_m: float = 800.0  # max climb when exploiting thermals
    thermal_detour_max_km: float = 2.0  # max extra distance willing to travel
    thermal_conf_min: float = 0.6  # min confidence to engage

    # Glide parameters
    V_best_glide: float = 18.0       # best-glide airspeed (m/s)
    glide_ratio: float = 12.0        # L/D for still-air glide
    glide_sink_min: float = 0.5      # min sink rate during GLIDING (m/s)
    glide_sink_max: float = 1.0      # max sink rate during GLIDING (m/s)
    glide_min_duration_s: float = 20.0  # min time to stay in GLIDING before exiting (s)
    vz_down_cap_non_glide: float = 0.4  # cap downward vertical rate outside GLIDING (m/s)
    
    # Probability map configuration - Updated to match project files directory (absolute)
    probmap_meta_path: str = os.path.join(BASE_DIR, "files", "probability_map_metadata.json")
    probmap_prob_path: str = os.path.join(BASE_DIR, "files", "conditional_probability_map.npy")
    probmap_avg_npz_path: str = os.path.join(BASE_DIR, "files", "average_thermal_metrics.npz")
    probmap_lc_raster_path: str = os.path.join(BASE_DIR, "files", "landcover-2020-classification.tif")

    # Sensor configuration
    sensor_slant_max_m: float = 1000.0

    # Runtime knobs
    probmap_aoi_half_width_m: float = 500.0
    probmap_probability_threshold: float = 0.5