# guidance.py
from __future__ import annotations
import math
from typing import Iterable, Tuple, Optional, Dict, Any

def simple_benefit_score(
    *,
    current_xy: Tuple[float, float],
    current_alt_m: float,
    battery_pct: float,
    goal_xy: Tuple[float, float],
    expected_top_m: float = 1000.0,
    expected_radius_m: float = 300.0,
    cruise_power_W: float = 90.0,         # tune per platform
    speed_mps: float = 12.0,              # must match your sim
    mass_kg: float = 1.6,                 # tune per platform
    climb_efficiency: float = 0.55        # fraction of PE you realistically harvest
) -> float:
    """
    Returns a 'net gain' score (Wh): + is good, - is bad.
    Travel cost (Wh) vs potential energy gain (Wh) if the thermal works out.
    """
    dx = goal_xy[0] - current_xy[0]
    dy = goal_xy[1] - current_xy[1]
    dist_m = math.hypot(dx, dy)

    # Travel energy in Wh (P*t / 3600)
    time_s = dist_m / max(0.1, speed_mps)
    travel_Wh = cruise_power_W * time_s / 3600.0

    # Potential energy gain → Wh
    dh = max(0.0, expected_top_m - current_alt_m)
    pe_J = mass_kg * 9.81 * dh
    gain_Wh = (pe_J / 3600.0) * climb_efficiency

    # Low battery → be conservative (shrink expected benefit)
    if battery_pct < 20.0:
        gain_Wh *= 0.75

    # Farther than ~3 radii away → penalize (less certain)
    if dist_m > 3.0 * max(1.0, expected_radius_m):
        gain_Wh *= 0.6

    return gain_Wh - travel_Wh


def pick_best_hotspot(
    *,
    current_xy: Tuple[float, float],
    current_alt_m: float,
    battery_pct: float,
    candidates: Iterable[Tuple[Tuple[int,int], float, Tuple[float,float]]],  # ((r,c), prob, (x,y))
    default_top_m: float = 1000.0,
    default_radius_m: float = 300.0
) -> Optional[Dict[str, Any]]:
    """
    Given hotspots from the probmap (query_aoi), return the best target dict or None.
    """
    best = None
    best_score = -1e9
    for _rc, p, (x, y) in candidates:
        # Map probability to an effective height/radius boost
        top_m = default_top_m * (0.7 + 0.6 * p)      # 70%..130% of default
        rad_m = default_radius_m * (0.7 + 0.6 * p)

        s = simple_benefit_score(
            current_xy=current_xy,
            current_alt_m=current_alt_m,
            battery_pct=battery_pct,
            goal_xy=(x, y),
            expected_top_m=top_m,
            expected_radius_m=rad_m
        )
        if s > best_score:
            best_score = s
            best = {"target_xy": (x, y), "score_Wh": s, "prob": p, "est_top_m": top_m, "est_radius_m": rad_m}
    return best
