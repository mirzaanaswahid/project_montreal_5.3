# guidance.py
from __future__ import annotations
import math
from typing import Iterable, Tuple, Optional, Dict, Any, Union

Hotspot = Union[
    Tuple[Tuple[int, int], float, Tuple[float, float]],  # ((r,c), prob, (x,y))  — matches your probmap caller
    Tuple[Tuple[float, float], float]                    # ((x,y), prob)         — simpler form
]

def _extract_xy_prob(h: Hotspot) -> Tuple[Tuple[float, float], float]:
    """Accept either ((r,c), p, (x,y)) or ((x,y), p) and return ((x,y), p)."""
    if len(h) == 3:
        _, p, xy = h  # ((r,c), p, (x,y))
        return (float(xy[0]), float(xy[1])), float(p)
    elif len(h) == 2:
        xy, p = h     # ((x,y), p)
        return (float(xy[0]), float(xy[1])), float(p)
    else:
        raise ValueError("Hotspot must be ((r,c), prob, (x,y)) or ((x,y), prob)")

def _energy_per_meter_j_per_m(*, cruise_power_W: float, speed_mps: float) -> float:
    """Constant travel energy per meter at steady cruise."""
    speed = max(0.1, float(speed_mps))
    return float(cruise_power_W) / speed  # J/m

def _available_energy_J(
    *,
    available_energy_J: Optional[float],
    battery_pct: Optional[float],
    battery_capacity_Wh: Optional[float]
) -> Optional[float]:
    """
    Resolve available energy (J). Priority:
      1) available_energy_J if passed
      2) battery_pct * battery_capacity_Wh (converted to J)
      3) None (meaning: don't enforce a hard range cap)
    """
    if available_energy_J is not None:
        return float(available_energy_J)
    if (battery_pct is not None) and (battery_capacity_Wh is not None):
        frac = max(0.0, min(1.0, float(battery_pct) / 100.0))
        return frac * float(battery_capacity_Wh) * 3600.0
    return None

def pick_hotspot_min_travel(
    *,
    current_xy: Tuple[float, float],
    hotspots: Iterable[Hotspot],
    p_min: float = 0.7,                 # probability threshold for "strong enough"
    cruise_power_W: float = 90.0,       # platform-specific
    speed_mps: float = 12.0,            # must match your sim
    available_energy_J: Optional[float] = None,   # pass if you have it
    battery_pct: Optional[float] = None,          # or pass pct + capacity to compute energy
    battery_capacity_Wh: Optional[float] = None,
    tie_J: float = 200.0                # small hysteresis for “almost equal” costs
) -> Optional[Dict[str, Any]]:
    """
    Simple, fast rule when thermal characteristics are unknown:
      1) Filter hotspots by probability (>= p_min).
      2) Optionally filter by reachability (one-way) using current available energy.
      3) Choose the candidate with the smallest travel energy J(x) = alpha * distance,
         where alpha = P_cruise / V_cruise.
      4) If multiple are within 'tie_J', pick the closer one; if still tied, pick the higher prob.

    Returns a dict with target info, or None if no candidate is safe/strong.
    """
    px, py = float(current_xy[0]), float(current_xy[1])
    alpha = _energy_per_meter_j_per_m(cruise_power_W=cruise_power_W, speed_mps=speed_mps)  # J/m
    E_avail = _available_energy_J(
        available_energy_J=available_energy_J,
        battery_pct=battery_pct,
        battery_capacity_Wh=battery_capacity_Wh
    )

    # One-way range cap (meters) if we know available energy
    r_max_m: Optional[float] = (E_avail / alpha) if (E_avail is not None and alpha > 0.0) else None

    # Build candidate list after filtering by prob (and range if known)
    candidates: list[Dict[str, Any]] = []
    for h in hotspots:
        (x, y), p = _extract_xy_prob(h)
        if p < p_min:
            continue
        dx, dy = float(x) - px, float(y) - py
        d_m = math.hypot(dx, dy)
        if r_max_m is not None and d_m > r_max_m:
            continue
        J = alpha * d_m  # travel energy (J)
        candidates.append({"xy": (x, y), "prob": p, "dist_m": d_m, "cost_J": J})

    if not candidates:
        return None

    # Sort by primary key: cost_J; tie-breakers: smaller distance, then higher prob
    candidates.sort(key=lambda c: (c["cost_J"], c["dist_m"], -c["prob"]))

    # Apply soft tie logic (avoid twitchiness between nearly-equal options)
    best = candidates[0]
    # Look for any other with cost within tie_J that is also closer; if so, prefer it
    for c in candidates[1:]:
        if (c["cost_J"] - best["cost_J"]) <= tie_J:
            if (c["dist_m"] + 1e-6) < best["dist_m"]:
                best = c
            elif abs(c["dist_m"] - best["dist_m"]) <= 1e-3 and c["prob"] > best["prob"]:
                best = c
        else:
            break  # others will be more expensive

    return {
        "target_xy": best["xy"],
        "score_cost_J": best["cost_J"],
        "distance_m": best["dist_m"],
        "prob": best["prob"],
        "alpha_J_per_m": alpha,
        "reachable_radius_m": r_max_m if r_max_m is not None else float("inf"),
        "used_energy_cap": (E_avail is not None)
    }
