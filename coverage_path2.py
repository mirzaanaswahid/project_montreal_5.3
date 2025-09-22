#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, math, os
from dataclasses import dataclass
from typing import List, Tuple

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon, MultiPolygon, Point
from shapely.ops import unary_union
from shapely import affinity
from pyproj import Transformer
import matplotlib.pyplot as plt
import time

# ----------- CONFIG -----------
# Use project-local data path (v5.2)
GEOJSON_PATH = r"C:\code\baseline\files\limites-administratives-agglomeration-nad83.geojson"

UTM_CRS = "EPSG:32618"
WGS84   = "EPSG:4326"

OP_ALT_M = 400.0
FOV_DEG  = 90.0
WRITE_WGS84 = True

REGION_ORDER = [
    "Ahuntsic-Cartierville",
    "Villeray-Saint-Michel-Parc-Extension",
    "Rosemont-La Petite-Patrie",
    "Le Plateau-Mont-Royal",
]

EDGE_CLEARANCE_FACTOR = 0.5   # 0.0..1.0 of the swath; 0.5 leaves half-swath gap to border
MANUAL_PHASE_M = None         # set to a number to nudge grid; None = auto optimize

OUT_UTM_JSON   = "single_uav_waypoints_union_utm.json"
OUT_WGS84_JSON = "single_uav_waypoints_union_wgs84.json"
OUT_PLOT_2D    = "map_with_regions.png"
OUT_PLOTLY_3D  = "map_with_regions_3d.html"

# Simulator integration: where per-UAV agent JSONs should be written
try:
    from config import WAYPOINTS_DIR, WAYPOINTS_AGENT_TEMPLATE
except Exception:
    WAYPOINTS_DIR = "assets/waypoints"
    WAYPOINTS_AGENT_TEMPLATE = f"{WAYPOINTS_DIR}/waypoints_agent__{{uav_id}}.json"

# Override to explicit absolute path as requested
WAYPOINTS_DIR = r"C:\code\baseline\assets\waypoints"
WAYPOINTS_AGENT_TEMPLATE = f"{WAYPOINTS_DIR}\\waypoints_agent__{{uav_id}}.json"

# ----------- CORE ----------
def swath_width_from_fov(h_m: float, fov_deg: float) -> float:
    half = math.radians(fov_deg / 2.0)
    return 2.0 * h_m * math.tan(half)

SWATH_M      = swath_width_from_fov(OP_ALT_M, FOV_DEG)
LANE_SPACING = SWATH_M
EDGE_CLEARANCE_M = EDGE_CLEARANCE_FACTOR * SWATH_M

# --- fast-first search (tune later) ---
ANGLE_STEP_DEG = 3.0      # was 1.0
PHASE_SAMPLES  = 80       # was 240
VERBOSE        = True

def to_valid_union(geom):
    if isinstance(geom, (Polygon, MultiPolygon)):
        return unary_union(geom.buffer(0))
    return unary_union(geom)

def inset_polygon(poly: Polygon, inset_m: float) -> Polygon:
    if inset_m <= 0: return poly
    d = float(inset_m)
    for _ in range(6):
        p = poly.buffer(-d)
        if not p.is_empty: return to_valid_union(p)
        d *= 0.5
    return poly

@dataclass
class SweepResult:
    segs: List[Tuple[Tuple[float,float], Tuple[float,float]]]
    angle_deg: float
    phase_m: float

def _rot(poly: Polygon, angle_deg: float):
    origin = Point(poly.centroid.x, poly.centroid.y)
    return affinity.rotate(poly, -angle_deg, origin=origin, use_radians=False), origin

def make_segments_for_phase(poly: Polygon, spacing: float, angle_deg: float, phase_m: float):
    rot_poly, origin = _rot(poly, angle_deg)
    minx, miny, maxx, maxy = rot_poly.bounds
    x0 = (minx - 0.5 * spacing) + (phase_m % spacing)
    x1 = maxx + 0.5 * spacing + spacing
    segs = []
    col = 0
    x = x0
    while x <= x1 + 1e-6:
        base = LineString([(x, miny - spacing), (x, maxy + spacing)])
        inter = rot_poly.intersection(base)
        if not inter.is_empty:
            parts = [inter] if isinstance(inter, LineString) else list(getattr(inter, "geoms", []))
            parts = [p for p in parts if isinstance(p, LineString) and not p.is_empty]
            def ymid(s: LineString):
                (xa,ya),(xb,yb) = list(s.coords); return 0.5*(ya+yb)
            parts.sort(key=ymid)
            seq = []
            for s in parts:
                (xa,ya),(xb,yb) = list(s.coords)
                seq.append(((xa,ya),(xb,yb)) if ya<=yb else ((xb,yb),(xa,ya)))
            if col % 2 == 1:
                seq = list(reversed([(b,a) for (a,b) in seq]))
            for (p0, p1) in seq:
                p0b = affinity.rotate(Point(*p0), angle_deg, origin=origin, use_radians=False)
                p1b = affinity.rotate(Point(*p1), angle_deg, origin=origin, use_radians=False)
                seg_back = LineString([(p0b.x, p0b.y), (p1b.x, p1b.y)])
                clipped = seg_back.intersection(poly)
                if isinstance(clipped, LineString) and not clipped.is_empty:
                    a, b = list(clipped.coords)[0], list(clipped.coords)[-1]
                    if (a[0],a[1]) != (b[0],b[1]): segs.append(((a[0],a[1]), (b[0],b[1])))
                elif isinstance(clipped, MultiLineString):
                    for g in clipped.geoms:
                        if not g.is_empty:
                            a, b = list(g.coords)[0], list(g.coords)[-1]
                            if (a[0],a[1]) != (b[0],b[1]): segs.append(((a[0],a[1]), (b[0],b[1])))
        x += spacing; col += 1
    return segs

def evaluate_phase(poly: Polygon, segments, spacing: float):
    if not segments: return float('inf'), 0.0
    ml = MultiLineString([LineString([a,b]) for (a,b) in segments])
    covered = ml.buffer(spacing*0.5, cap_style=2, join_style=2)
    gap = poly.difference(covered)
    return float(gap.area), float(ml.length)

def choose_angle(poly: Polygon, spacing: float):
    mrr = poly.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)[:4]
    edges = []
    for i in range(4):
        x1,y1 = coords[i]; x2,y2 = coords[(i+1)%4]
        edges.append((math.hypot(x2-x1, y2-y1), math.degrees(math.atan2(y2-y1,x2-x1))))
    ortho = (max(edges, key=lambda t: t[0])[1] + 90.0) % 180.0
    candidates = list(range(0, 180, 5))
    if int(round(ortho)) not in candidates: candidates.append(int(round(ortho)))
    best = None
    for a in candidates:
        segs = make_segments_for_phase(poly, spacing, a, phase_m=0.0)
        score = (len(segs), -sum(LineString([p0,p1]).length for (p0,p1) in segs))
        if best is None or score < best[0]: best = (score, a)
    return float(best[1])

def optimize_phase(poly: Polygon, spacing: float, angle: float):
    samples = 48
    phases = [i * (spacing / samples) for i in range(samples)]
    rot_poly, _ = _rot(poly, angle)
    minx, _, _, _ = rot_poly.bounds
    phase_align = (minx - (minx - 0.5*spacing)) % spacing
    phases += [phase_align, (phase_align + 0.25*spacing) % spacing]
    best = None
    for ph in phases:
        segs = make_segments_for_phase(poly, spacing, angle, ph)
        score = evaluate_phase(poly, segs, spacing)
        if best is None or (score[0], -score[1]) < (best[0][0], -best[0][1]): best = (score, ph)
    return float(best[1])

def segments_to_waypoints(segs):
    pts = []
    for (a,b) in segs:
        if not pts: pts.append(a)
        pts.append(b)
    return pts

# drop-in replacement (snake stitcher) to avoid end-to-end zigzags
def segments_to_waypoints_snake(segs):
    if not segs:
        return []
    pts = [segs[0][0], segs[0][1]]          # a0, b0
    for a, b in segs[1:]:
        pts.append(a)                       # go to start of next lane
        pts.append(b)                       # traverse next lane
    return pts

def dedupe_short_hops(pts, tol=0.5):
    if not pts:
        return []
    out = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0]-out[-1][0], p[1]-out[-1][1]) > tol:
            out.append(p)
    return out

def compress_collinear(points: List[Tuple[float,float]], angle_tol_deg: float=1.0):
    if len(points) <= 2: return points[:]
    keep = [points[0]]
    v_prev = np.subtract(points[1], points[0])
    for i in range(1, len(points)-1):
        v_next = np.subtract(points[i+1], points[i])
        dot = float(np.dot(v_prev, v_next))
        denom = float(np.linalg.norm(v_prev)*np.linalg.norm(v_next) + 1e-9)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, dot/denom))))
        if ang > angle_tol_deg: keep.append(points[i]); v_prev = v_next
        else: v_prev = np.add(v_prev, v_next)
    keep.append(points[-1]); return keep

def path_len_m(pts):
    return 0.0 if len(pts)<2 else float(sum(math.hypot(x2-x1, y2-y1) for (x1,y1),(x2,y2) in zip(pts[:-1], pts[1:])))

# --- COVERAGE VERIFICATION + AUTO-REFINEMENT ---------------------------------
def path_multiline(pts_xy: List[Tuple[float,float]]) -> MultiLineString:
    segs = [LineString([pts_xy[i], pts_xy[i+1]]) for i in range(len(pts_xy)-1)]
    return MultiLineString(segs)

def coverage_metrics(plan_poly: Polygon, pts_xy: List[Tuple[float,float]], swath_m: float):
    ml = path_multiline(pts_xy)
    covered = ml.buffer(swath_m*0.5, cap_style=2, join_style=2)
    gap = plan_poly.difference(covered)
    area_total = float(plan_poly.area)
    area_gap   = float(gap.area)
    pct_gap = 0.0 if area_total == 0 else 100.0*area_gap/area_total
    return {"gap_area_m2": area_gap, "gap_pct": pct_gap, "gap_geom": gap}

def refine_phase_and_angle(plan_poly: Polygon,
                           spacing: float,
                           angle_deg: float,
                           phase0_m: float|None,
                           coarse_phases:int=48,
                           fine_steps:int=21):
    # 1) coarse phase search in [0, spacing)
    phases = [i*(spacing/coarse_phases) for i in range(coarse_phases)]
    if phase0_m is not None:
        phases += [phase0_m % spacing]
    best = None
    for ph in phases:
        segs = make_segments_for_phase(plan_poly, spacing, angle_deg, ph)
        wps = compress_collinear(segments_to_waypoints(segs), 1.0)
        m = coverage_metrics(plan_poly, wps, spacing)
        key = (m["gap_area_m2"], -path_len_m(wps))
        if best is None or key < best[0]:
            best = (key, ph, wps, m)

    # 2) fine local search around best phase, and small angle tweak ±2°
    ph_c = best[1]
    final = best
    for a in [angle_deg-2, angle_deg, angle_deg+2]:
        for d in np.linspace(-0.25, 0.25, fine_steps):   # ±0.25*spacing
            ph = (ph_c + d*spacing) % spacing
            segs = make_segments_for_phase(plan_poly, spacing, a, ph)
            wps  = compress_collinear(segments_to_waypoints(segs), 1.0)
            m    = coverage_metrics(plan_poly, wps, spacing)
            key  = (m["gap_area_m2"], -path_len_m(wps))
            if key < final[0]:
                final = (key, ph, a, wps, m)

    # return best (phase, angle, waypoints, metrics)
    if len(final) == 4:   # coarse stage only
        _, ph_best, wps_best, m_best = final
        return ph_best, angle_deg, wps_best, m_best
    else:
        _, ph_best, a_best, wps_best, m_best = final
        return ph_best, a_best, wps_best, m_best

def plot_gaps(ax, gap_geom, color="red"):
    if gap_geom.is_empty: return
    try:
        geoms = list(gap_geom.geoms)
    except Exception:
        geoms = [gap_geom]
    for g in geoms:
        xs, ys = g.exterior.xy
        ax.fill(xs, ys, facecolor=color, alpha=0.35, edgecolor="none")
# ------------------------------------------------------------------------------

# --- lane spacing verification ----------------------------------------------
def verify_lane_spacing(plan_poly: Polygon, angle_deg: float, segs, spacing: float, tol: float = 1e-3):
    origin = plan_poly.centroid
    xs = []
    for (a, b) in segs:
        mx = 0.5 * (a[0] + b[0])
        my = 0.5 * (a[1] + b[1])
        mr = affinity.rotate(Point(mx, my), -angle_deg, origin=origin, use_radians=False)
        xs.append(mr.x)
    xs.sort()
    cols = []
    for x in xs:  # deduplicate segments from the same column
        if not cols or abs(x - cols[-1]) > tol:
            cols.append(x)
    if len(cols) < 2:
        return {"columns": len(cols), "ok": True}
    deltas = [cols[i + 1] - cols[i] for i in range(len(cols) - 1)]
    err = [abs(d - spacing) for d in deltas]
    return {
        "columns": len(cols),
        "expected_spacing_m": spacing,
        "min_delta_m": min(deltas),
        "max_delta_m": max(deltas),
        "mean_delta_m": float(np.mean(deltas)),
        "max_abs_error_m": max(err),
        "ok": max(err) <= tol,
    }
# ------------------------------------------------------------------------------

# --- lane-only coverage + overlap metrics ------------------------------------
def lane_buffers(segs, swath_m):
    r = swath_m * 0.5
    return [LineString([a, b]).buffer(r, cap_style=2, join_style=2) for (a, b) in segs]

def cov_olap_metrics(target_poly: Polygon, segs: List[Tuple[Tuple[float,float],Tuple[float,float]]], swath_m: float):
    if not segs:
        A = float(target_poly.area)
        return {"gap_area_m2": A, "gap_pct": 100.0, "overlap_area_m2": 0.0,
                "covered": None, "gap_geom": target_poly}
    bufs = lane_buffers(segs, swath_m)
    sum_area = float(sum(b.area for b in bufs))
    covered  = unary_union(bufs)
    gap_geom = target_poly.difference(covered)
    gap_area = float(gap_geom.area)
    overlap_area = max(0.0, sum_area - float(covered.area))
    pct_gap = 0.0 if target_poly.area == 0 else 100.0 * gap_area / float(target_poly.area)
    return {"gap_area_m2": gap_area, "gap_pct": pct_gap, "overlap_area_m2": overlap_area,
            "covered": covered, "gap_geom": gap_geom}

def solve_angle_phase_no_overlap(plan_poly: Polygon,
                                 spacing: float,
                                 swath_m: float,
                                 angle_step_deg: float = 1.0,
                                 phase_samples: int = 240,
                                 tol_gap_area: float = 1e-2,
                                 tol_overlap_area: float = 1e-2):
    best = None
    angles = np.arange(0.0, 180.0, angle_step_deg)
    t0 = time.time()
    for ai, ang in enumerate(angles, 1):
        phases = [(i * spacing) / phase_samples for i in range(phase_samples)]
        for ph in phases:
            segs = make_segments_for_phase(plan_poly, spacing, ang, ph)
            m = cov_olap_metrics(plan_poly, segs, swath_m)
            key = (m["gap_area_m2"], m["overlap_area_m2"])
            if best is None or key < best[0]:
                best = (key, ang, ph, segs, m)
            if m["gap_area_m2"] <= tol_gap_area and m["overlap_area_m2"] <= tol_overlap_area:
                if VERBOSE:
                    print(f"[search] early stop at angle {ang:.1f}°, phase {ph:.3f} m")
                return ang, ph, segs, m
        if VERBOSE and ai % 5 == 0:
            g = best[0][0] if best else float('nan')
            print(f"[search] {ai}/{len(angles)} angles checked | best gap {g:.3f} m^2 | elapsed {time.time()-t0:.1f}s")
    _, ang, ph, segs, m = best
    return ang, ph, segs, m
# -----------------------------------------------------------------------------

# ============================================================================
# ----------- DATA + PLOTS -----------
def load_regions(path, crs, names):
    g = gpd.read_file(path).to_crs(crs)
    out = []
    for n in names:
        sub = g[g["NOM"].str.strip().str.casefold() == n.strip().casefold()]
        geom = unary_union(sub.geometry)
        out.append((n, geom))
    return out, unary_union([p for _, p in out])

def plot_regions_with_waypoints(selected, union_poly, inset_poly, wps_xy, out_path):
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728"]
    fig, ax = plt.subplots(figsize=(12, 10))
    for i, (name, geom) in enumerate(selected):
        color = colors[i % len(colors)]
        if isinstance(geom, MultiPolygon):
            for g in geom.geoms:
                xs, ys = g.exterior.xy
                ax.fill(xs, ys, alpha=0.18, facecolor=color, edgecolor=color, linewidth=1.6)
        else:
            xs, ys = geom.exterior.xy
            ax.fill(xs, ys, alpha=0.18, facecolor=color, edgecolor=color, linewidth=1.6)
        c = geom.representative_point()
        area_km2 = geom.area / 1e6
        ax.text(c.x, c.y, f"{i+1}. {name}\n{area_km2:.1f} km²", fontsize=9, ha="center", va="center")
    # Draw union outline (supports Polygon or MultiPolygon)
    if isinstance(union_poly, MultiPolygon):
        first = True
        for g in union_poly.geoms:
            xs, ys = g.exterior.xy
            ax.plot(xs, ys, color="black", linewidth=2.0, alpha=0.6, label="Union" if first else None)
            first = False
    else:
        xs, ys = union_poly.exterior.xy
        ax.plot(xs, ys, color="black", linewidth=2.0, alpha=0.6, label="Union")
    # Draw inset (edge clearance) outline if present
    if inset_poly is not None and not inset_poly.is_empty:
        if isinstance(inset_poly, MultiPolygon):
            first = True
            for g in inset_poly.geoms:
                xi, yi = g.exterior.xy
                ax.plot(xi, yi, color="grey", linewidth=1.5, linestyle="--", label="Inset (border gap)" if first else None)
                first = False
        else:
            xi, yi = inset_poly.exterior.xy
            ax.plot(xi, yi, color="grey", linewidth=1.5, linestyle="--", label="Inset (border gap)")
    if wps_xy:
        xs, ys = zip(*wps_xy)
        ax.plot(xs, ys, linewidth=2.0, color="purple", label="UAV path")
        for k, (x, y) in enumerate(wps_xy, 1):
            ax.text(x, y, str(k), fontsize=7, ha="center", va="center")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=220)

def plot_regions_with_waypoints_3d_plotly(selected, union_poly, wps_xyz, out_path_html):
    try:
        import plotly.graph_objects as go
    except Exception as e:
        print(f"[ERROR] Plotly not available: {e}. Install 'plotly' to export 3D.")
        return
    fig = go.Figure()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for i, (name, geom) in enumerate(selected):
        color = colors[i % len(colors)]
        geoms = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for j,g in enumerate(geoms):
            xs, ys = g.exterior.xy
            fig.add_trace(go.Scatter3d(x=list(xs), y=list(ys), z=[0]*len(list(xs)),
                                       mode="lines", line=dict(color=color, width=5),
                                       name=name, showlegend=(j==0)))
        c = geom.representative_point()
        fig.add_trace(go.Scatter3d(x=[c.x], y=[c.y], z=[0], mode="text",
                                   text=[f"{i+1}. {name}"], showlegend=False))
    if wps_xyz:
        xs = [p[0] for p in wps_xyz]; ys = [p[1] for p in wps_xyz]; zs = [p[2] for p in wps_xyz]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines+markers",
                                   marker=dict(size=3, color="purple"),
                                   line=dict(color="purple", width=6),
                                   name="UAV Path"))
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="text",
                                   text=[str(i+1) for i in range(len(xs))],
                                   textfont=dict(size=8, color="#333"),
                                   showlegend=False))
    fig.update_layout(title="Single UAV path over regions (3D)",
                      scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Altitude (m)",
                                 aspectmode="data"),
                      margin=dict(l=0,r=0,t=40,b=0), legend=dict(orientation="h"))
    fig.write_html(out_path_html, include_plotlyjs="cdn")

# ----------- MAIN -----------
def main():
    selected, union_poly = load_regions(GEOJSON_PATH, UTM_CRS, REGION_ORDER)
    inset_poly = inset_polygon(to_valid_union(union_poly), EDGE_CLEARANCE_M)
    target_poly = inset_poly if not inset_poly.is_empty else to_valid_union(union_poly)

    # Single-UAV planning: find angle/phase with minimal gaps (no-overlap, spacing=swath)
    ang1, ph1, segs1, m_lane = solve_angle_phase_no_overlap(
        target_poly, LANE_SPACING, LANE_SPACING, ANGLE_STEP_DEG, PHASE_SAMPLES, 1e-2, 1e-2
    )
    wps1 = compress_collinear(segments_to_waypoints_snake(segs1), 1.0)
    wps1 = dedupe_short_hops(wps1)

    # Report UAV1 coverage (lane-buffer based)
    m1 = cov_olap_metrics(target_poly, segs1, LANE_SPACING)
    print(f"[UAV1] gap={m1['gap_pct']:.6f}%  gap_area={m1['gap_area_m2']:.6f} m^2")

    # export (legacy single file for quick inspection)
    def _to_agent(wps): return [{"x":round(x,3),"y":round(y,3),"z":round(OP_ALT_M,2)} for (x,y) in wps]
    wp1 = _to_agent(wps1)

    with open("uav1_waypoints_utm.json","w",encoding="utf-8") as f:
        json.dump({"waypoints": wp1, "mission_info": {"uav":"1","spacing_m":LANE_SPACING}}, f, indent=2)

    if WRITE_WGS84:
        to_ll = Transformer.from_crs(UTM_CRS, WGS84, always_xy=True)
        def _ll(wps):
            out=[]; 
            for x,y in wps:
                lon,lat = to_ll.transform(x,y)
                out.append({"lat":round(lat,7),"lon":round(lon,7),"alt_m":round(OP_ALT_M,2)})
            return out
    json.dump({"waypoints": _ll(wps1)}, open("uav1_waypoints_wgs84.json","w"), indent=2)

    # quick plot
    plot_regions_with_waypoints(selected, union_poly, inset_poly, wps1, "uav1_main.png")

    # report total travel distances
    dist1_m = path_len_m(wps1)
    print(f"[UAV1] distance = {dist1_m/1000.0:.3f} km ({dist1_m:.0f} m)")

    # ==================== NEW: Per-UAV allocation & export ====================
    # Build full ordered list of waypoints (1-based indexing for user intent)
    all_wps = wps1[:]  # already compressed & deduped

    # Helper: extract an inclusive 1-based subrange [start..end]
    def subrange(points, start_1b: int, end_1b: int):
        n = len(points)
        if n == 0:
            return []
        s = max(1, int(start_1b))
        e = max(s, int(end_1b))
        if s > n:
            return []
        e = min(e, n)
        i0, i1 = s - 1, e  # i1 exclusive
        return points[i0:i1]

    # Requested ranges (inclusive) – touching boundaries are intentionally shared.
    # IMPORTANT: Keep the exact boundaries as specified (ascending only, with
    # shared endpoints). Do NOT de-duplicate; ping‑pong behavior is handled
    # by the UAV agent logic within each assigned subrange.
    requested_ranges = [
        ("EAGLE_1",  1,  4),
        ("EAGLE_2",  4,  8),
        ("EAGLE_3",  8, 12),
        ("EAGLE_4", 12, 15),
        ("EAGLE_5", 15, 21),
        ("EAGLE_6", 21, 36),
    ]
    # Clamp to available waypoints but preserve shared boundaries
    total = len(all_wps)
    effective_ranges = []
    for uid, s_req, e_req in requested_ranges:
        if total <= 0:
            effective_ranges.append((uid, s_req, e_req))
            continue
        s_eff = min(max(1, int(s_req)), total)
        e_eff = min(max(s_eff, int(e_req)), total)
        effective_ranges.append((uid, s_eff, e_eff))

    os.makedirs(WAYPOINTS_DIR, exist_ok=True)
    template = WAYPOINTS_AGENT_TEMPLATE

    def write_agent_file(uav_id: str, seq_pts: list[tuple[float,float]], start_idx_local: int = 1, direction: str = "ascending",
                         global_start: int | None = None, global_end: int | None = None):
        out_path = template.replace("{uav_id}", uav_id)
        payload = {
            "waypoints": _to_agent(seq_pts),
            "mission_info": {
                "uav_id": uav_id,
                "spacing_m": LANE_SPACING,
                # Start at the first waypoint of the assigned subrange
                "start_waypoint_index": int(start_idx_local),
                # Ascending only; agent logic handles ping‑pong at ends
                "direction": direction,
                # Optional metadata for audit/debug
                "global_range": {
                    "start": int(global_start) if global_start is not None else None,
                    "end": int(global_end) if global_end is not None else None,
                },
            }
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[write] {uav_id}: {len(seq_pts)} waypoints -> {out_path}")

    # Generate per-UAV files with ascending subranges (shared endpoints allowed)
    for uav_id, g_start, g_end in effective_ranges:
        seq = subrange(all_wps, int(g_start), int(g_end))
        if not seq:
            print(f"[warn] {uav_id}: empty subrange [{g_start}..{g_end}] (total waypoints: {len(all_wps)})")
        write_agent_file(uav_id, seq, start_idx_local=1, direction="ascending",
                         global_start=g_start, global_end=g_end)

    # Print effective ranges for visibility
    eff_str = ", ".join([f"{uid}:[{s}-{e}]" for uid, s, e in effective_ranges])
    print(f"[done] Allocated ascending ranges (boundary-sharing allowed) in {WAYPOINTS_DIR} :: {eff_str}")

if __name__ == "__main__":
    main()
