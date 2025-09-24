# mission_logging.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Iterable, Tuple
from collections import defaultdict, Counter
import csv, os, datetime, json
import math

import matplotlib
import os
# Use headless backend only when explicitly requested via environment.
if os.environ.get("EAGLE_PLOTS_HEADLESS", "").strip().lower() in ("1", "true", "yes"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401, ensure 3D toolkit is available
import numpy as np

# ---------- utilities ----------
def ts_run_folder(base: str = "logs", run_name: Optional[str] = None) -> str:
    if run_name is None or not run_name.strip():
        run_name = datetime.datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
    path = os.path.join(base, run_name)
    os.makedirs(path, exist_ok=True)
    return path

def _write_csv(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        # create empty with no header
        open(path, "w").close()
        return
    # Build a stable union of all keys across rows
    first_keys = list(rows[0].keys())
    extra_keys: List[str] = []
    seen = set(first_keys)
    for r in rows[1:]:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                extra_keys.append(k)
    fieldnames = first_keys + extra_keys
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        # Ensure values are serializable; convert unsupported types to string
        def _sanitize(row: Dict[str, Any]) -> Dict[str, Any]:
            out = {}
            for k, v in row.items():
                if isinstance(v, (str, int, float)) or v is None:
                    out[k] = v
                elif isinstance(v, bool):
                    out[k] = bool(v)
                else:
                    out[k] = json.dumps(v) if isinstance(v, (dict, list, tuple)) else str(v)
            return out
        w.writerows(_sanitize(r) for r in rows)

def _is_high(priority: str) -> bool:
    p = (priority or "").strip().lower()
    return p in {"high", "h", "hp", "critical"}

# ---------- per-UAV thermal session ----------
@dataclass
class ThermalSession:
    thermal_id: str
    start_t: float
    start_z: float
    in_core_s: float = 0.0
    broadcasts_sent: int = 0
    offers_issued: int = 0
    offers_won: int = 0

# ---------- per-UAV logger ----------
@dataclass
class FlightLogger:
    uav_id: str

    # raw logs
    ticks: List[Dict[str, Any]] = field(default_factory=list)
    transitions: List[Dict[str, Any]] = field(default_factory=list)
    thermals: List[Dict[str, Any]] = field(default_factory=list)
    comms: List[Dict[str, Any]] = field(default_factory=list)

    # NEW: per-detection records (thermal ID + coordinates + meta)
    thermal_detections: List[Dict[str, Any]] = field(default_factory=list)
    # event detail keyed by event_id
    events: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # session state
    _open_thermal: Optional[ThermalSession] = None

    # ---------- snapshots ----------
    def tick(self, t: float, dt: float, pos, V_h, vz, psi, state: str,
             battery_pct: float, P_elec: float, cmotor_J: float, egain_J: float,
             wind_w: float, inside_thermal: bool, thermal_id: Optional[str],
             current_event_id: Optional[str],
             energy_wh_remaining: Optional[float] = None,
             net_energy_J: Optional[float] = None):
        self.ticks.append({
            "t": float(t), "dt": float(dt), "uav_id": self.uav_id,
            "state": state, "x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]),
            "V_h": float(V_h), "vz": float(vz), "psi": float(psi),
            "battery_pct": float(battery_pct), "P_elec": float(P_elec),
            "cmotor_J": float(cmotor_J), "egain_J": float(egain_J),
            "energy_wh_remaining": (None if energy_wh_remaining is None else float(energy_wh_remaining)),
            "net_energy_J": (None if net_energy_J is None else float(net_energy_J)),
            "wind_w": float(wind_w), "inside_thermal": bool(inside_thermal),
            "thermal_id": thermal_id or "", "current_event_id": current_event_id or ""
        })
        if inside_thermal and self._open_thermal:
            self._open_thermal.in_core_s += float(dt)

    def state_change(self, t: float, old_state: str, new_state: str, pos, battery_pct: float):
        self.transitions.append({
            "t": float(t), "uav_id": self.uav_id, "from": old_state, "to": new_state,
            "x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]),
            "battery_pct": float(battery_pct)
        })

    # ---------- thermals ----------
    def thermal_entry(self, t: float, thermal_id: str, z: float):
        if self._open_thermal and self._open_thermal.thermal_id != thermal_id:
            # force close (defensive)
            self.thermal_exit(t, z, P_ref=0.0)
        if not self._open_thermal:
            self._open_thermal = ThermalSession(thermal_id=thermal_id, start_t=float(t), start_z=float(z))

    def thermal_exit(self, t: float, z: float, P_ref: float):
        if not self._open_thermal:
            return
        sess = self._open_thermal
        duration = max(0.0, float(t) - sess.start_t)
        alt_gain = float(z) - sess.start_z
        energy_saved_J = max(0.0, float(P_ref) * sess.in_core_s)
        self.thermals.append({
            "uav_id": self.uav_id,
            "thermal_id": sess.thermal_id,
            "start_t": sess.start_t,
            "end_t": float(t),
            "duration_s": duration,
            "in_core_s": sess.in_core_s,
            "altitude_gain_m": alt_gain,
            "energy_saved_J": energy_saved_J,
            "broadcasts_sent": sess.broadcasts_sent,
            "offers_issued": sess.offers_issued,
            "offers_won": sess.offers_won
        })
        self._open_thermal = None

    def thermal_inc_broadcast(self):
        if self._open_thermal:
            self._open_thermal.broadcasts_sent += 1

    def thermal_note_offer(self, issued: bool=False, won: bool=False):
        if self._open_thermal:
            if issued: self._open_thermal.offers_issued += 1
            if won:    self._open_thermal.offers_won   += 1

    # NEW: call this once when a UAV first detects a thermal
    def thermal_detected(self, t: float, thermal_id: str,
                         x: float, y: float, radius: float,
                         base_height: float, top_height: float,
                         strength: float, source: str = "self"):
        self.thermal_detections.append({
            "t": float(t), "uav_id": self.uav_id,
            "thermal_id": str(thermal_id),
            "x": float(x), "y": float(y),
            "radius_m": float(radius),
            "base_height_m": float(base_height),
            "top_height_m": float(top_height),
            "strength": float(strength),
            "source": source  # "self" or "peer_log"
        })

    # ---------- events ----------
    def event_spawned(self, event_id: str, spawn_t: float, priority: str,
                      region_id: str, in_aoi: bool):
        rec = self.events.setdefault(event_id, {
            "event_id": event_id, "region_id": region_id, "in_aoi": bool(in_aoi),
            "priority": priority, "spawn_t": float(spawn_t),
            "detected_t": None, "investigated_t": None,
            "detected_by": "", "investigated_by": "",
            "lat_detect_s": None, "lat_investigate_s": None
        })
        # if already existed, keep earliest spawn_t and latest meta if missing
        rec["spawn_t"] = min(float(spawn_t), float(rec.get("spawn_t", spawn_t)))
        if not rec.get("priority"): rec["priority"] = priority
        if rec.get("region_id", "") == "": rec["region_id"] = region_id
        rec["in_aoi"] = bool(in_aoi)

    def event_detected(self, event_id: str, t_detect: float, spawn_t: float,
                       priority: str, region_id: str, in_aoi: bool, detected_by: str):
        rec = self.events.setdefault(event_id, {
            "event_id": event_id, "region_id": region_id, "in_aoi": bool(in_aoi),
            "priority": priority, "spawn_t": float(spawn_t),
            "detected_t": None, "investigated_t": None,
            "detected_by": "", "investigated_by": "",
            "lat_detect_s": None, "lat_investigate_s": None
        })
        # backfill meta
        if rec["detected_t"] is None:
            rec["detected_t"] = float(t_detect)
            rec["detected_by"] = detected_by
            rec["lat_detect_s"] = float(t_detect) - float(rec["spawn_t"])
        # keep richer meta
        if not rec.get("priority"): rec["priority"] = priority
        if rec.get("region_id", "") == "": rec["region_id"] = region_id
        rec["in_aoi"] = bool(in_aoi)

    def event_investigated(self, event_id: str, t_inv: float, by_uav: str):
        rec = self.events.setdefault(event_id, {
            "event_id": event_id, "region_id": "", "in_aoi": False,
            "priority": "", "spawn_t": float(t_inv),
            "detected_t": None, "investigated_t": None,
            "detected_by": "", "investigated_by": "",
            "lat_detect_s": None, "lat_investigate_s": None
        })
        if rec["investigated_t"] is None:
            rec["investigated_t"] = float(t_inv)
            rec["investigated_by"] = by_uav
            rec["lat_investigate_s"] = float(t_inv) - float(rec["spawn_t"])

    # ---------- comms ----------
    def message(self, t: float, kind: str, payload: Dict[str, Any]):
        row = {"t": float(t), "uav_id": self.uav_id, "type": kind}
        row.update({k: ("" if v is None else v) for k, v in (payload or {}).items()})
        self.comms.append(row)

# ---------- multi-UAV aggregator ----------
class MissionRunAggregator:
    def __init__(self, run_name: Optional[str] = None, base_dir: str = "logs"):
        # Root folder (default now "flight_logs") with timestamped run subfolder
        self.run_dir = ts_run_folder(base_dir, run_name)
        self.uav_logs: Dict[str, FlightLogger] = {}
        # authoritative list of appearances (so we count events even if undetected)
        self._appearances: Dict[str, Dict[str, Any]] = {}
        # optional planned waypoints per UAV (list of (x,y[,z]))
        self._waypoints: Dict[str, List[Tuple[float, float]]] = {}

    # attach loggers (one per agent)
    def add_uav_logger(self, logger: FlightLogger):
        self.uav_logs[logger.uav_id] = logger

    def set_uav_waypoints(self, uav_id: str, waypoints: List[Any]):
        pts = []
        for wp in waypoints or []:
            try:
                x = float(wp[0]); y = float(wp[1])
                pts.append((x, y))
            except Exception:
                continue
        self._waypoints[str(uav_id)] = pts

    # tell the aggregator an event appeared (call from sim/world)
    def register_event_appearance(self, event_id: str, spawn_t: float,
                                  priority: str, region_id: str, in_aoi: bool,
                                  center: Optional[Tuple[float, float]] = None,
                                  radius: Optional[float] = None):
        rec = self._appearances.setdefault(event_id, {
            "event_id": event_id, "spawn_t": float(spawn_t),
            "priority": priority, "region_id": region_id, "in_aoi": bool(in_aoi)
        })
        rec["spawn_t"] = min(float(spawn_t), rec["spawn_t"])
        if not rec.get("priority"): rec["priority"] = priority
        if rec.get("region_id", "") == "": rec["region_id"] = region_id
        rec["in_aoi"] = bool(in_aoi)
        if center is not None:
            try:
                rec["cx"], rec["cy"] = float(center[0]), float(center[1])
            except Exception:
                pass
        if radius is not None:
            try:
                rec["radius"] = float(radius)
            except Exception:
                pass
        # Do NOT mirror into every UAV; per-UAV appearance will be computed via FOV coverage

    # -------------- export raw + summaries --------------
    def export_all(self):
        # combine raw logs
        ticks, transitions, thermals, comms, events = [], [], [], [], {}
        # NEW:
        th_dets = []

        for lg in self.uav_logs.values():
            ticks.extend(lg.ticks)
            transitions.extend(lg.transitions)
            thermals.extend(lg.thermals)
            comms.extend(lg.comms)
            # NEW:
            th_dets.extend(lg.thermal_detections)
            for eid, ed in lg.events.items():
                # merge per event (prefer earliest spawn, earliest detect, earliest investigate)
                r = events.setdefault(eid, dict(ed))
                r["spawn_t"] = min(float(r.get("spawn_t", ed["spawn_t"])), float(ed["spawn_t"]))
                # prefer AOI True if any logger has it
                r["in_aoi"] = bool(r.get("in_aoi", False) or ed.get("in_aoi", False))
                # fill missing meta
                if not r.get("priority"): r["priority"] = ed.get("priority", "")
                if not r.get("region_id"): r["region_id"] = ed.get("region_id", "")
                # detect/investigate earliest times
                if ed.get("detected_t") is not None:
                    if r.get("detected_t") is None or ed["detected_t"] < r["detected_t"]:
                        r["detected_t"] = float(ed["detected_t"])
                        r["detected_by"] = ed.get("detected_by", r.get("detected_by", ""))
                        r["lat_detect_s"] = float(r["detected_t"]) - float(r["spawn_t"])
                if ed.get("investigated_t") is not None:
                    if r.get("investigated_t") is None or ed["investigated_t"] < r["investigated_t"]:
                        r["investigated_t"] = float(ed["investigated_t"])
                        r["investigated_by"] = ed.get("investigated_by", r.get("investigated_by", ""))
                        r["lat_investigate_s"] = float(r["investigated_t"]) - float(r["spawn_t"])

        # ensure all appearances exist in events table
        for eid, a in self._appearances.items():
            if eid not in events:
                events[eid] = {
                    "event_id": eid,
                    "region_id": a.get("region_id", ""),
                    "in_aoi": a.get("in_aoi", False),
                    "priority": a.get("priority", ""),
                    "spawn_t": float(a.get("spawn_t", 0.0)),
                    "detected_t": None, "investigated_t": None,
                    "detected_by": "", "investigated_by": "",
                    "lat_detect_s": None, "lat_investigate_s": None
                }

        # write raw CSVs (run folder root)
        _write_csv(os.path.join(self.run_dir, "flight_ticks.csv"), ticks)
        _write_csv(os.path.join(self.run_dir, "state_transitions.csv"), transitions)
        _write_csv(os.path.join(self.run_dir, "thermal_sessions.csv"), thermals)
        _write_csv(os.path.join(self.run_dir, "event_detail.csv"), list(events.values()))
        _write_csv(os.path.join(self.run_dir, "comms.csv"), comms)
        _write_csv(os.path.join(self.run_dir, "thermal_detections.csv"), th_dets)

        # per-UAV folders under run_dir (flight_logs/<run>/UAV_<id>)
        for uid in sorted(self.uav_logs.keys()):
            udir = os.path.join(self.run_dir, f"UAV_{uid}")
            os.makedirs(udir, exist_ok=True)
            _write_csv(os.path.join(udir, "flight_ticks.csv"), [r for r in ticks if r["uav_id"] == uid])
            _write_csv(os.path.join(udir, "thermal_sessions.csv"), [r for r in thermals if r["uav_id"] == uid])
            _write_csv(os.path.join(udir, "state_transitions.csv"), [r for r in transitions if r["uav_id"] == uid])
            _write_csv(os.path.join(udir, "comms.csv"), [r for r in comms if r["uav_id"] == uid])
            _write_csv(os.path.join(udir, "thermal_detections.csv"), [r for r in th_dets if r["uav_id"] == uid])
            # also write a small JSON with metadata
            with open(os.path.join(udir, "meta.json"), "w") as jf:
                json.dump({"uav_id": uid}, jf, indent=2)

        # summaries / metrics and plots
        self._export_metrics(ticks, transitions, thermals, events)
        self._export_plots(ticks, transitions, thermals, th_dets)

    # -------------- metrics --------------
    def _export_metrics(self,
                        ticks: List[Dict[str, Any]],
                        transitions: List[Dict[str, Any]],
                        thermals: List[Dict[str, Any]],
                        events: Dict[str, Dict[str, Any]]):

        # ----- per-UAV time breakdown -----
        # flight time = sum dt
        dt_by_uav = defaultdict(float)
        time_by_uav_state = defaultdict(lambda: defaultdict(float))
        last_cmotor_by_uav = {}
        last_egain_by_uav = {}

        for r in ticks:
            uid = r["uav_id"]; dt = float(r["dt"])
            dt_by_uav[uid] += dt
            time_by_uav_state[uid][r["state"]] += dt
            last_cmotor_by_uav[uid] = float(r["cmotor_J"])
            last_egain_by_uav[uid] = float(r["egain_J"])

        # soaring/gliding from states
        def _get(u, s): return time_by_uav_state[u].get(s, 0.0)

        # thermal sessions by uav
        thermals_by_uav = defaultdict(list)
        thermals_by_id = defaultdict(list)
        for th in thermals:
            thermals_by_uav[th["uav_id"]].append(th)
            thermals_by_id[th["thermal_id"]].append(th)

        rows_uav = []
        for uid in sorted(dt_by_uav.keys()):
            t_total = dt_by_uav[uid]
            t_exploit = _get(uid, "SOARING_EXPLOITATION")
            t_glide   = _get(uid, "GLIDING")
            t_takeoff = _get(uid, "TAKEOFF")
            t_patrol  = _get(uid, "NOMINAL_PATROL")
            t_event   = _get(uid, "EVENT_INVESTIGATION")
            sess = thermals_by_uav.get(uid, [])
            n_th = len(sess)
            in_core_sum = sum(float(s.get("in_core_s", 0.0)) for s in sess)
            alt_gain_sum = sum(float(s.get("altitude_gain_m", 0.0)) for s in sess)
            energy_saved = sum(float(s.get("energy_saved_J", 0.0)) for s in sess)
            cmotor = last_cmotor_by_uav.get(uid, 0.0)
            egain  = last_egain_by_uav.get(uid, 0.0)
            fenergy = cmotor - egain
            rows_uav.append({
                "uav_id": uid,
                "flight_time_s": t_total,
                "time_soaring_exploitation_s": t_exploit,
                "time_gliding_s": t_glide,
                "time_takeoff_s": t_takeoff,
                "time_patrol_s": t_patrol,
                "time_event_investigation_s": t_event,
                "thermal_sessions": n_th,
                "thermal_in_core_s": in_core_sum,
                "thermal_alt_gain_m": alt_gain_sum,
                "thermal_energy_saved_J": energy_saved,
                "cmotor_J": cmotor,
                "egain_J": egain,
                "FEnergy_J": fenergy
            })
        _write_csv(os.path.join(self.run_dir, "metrics_by_uav.csv"), rows_uav)

        # ----- per-thermal summary (across all UAVs) -----
        rows_th = []
        for th_id, lst in sorted(thermals_by_id.items()):
            uavs = {x["uav_id"] for x in lst}
            rows_th.append({
                "thermal_id": th_id,
                "uavs_participated": len(uavs),
                "sessions": len(lst),
                "duration_total_s": sum(float(x["duration_s"]) for x in lst),
                "in_core_total_s": sum(float(x["in_core_s"]) for x in lst),
                "altitude_gain_total_m": sum(float(x["altitude_gain_m"]) for x in lst),
                "energy_saved_total_J": sum(float(x["energy_saved_J"]) for x in lst),
                "broadcasts_total": sum(int(x["broadcasts_sent"]) for x in lst),
                "offers_issued_total": sum(int(x["offers_issued"]) for x in lst),
                "offers_won_total": sum(int(x["offers_won"]) for x in lst),
            })
        _write_csv(os.path.join(self.run_dir, "metrics_by_thermal.csv"), rows_th)

        # ----- event metrics by region & priority -----
        by_region_pri = defaultdict(lambda: {"appear":0, "appear_aoi":0,
                                             "detected":0, "detected_aoi":0,
                                             "investigated":0, "investigated_aoi":0})
        totals = {"appear":0, "appear_aoi":0, "detected":0, "detected_aoi":0,
                  "investigated":0, "investigated_aoi":0,
                  "appear_hp_aoi":0, "investigated_hp_aoi":0}

        for eid, e in events.items():
            region = e.get("region_id","")
            pri = (e.get("priority","") or "").strip()
            key_all = (region, "ALL")
            key_pri = (region, pri or "UNK")
            # appearance
            by_region_pri[key_all]["appear"] += 1
            by_region_pri[key_pri]["appear"] += 1
            totals["appear"] += 1
            if e.get("in_aoi", False):
                by_region_pri[key_all]["appear_aoi"] += 1
                by_region_pri[key_pri]["appear_aoi"] += 1
                totals["appear_aoi"] += 1
                if _is_high(pri): totals["appear_hp_aoi"] += 1
            # detected
            if e.get("detected_t") is not None:
                by_region_pri[key_all]["detected"] += 1
                by_region_pri[key_pri]["detected"] += 1
                totals["detected"] += 1
                if e.get("in_aoi", False):
                    by_region_pri[key_all]["detected_aoi"] += 1
                    by_region_pri[key_pri]["detected_aoi"] += 1
                    totals["detected_aoi"] += 1
            # investigated
            if e.get("investigated_t") is not None:
                by_region_pri[key_all]["investigated"] += 1
                by_region_pri[key_pri]["investigated"] += 1
                totals["investigated"] += 1
                if e.get("in_aoi", False):
                    by_region_pri[key_all]["investigated_aoi"] += 1
                    by_region_pri[key_pri]["investigated_aoi"] += 1
                    totals["investigated_aoi"] += 1
                    if _is_high(pri): totals["investigated_hp_aoi"] += 1

        rows_region = []
        for (region, pri), m in sorted(by_region_pri.items()):
            appear = m["appear"]; appear_aoi = m["appear_aoi"]
            det = m["detected"]; det_aoi = m["detected_aoi"]
            inv = m["investigated"]; inv_aoi = m["investigated_aoi"]
            rows_region.append({
                "region_id": region,
                "priority": pri,
                "appear_total": appear,
                "appear_in_aoi": appear_aoi,
                "detected_total": det,
                "detected_in_aoi": det_aoi,
                "investigated_total": inv,
                "investigated_in_aoi": inv_aoi,
                "detection_rate_%": (100.0*det/appear) if appear>0 else 0.0,
                "detection_rate_in_aoi_%": (100.0*det_aoi/appear_aoi) if appear_aoi>0 else 0.0,
                "investigation_rate_%": (100.0*inv/appear) if appear>0 else 0.0,
                "investigation_rate_in_aoi_%": (100.0*inv_aoi/appear_aoi) if appear_aoi>0 else 0.0,
            })
        _write_csv(os.path.join(self.run_dir, "metrics_by_region_priority.csv"), rows_region)

        # overall summary (incl. HP investigation efficiency in AOI)
        overall = [{
            "appear_total": totals["appear"],
            "appear_in_aoi": totals["appear_aoi"],
            "detected_total": totals["detected"],
            "detected_in_aoi": totals["detected_aoi"],
            "investigated_total": totals["investigated"],
            "investigated_in_aoi": totals["investigated_aoi"],
            "detection_rate_%": (100.0*totals["detected"]/totals["appear"]) if totals["appear"]>0 else 0.0,
            "detection_rate_in_aoi_%": (100.0*totals["detected_aoi"]/totals["appear_aoi"]) if totals["appear_aoi"]>0 else 0.0,
            # Research KPI requested:
            "HP_appear_in_aoi": totals["appear_hp_aoi"],
            "HP_investigated_in_aoi": totals["investigated_hp_aoi"],
            "HP_investigation_efficiency_in_aoi_%": (100.0*totals["investigated_hp_aoi"]/totals["appear_hp_aoi"]) if totals["appear_hp_aoi"]>0 else 0.0
        }]
        _write_csv(os.path.join(self.run_dir, "overall_summary.csv"), overall)

    # -------------- plots --------------
    def _export_plots(self,
                      ticks: List[Dict[str, Any]],
                      transitions: List[Dict[str, Any]],
                      thermals: List[Dict[str, Any]],
                      th_dets: List[Dict[str, Any]]):
        # per-UAV path with overlays
        by_uid_ticks = defaultdict(list)
        for r in ticks:
            by_uid_ticks[r["uav_id"]].append(r)
        # transitions by UAV
        by_uid_transitions = defaultdict(list)
        for tr in transitions:
            try:
                by_uid_transitions[tr.get("uav_id", "")].append(tr)
            except Exception:
                pass
        # imports for plotting extras
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator

        # build events with geometry
        ev_geoms = {}
        for eid, e in self._appearances.items():
            if "cx" in e and "cy" in e:
                ev_geoms[eid] = (float(e["cx"]), float(e["cy"]), float(e.get("radius", 50.0)), str(e.get("priority", "Medium")))

        # helper colors
        pri_color = {"High": "crimson", "Medium": "gold", "Low": "lightskyblue"}

        for uid, rows in by_uid_ticks.items():
            if not rows:
                continue
            udir = os.path.join(self.run_dir, f"UAV_{uid}")
            os.makedirs(udir, exist_ok=True)

            xs = [r["x"] for r in rows]
            ys = [r["y"] for r in rows]
            ts = [r["t"] for r in rows]

            fig, ax = plt.subplots(figsize=(10, 8))
            ax.plot(xs, ys, '-', lw=1.2, color="#1f77b4", label="Trajectory")
            # Waypoints overlay (if known)
            if uid in self._waypoints and self._waypoints[uid]:
                wx, wy = zip(*self._waypoints[uid])
                ax.plot(wx, wy, 'k--', lw=1.0, alpha=0.6, label="Waypoints")
                ax.scatter(wx, wy, c='k', s=10)
            # Thermal detections overlay
            th_points = [(d["x"], d["y"]) for d in th_dets if d.get("uav_id") == uid]
            if th_points:
                tx, ty = zip(*th_points)
                ax.scatter(tx, ty, c="#7a0177", s=20, label="Thermal detections")
            # Event positions
            for eid, (ex, ey, er, pri) in ev_geoms.items():
                ax.add_patch(plt.Circle((ex, ey), er, color=pri_color.get(pri, 'gray'), fill=False, alpha=0.5, lw=0.8))

            ax.set_title(f"UAV {uid} Flight Path")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.grid(True, ls=':')
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(udir, "flight_path.png"), dpi=150)
            plt.close(fig)

            # Battery usage over time
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            bp = [r.get("battery_pct", 0.0) for r in rows]
            ax2.plot(ts, bp, '-', color="#2ca02c")
            ax2.set_title(f"UAV {uid} Battery % vs Time")
            ax2.set_xlabel("time (s)")
            ax2.set_ylabel("battery (%)")
            ax2.grid(True, ls=':')
            fig2.tight_layout()
            fig2.savefig(os.path.join(udir, "battery_over_time.png"), dpi=150)
            plt.close(fig2)

            # -------- Altitude with state overlays + glide intervals --------
            # Guard required columns
            if not all(('t' in rr and 'z' in rr) for rr in rows):
                print(f"[plots] WARNING: Skipping altitude plot for {uid}: missing 't' or 'z' in ticks.")
            else:
                # Display-friendly UAV name: replace EAGLE_ with UAV_
                disp_uid = str(uid)
                if isinstance(disp_uid, str) and disp_uid.upper().startswith("EAGLE_"):
                    try:
                        n = int(disp_uid.split("_",1)[1])
                        disp_uid = f"UAV_{n}"
                    except Exception:
                        disp_uid = disp_uid.replace("EAGLE", "UAV")
                rows_sorted = sorted(rows, key=lambda rr: float(rr.get('t', 0.0)))
                t_vals = [float(rr['t']) for rr in rows_sorted]
                z_vals = [float(rr['z']) for rr in rows_sorted]
                if len(t_vals) == 0:
                    print(f"[plots] WARNING: Skipping altitude plot for {disp_uid}: empty time series.")
                else:
                    t_min = min(t_vals); t_max = max(t_vals)
                    eps = 1e-3
                    t_plot = [t_min - eps] + t_vals + [t_max + eps]
                    z_plot = [0.0] + z_vals + [0.0]
                    t_hr = [tt/3600.0 for tt in t_plot]

                    # Build intervals [t_i, t_{i+1}) from transitions
                    tr_rows = by_uid_transitions.get(uid, [])
                    tr_sorted = sorted([tr for tr in tr_rows if 't' in tr and 'to' in tr], key=lambda tr: float(tr['t']))
                    intervals = []
                    if tr_sorted:
                        for i, tri in enumerate(tr_sorted):
                            start_s = float(tri['t'])
                            state = str(tri['to'])
                            end_s = float(tr_sorted[i+1]['t']) if (i+1) < len(tr_sorted) else t_max
                            if end_s > start_s:
                                s = max(start_s, t_min)
                                e = max(s, min(end_s, t_max))
                                if e > s:
                                    intervals.append((s, e, state))

                    # Glide intervals
                    glide_intervals = []
                    total_glide_s = 0.0
                    for s, e, st in intervals:
                        if st == 'GLIDING':
                            dur = max(0.0, e - s)
                            glide_intervals.append({
                                'start_t_s': s,
                                'end_t_s': e,
                                'duration_s': dur,
                                'duration_min': dur/60.0,
                            })
                            total_glide_s += dur

                    # Output folder for plots per spec
                    plots_dir = os.path.join(self.run_dir, 'plots', str(disp_uid))
                    os.makedirs(plots_dir, exist_ok=True)
                    # Save glide intervals CSV
                    csv_path = os.path.join(plots_dir, f"{disp_uid}_glide_intervals.csv")
                    with open(csv_path, 'w', newline='') as fcsv:
                        fieldnames = ['start_t_s','end_t_s','duration_s','duration_min']
                        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
                        writer.writeheader()
                        for row in glide_intervals:
                            writer.writerow(row)
                    # Console totals
                    if total_glide_s > 0.0:
                        print(f"[plots] {disp_uid}: total gliding time = {total_glide_s:.1f} s ({total_glide_s/60.0:.2f} min, {total_glide_s/3600.0:.2f} hr)")
                    else:
                        print(f"[plots] {disp_uid}: total gliding time = 0.0 s")

                    # Academic style
                    try:
                        plt.rcParams['font.family'] = 'serif'
                    except Exception:
                        pass
                    fig_alt, ax_alt = plt.subplots(figsize=(8, 4), dpi=300)
                    # Altitude line
                    ax_alt.plot(t_hr, z_plot, color='black', linewidth=1.6, label=f"{disp_uid} Altitude")

                    # State colors
                    state_color = {
                        'NOMINAL_PATROL': '#1f77b4',
                        'EVENT_INVESTIGATION': '#e377c2',
                        'SOARING_EXPLOITATION': '#ff7f0e',
                        'GLIDING': '#2ca02c',
                        'LANDING': '#9467bd',
                    }
                    default_color = '#cccccc'
                    # Shade intervals
                    for s, e, st in intervals:
                        ax_alt.axvspan(s/3600.0, e/3600.0, color=state_color.get(st, default_color), alpha=0.33, linewidth=0)

                    # Labels, grid, spines, ticks
                    ax_alt.set_title(f"{disp_uid} Altitude with State Transitions")
                    ax_alt.set_xlabel("Time (hours)")
                    ax_alt.set_ylabel("Altitude (m)")
                    ax_alt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
                    for sp in ['top','right']:
                        ax_alt.spines[sp].set_visible(False)
                    ax_alt.xaxis.set_major_locator(MaxNLocator(12))

                    # Legend
                    legend_handles = [
                        Line2D([0],[0], color='black', lw=1.6, label=f"{disp_uid} Altitude")
                    ]
                    legend_handles.extend([
                        Patch(facecolor=state_color['NOMINAL_PATROL'], alpha=0.33, label='Nominal Patrol'),
                        Patch(facecolor=state_color['EVENT_INVESTIGATION'], alpha=0.33, label='Event Investigation'),
                        Patch(facecolor=state_color['SOARING_EXPLOITATION'], alpha=0.33, label='Soaring Exploitation'),
                        Patch(facecolor=state_color['GLIDING'], alpha=0.33, label='Gliding'),
                        Patch(facecolor=state_color['LANDING'], alpha=0.33, label='Landing'),
                    ])
                    ax_alt.legend(handles=legend_handles, loc='best')
                    fig_alt.tight_layout()
                    # Save
                    out_png = os.path.join(plots_dir, f"{disp_uid}_altitude_with_states.png")
                    out_pdf = os.path.join(plots_dir, f"{disp_uid}_altitude_with_states.pdf")
                    fig_alt.savefig(out_png, dpi=300, bbox_inches='tight')
                    fig_alt.savefig(out_pdf, dpi=300, bbox_inches='tight')
                    plt.close(fig_alt)

            # -------- Per-UAV Thermal Usage 2D Maps + Stats --------
            try:
                df_ticks = pd.DataFrame(rows)
                required_cols = {"t", "x", "y", "z", "vz", "inside_thermal", "thermal_id"}
                if not required_cols.issubset(set(df_ticks.columns)):
                    print(f"[thermals] {uid}: missing columns for thermal map; have={list(df_ticks.columns)}")
                else:
                    # Normalize IDs and filter only inside-thermal samples with a valid thermal_id
                    df_ticks = df_ticks.copy()
                    df_ticks["thermal_id"] = df_ticks["thermal_id"].astype(str).str.strip()
                    mask_inside = df_ticks["inside_thermal"].astype(bool)
                    mask_tid = df_ticks["thermal_id"].notna() & (df_ticks["thermal_id"] != "")
                    df_th = df_ticks[mask_inside & mask_tid].copy()
                    if df_th.empty:
                        # Display-friendly name reused from above if available
                        disp_uid2 = str(uid)
                        su2 = disp_uid2.upper()
                        if su2.startswith("EAGLE"):
                            parts = disp_uid2.split("_")
                            last = parts[-1] if parts else disp_uid2
                            disp_uid2 = f"UAV_{last}" if last.isdigit() else disp_uid2.replace("EAGLE", "UAV")
                        elif not su2.startswith("UAV_"):
                            disp_uid2 = f"UAV_{disp_uid2}"
                        print(f"[thermals][{disp_uid2}] no inside-thermal samples; skipping maps.")
                    else:
                        # Ensure sorted by time within each thermal
                        df_th.sort_values(by="t", inplace=True)

                        # Prepare output folder
                        # Reuse display-friendly ID if computed above; otherwise build now
                        disp_uid2 = 'UAV_' + str(uid) if not str(uid).upper().startswith(('UAV_', 'EAGLE')) else str(uid)
                        if disp_uid2.upper().startswith("EAGLE"):
                            parts = disp_uid2.split("_")
                            last = parts[-1] if parts else disp_uid2
                            disp_uid2 = f"UAV_{last}" if last.isdigit() else disp_uid2.replace("EAGLE", "UAV")
                        therm_dir = os.path.join(self.run_dir, 'plots', disp_uid2, 'thermals')
                        os.makedirs(therm_dir, exist_ok=True)

                        # Compute per-thermal statistics
                        stats_rows = []
                        total_duration = 0.0
                        dz_vals = []
                        groups = list(df_th.groupby("thermal_id"))
                        n_groups = len(groups)

                        plt.style.use('classic')
                        fig_th, ax_th = plt.subplots(figsize=(8, 7), dpi=300)
                        cmap = plt.cm.get_cmap('tab20', max(n_groups, 1))

                        for idx_g, (tid, g) in enumerate(groups):
                            t0 = float(g['t'].iloc[0]); t1 = float(g['t'].iloc[-1])
                            duration = max(0.0, t1 - t0)
                            samples = int(len(g))
                            z0 = float(g['z'].iloc[0]); z1 = float(g['z'].iloc[-1])
                            dz = z1 - z0
                            vz_pos = g['vz'][g['vz'] > 0]
                            mean_vz = float(vz_pos.mean()) if not vz_pos.empty else 0.0
                            max_vz = float(g['vz'].max()) if samples > 0 else 0.0
                            dx = float(g['x'].iloc[-1]) - float(g['x'].iloc[0])
                            dy = float(g['y'].iloc[-1]) - float(g['y'].iloc[0])
                            drift = float(math.hypot(dx, dy))
                            cx = float(g['x'].mean()); cy = float(g['y'].mean())

                            stats_rows.append({
                                'uav_id': disp_uid2,
                                'thermal_id': tid,
                                'start_time': t0,
                                'end_time': t1,
                                'duration_s': duration,
                                'samples': samples,
                                'altitude_gain_m': dz,
                                'mean_climb_mps': mean_vz,
                                'max_climb_mps': max_vz,
                                'drift_distance_m': drift,
                                'centroid_x': cx,
                                'centroid_y': cy,
                            })
                            total_duration += duration
                            dz_vals.append(dz)

                            col = cmap(idx_g)
                            # Path + points for overall map
                            ax_th.plot(g['x'].values, g['y'].values, '-', lw=0.8, color=col)
                            ax_th.scatter(g['x'].values, g['y'].values, s=10, c=[col],
                                          label=f"{tid}: dur={duration:.0f}s, dZ={dz:.1f} m, max_vz={max_vz:.2f} m/s")

                            # Individual thermal figure
                            fig_i, ax_i = plt.subplots(figsize=(7, 6), dpi=300)
                            ax_i.plot(g['x'].values, g['y'].values, '-', lw=1.0, color=col)
                            ax_i.scatter(g['x'].values, g['y'].values, s=12, c=[col])
                            ax_i.set_title(f"{disp_uid2} • Thermal {tid}")
                            ax_i.set_xlabel("X Coordinate (m)")
                            ax_i.set_ylabel("Y Coordinate (m)")
                            ax_i.grid(True)
                            ax_i.set_aspect('equal', adjustable='box')
                            fig_i.tight_layout()
                            out_i = os.path.join(therm_dir, f"{disp_uid2}_thermal_{tid}.png")
                            fig_i.savefig(out_i, dpi=300, bbox_inches='tight')
                            plt.close(fig_i)

                            # Individual 3D plot for this thermal
                            try:
                                fig3 = plt.figure(figsize=(7, 6), dpi=300)
                                ax3 = fig3.add_subplot(111, projection='3d')
                                ax3.plot(g['x'].values, g['y'].values, g['z'].values, color=col, linewidth=1.2)
                                # Short title using UAV number
                                uav_title = str(disp_uid2)
                                parts = uav_title.split('_')
                                if len(parts) > 1 and parts[-1].isdigit():
                                    uav_title = f"UAV {parts[-1]}"
                                ax3.set_title(f"{uav_title} {tid}")
                                ax3.set_xlabel("X (m)")
                                ax3.set_ylabel("Y (m)")
                                ax3.set_zlabel("Z (m)")
                                ax3.grid(True)
                                ax3.legend([f"dur={duration:.0f}s, dZ={dz:.1f} m"], loc='best')
                                out_3d = os.path.join(therm_dir, f"{disp_uid2}_thermal_{tid}_3d.png")
                                fig3.tight_layout()
                                fig3.savefig(out_3d, dpi=300, bbox_inches='tight')
                                plt.close(fig3)
                            except Exception:
                                pass

                            # Individual 3D isometric plot (equal aspect + fixed view)
                            try:
                                fig_iso = plt.figure(figsize=(7, 6), dpi=300)
                                ax_iso = fig_iso.add_subplot(111, projection='3d')
                                ax_iso.plot(g['x'].values, g['y'].values, g['z'].values, color=col, linewidth=1.2)
                                # Equal aspect based on data extents
                                xvals = np.asarray(g['x'].values, dtype=float)
                                yvals = np.asarray(g['y'].values, dtype=float)
                                zvals = np.asarray(g['z'].values, dtype=float)
                                xmin, xmax = float(np.min(xvals)), float(np.max(xvals))
                                ymin, ymax = float(np.min(yvals)), float(np.max(yvals))
                                zmin, zmax = float(np.min(zvals)), float(np.max(zvals))
                                xmid = 0.5*(xmin+xmax); ymid = 0.5*(ymin+ymax); zmid = 0.5*(zmin+zmax)
                                xr = max(1e-6, (xmax - xmin))
                                yr = max(1e-6, (ymax - ymin))
                                zr = max(1e-6, (zmax - zmin))
                                maxr = max(xr, yr, zr)
                                ax_iso.set_xlim(xmid - 0.5*maxr, xmid + 0.5*maxr)
                                ax_iso.set_ylim(ymid - 0.5*maxr, ymid + 0.5*maxr)
                                ax_iso.set_zlim(zmid - 0.5*maxr, zmid + 0.5*maxr)
                                try:
                                    ax_iso.set_box_aspect((1, 1, 1))
                                except Exception:
                                    pass
                                ax_iso.view_init(elev=30, azim=45)
                                # Short title
                                uav_title = str(disp_uid2)
                                parts = uav_title.split('_')
                                if len(parts) > 1 and parts[-1].isdigit():
                                    uav_title = f"UAV {parts[-1]}"
                                ax_iso.set_title(f"{uav_title} {tid} 3D")
                                ax_iso.set_xlabel("X (m)")
                                ax_iso.set_ylabel("Y (m)")
                                ax_iso.set_zlabel("Z (m)")
                                ax_iso.legend([f"dur={duration:.0f}s, dZ={dz:.1f} m"], loc='best')
                                out_iso = os.path.join(therm_dir, f"{disp_uid2}_thermal_{tid}_3d_iso.png")
                                fig_iso.tight_layout()
                                fig_iso.savefig(out_iso, dpi=300, bbox_inches='tight')
                                plt.close(fig_iso)
                            except Exception:
                                pass

                        # Finish and save overall figure
                        ax_th.set_title(f"{disp_uid2} • Thermal Usage Map")
                        ax_th.set_xlabel("X Coordinate (m)")
                        ax_th.set_ylabel("Y Coordinate (m)")
                        ax_th.grid(True)
                        ax_th.set_aspect('equal', adjustable='box')
                        ax_th.legend(loc='best', fontsize=8, frameon=True)
                        fig_th.tight_layout()
                        out_all_png = os.path.join(therm_dir, f"{disp_uid2}_thermals.png")
                        out_all_pdf = os.path.join(therm_dir, f"{disp_uid2}_thermals.pdf")
                        fig_th.savefig(out_all_png, dpi=300, bbox_inches='tight')
                        fig_th.savefig(out_all_pdf, dpi=300, bbox_inches='tight')
                        plt.close(fig_th)

                        # Save stats CSV
                        pd.DataFrame(stats_rows).to_csv(os.path.join(therm_dir, f"{disp_uid2}_thermal_stats.csv"), index=False)

                        avg_dz = (sum(dz_vals) / len(dz_vals)) if dz_vals else 0.0
                        print(f"[thermals][{disp_uid2}] thermals={n_groups}, total_dur={total_duration:.1f}s, avg_dZ={avg_dz:.1f} m")

                        # Per-UAV durations bar chart (time in each thermal)
                        try:
                            if stats_rows:
                                df_stats = pd.DataFrame(stats_rows)
                                df_stats['duration_min'] = df_stats['duration_s'].astype(float) / 60.0
                                # Shorten thermal labels for readability
                                def _shorten(tlabel: str) -> str:
                                    s = str(tlabel)
                                    return s if len(s) <= 18 else s[:8] + '…' + s[-8:]
                                labels = [ _shorten(t) for t in df_stats['thermal_id'].tolist() ]
                                figd, axd = plt.subplots(figsize=(9, 4.8), dpi=300)
                                bars = axd.bar(labels, df_stats['duration_min'].values, color="#3182bd")
                                # Short title with UAV number; legend for explanation
                                uav_title = str(disp_uid2)
                                parts = uav_title.split('_')
                                if len(parts) > 1 and parts[-1].isdigit():
                                    uav_title = f"UAV {parts[-1]}"
                                axd.set_title(f"{uav_title} Thermal Durations")
                                axd.set_xlabel("Thermal")
                                axd.set_ylabel("Duration (min)")
                                axd.legend([bars], ["Time spent per thermal"], loc='best')
                                axd.grid(True, axis='y', linestyle=':', alpha=0.5)
                                plt.setp(axd.get_xticklabels(), rotation=45, ha='right')
                                figd.tight_layout()
                                figd.savefig(os.path.join(therm_dir, f"{disp_uid2}_thermal_durations.png"), dpi=300, bbox_inches='tight')
                                figd.savefig(os.path.join(therm_dir, f"{disp_uid2}_thermal_durations.pdf"), dpi=300, bbox_inches='tight')
                                plt.close(figd)
                        except Exception:
                            pass

                        # Combined 3D isometric of all thermals for this UAV
                        try:
                            if groups:
                                fig_all3d = plt.figure(figsize=(8, 6), dpi=300)
                                ax_all3d = fig_all3d.add_subplot(111, projection='3d')
                                legends = []
                                # Gather global extents
                                all_x = []; all_y = []; all_z = []
                                for idx_g, (tid, g) in enumerate(groups):
                                    col = cmap(idx_g)
                                    gx = np.asarray(g['x'].values, dtype=float)
                                    gy = np.asarray(g['y'].values, dtype=float)
                                    gz = np.asarray(g['z'].values, dtype=float)
                                    ax_all3d.plot(gx, gy, gz, color=col, linewidth=1.1)
                                    # For legend entry include duration in minutes
                                    t0 = float(g['t'].iloc[0]); t1 = float(g['t'].iloc[-1])
                                    legends.append(f"{tid} ({(t1-t0)/60.0:.1f} min)")
                                    all_x.append(gx); all_y.append(gy); all_z.append(gz)
                                if all_x:
                                    xcat = np.concatenate(all_x); ycat = np.concatenate(all_y); zcat = np.concatenate(all_z)
                                    xmin, xmax = float(np.min(xcat)), float(np.max(xcat))
                                    ymin, ymax = float(np.min(ycat)), float(np.max(ycat))
                                    zmin, zmax = float(np.min(zcat)), float(np.max(zcat))
                                    xmid = 0.5*(xmin+xmax); ymid = 0.5*(ymin+ymax); zmid = 0.5*(zmin+zmax)
                                    xr = max(1e-6, (xmax - xmin)); yr = max(1e-6, (ymax - ymin)); zr = max(1e-6, (zmax - zmin))
                                    maxr = max(xr, yr, zr)
                                    ax_all3d.set_xlim(xmid - 0.5*maxr, xmid + 0.5*maxr)
                                    ax_all3d.set_ylim(ymid - 0.5*maxr, ymid + 0.5*maxr)
                                    ax_all3d.set_zlim(zmid - 0.5*maxr, zmid + 0.5*maxr)
                                try:
                                    ax_all3d.set_box_aspect((1, 1, 1))
                                except Exception:
                                    pass
                                ax_all3d.view_init(elev=30, azim=45)
                                # Short title with UAV number
                                uav_title = str(disp_uid2)
                                parts = uav_title.split('_')
                                if len(parts) > 1 and parts[-1].isdigit():
                                    uav_title = f"UAV {parts[-1]}"
                                ax_all3d.set_title(f"{uav_title} Thermals 3D")
                                ax_all3d.set_xlabel("X (m)")
                                ax_all3d.set_ylabel("Y (m)")
                                ax_all3d.set_zlabel("Z (m)")
                                ax_all3d.legend(legends, loc='best', fontsize=8, frameon=True)
                                fig_all3d.tight_layout()
                                fig_all3d.savefig(os.path.join(therm_dir, f"{disp_uid2}_thermals_3d_iso.png"), dpi=300, bbox_inches='tight')
                                plt.close(fig_all3d)
                        except Exception:
                            pass
            except Exception as e:
                # Defensive: never block rest of export on thermal plotting errors
                try:
                    disp_for_err = disp_uid if 'disp_uid' in locals() else str(uid)
                except Exception:
                    disp_for_err = str(uid)
                print(f"[thermals] plotting failed for {disp_for_err}: {e}")

        # Comparative plots
        uids = sorted(self.uav_logs.keys())
        if not uids:
            return

        # Thermals exploited count and energy saved by UAV
        th_by_uid = defaultdict(list)
        for th in thermals:
            th_by_uid[th["uav_id"]].append(th)
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        counts = [len(th_by_uid[uid]) for uid in uids]
        ax3.bar(uids, counts, color="#f768a1")
        ax3.set_title("Thermals Exploited per UAV")
        ax3.set_xlabel("UAV")
        ax3.set_ylabel("count")
        fig3.tight_layout()
        fig3.savefig(os.path.join(self.run_dir, "thermals_exploited_by_uav.png"), dpi=150)
        plt.close(fig3)

        fig4, ax4 = plt.subplots(figsize=(10, 5))
        esaved = [sum(float(x.get("energy_saved_J", 0.0)) for x in th_by_uid[uid]) for uid in uids]
        ax4.bar(uids, esaved, color="#c51b8a")
        ax4.set_title("Energy Saved (J) by UAV via Thermals")
        ax4.set_xlabel("UAV")
        ax4.set_ylabel("energy saved (J)")
        fig4.tight_layout()
        fig4.savefig(os.path.join(self.run_dir, "energy_saved_by_uav.png"), dpi=150)
        plt.close(fig4)

        # Time distribution across states per UAV
        # Build from transitions+ticks by summing dt by state
        time_by_uav_state = defaultdict(lambda: defaultdict(float))
        for r in ticks:
            time_by_uav_state[r["uav_id"]][r["state"]] += float(r["dt"])
        states = sorted({s for m in time_by_uav_state.values() for s in m.keys()})
        data = np.array([[time_by_uav_state[uid].get(s, 0.0) for s in states] for uid in uids])
        fig5, ax5 = plt.subplots(figsize=(11, 6))
        bottom = np.zeros(len(uids))
        colors = plt.cm.tab20.colors
        for i, s in enumerate(states):
            ax5.bar(uids, data[:, i], bottom=bottom, label=s, color=colors[i % len(colors)])
            bottom += data[:, i]
        ax5.set_title("Time Distribution Across Flight States")
        ax5.set_xlabel("UAV")
        ax5.set_ylabel("time (s)")
        ax5.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
        fig5.tight_layout()
        fig5.savefig(os.path.join(self.run_dir, "state_time_distribution.png"), dpi=150)
        plt.close(fig5)

        # ----- Events overview and per-UAV event plots/stats -----
        try:
            events_csv = os.path.join(self.run_dir, "event_detail.csv")
            if os.path.isfile(events_csv) and os.path.getsize(events_csv) > 0:
                df_ev = pd.read_csv(events_csv)
                if not df_ev.empty and "event_id" in df_ev.columns:
                    # Normalize priority to Title case
                    df_ev["priority_norm"] = df_ev.get("priority", "").astype(str).str.strip().str.title()

                    # Merge ground location (cx) from appearances where available
                    id_to_cx = {eid: vals[0] for eid, vals in ((k, (v.get("cx"), v.get("cy"))) for k, v in self._appearances.items()) if vals[0] is not None}
                    df_ev["cx"] = df_ev["event_id"].map(id_to_cx)

                    # Derive detection/investigation times if only latencies exist
                    if "detected_t" not in df_ev.columns and "lat_detect_s" in df_ev.columns:
                        df_ev["detected_t"] = df_ev.get("spawn_t", np.nan) + df_ev.get("lat_detect_s", np.nan)
                    if "investigated_t" not in df_ev.columns and "lat_investigate_s" in df_ev.columns:
                        df_ev["investigated_t"] = df_ev.get("spawn_t", np.nan) + df_ev.get("lat_investigate_s", np.nan)

                    # Masks
                    has_cx = df_ev["cx"].notna()
                    has_spawn = df_ev.get("spawn_t", np.nan).notna()
                    has_detect = df_ev.get("detected_t", np.nan).notna()
                    has_invest = df_ev.get("investigated_t", np.nan).notna()
                    is_high = df_ev["priority_norm"].str.lower().isin(["high", "critical", "hp"]) if "priority_norm" in df_ev.columns else pd.Series(False, index=df_ev.index)

                    # Styles
                    pri_styles = {
                        "Low":    ("#1f77b4", "o"),
                        "Medium": ("#ff7f0e", "^"),
                        "High":   ("#d62728", "s"),
                    }

                    # Global overview plot
                    ev_dir = os.path.join(self.run_dir, "plots", "events")
                    os.makedirs(ev_dir, exist_ok=True)
                    fig_ev, ax_ev = plt.subplots(figsize=(12, 6))
                    # For consistent legend, plot per priority
                    for pri, (color, marker) in pri_styles.items():
                        sub = df_ev[(df_ev["priority_norm"] == pri) & has_cx]
                        # Appearances (spawn)
                        if not sub.empty and "spawn_t" in sub.columns:
                            ss = sub[sub["spawn_t"].notna()]
                            if not ss.empty:
                                ax_ev.scatter(ss["cx"].values, ss["spawn_t"].values,
                                              s=28, c=color, marker=marker, alpha=0.45, label=f"{pri} spawn")
                        # Detections
                        if not sub.empty and "detected_t" in sub.columns:
                            dd = sub[sub["detected_t"].notna()]
                            if not dd.empty:
                                ax_ev.scatter(dd["cx"].values, dd["detected_t"].values,
                                              s=36, c=color, marker=marker, edgecolors="none", alpha=0.9,
                                              label=f"{pri} detected")

                    # Highlight investigated High-priority events
                    hh = df_ev[is_high & has_cx & has_invest]
                    if not hh.empty:
                        ax_ev.scatter(hh["cx"].values, hh["investigated_t"].values,
                                      s=70, facecolors="none", edgecolors="black", linewidths=1.2,
                                      marker="o", label="High investigated")

                    ax_ev.set_title("Events Across ROI: Appearance and Detection")
                    ax_ev.set_xlabel("Ground Location (x)")
                    ax_ev.set_ylabel("Time (s)")
                    ax_ev.grid(True, linestyle=":", alpha=0.5)
                    ax_ev.legend(loc="best", frameon=True)
                    fig_ev.tight_layout()
                    out_events_png = os.path.join(ev_dir, "events_overview.png")
                    fig_ev.savefig(out_events_png, dpi=300)
                    plt.close(fig_ev)
                    print(f"[events] saved: {out_events_png}")

                    # Global summary
                    total_high = int(is_high.sum())
                    high_detected = int((is_high & has_detect).sum())
                    high_investigated = int((is_high & has_invest).sum())
                    det_pct = (100.0 * high_detected / total_high) if total_high > 0 else 0.0
                    inv_pct = (100.0 * high_investigated / total_high) if total_high > 0 else 0.0
                    eff_pct = (100.0 * high_investigated / total_high) if total_high > 0 else 0.0
                    print("[events] High-priority summary:")
                    print(f"  total High: {total_high}")
                    print(f"  detected High: {high_detected} ({det_pct:.1f}%)")
                    print(f"  investigated High: {high_investigated} ({inv_pct:.1f}%)")
                    print(f"  efficiency (HP investigated / HP total): {eff_pct:.1f}%")

                    pd.DataFrame([{
                        "total_high": total_high,
                        "detected_high": high_detected,
                        "investigated_high": high_investigated,
                        "detected_pct": det_pct,
                        "investigated_pct": inv_pct,
                        "efficiency_pct": eff_pct,
                    }]).to_csv(os.path.join(ev_dir, "overall_events_summary.csv"), index=False)

                    # Per-UAV stats and plots
                    # helper to normalize UAV folder names
                    def _uav_folder_name(u: Any) -> str:
                        s = str(u)
                        su = s.upper()
                        if su.startswith("EAGLE"):
                            parts = s.split("_")
                            last = parts[-1] if parts else s
                            return f"UAV_{last}" if last.isdigit() else s.replace("EAGLE", "UAV")
                        if su.startswith("UAV_"):
                            return s
                        return f"UAV_{s}"

                    for uid in sorted(self.uav_logs.keys()):
                        disp_uid = _uav_folder_name(uid)
                        u_ev_dir = os.path.join(self.run_dir, "plots", disp_uid, "events")
                        os.makedirs(u_ev_dir, exist_ok=True)

                        by_det = (df_ev.get("detected_by", "").astype(str) == str(uid)) if "detected_by" in df_ev.columns else pd.Series(False, index=df_ev.index)
                        by_inv = (df_ev.get("investigated_by", "").astype(str) == str(uid)) if "investigated_by" in df_ev.columns else pd.Series(False, index=df_ev.index)

                        total_detected_u = int(by_det.sum()) if isinstance(by_det, pd.Series) else 0
                        high_detected_u = int((is_high & by_det).sum()) if isinstance(by_det, pd.Series) else 0
                        high_investigated_u = int((is_high & by_inv).sum()) if isinstance(by_inv, pd.Series) else 0
                        eff_u = (100.0 * high_investigated_u / high_detected_u) if high_detected_u > 0 else 0.0

                        print(f"[events][{disp_uid}] detected total: {total_detected_u}, HP detected: {high_detected_u}, HP investigated: {high_investigated_u}, efficiency: {eff_u:.1f}%")

                        pd.DataFrame([{
                            "uav_id": disp_uid,
                            "detected_total": total_detected_u,
                            "detected_high": high_detected_u,
                            "investigated_high": high_investigated_u,
                            "efficiency_pct": eff_u,
                        }]).to_csv(os.path.join(u_ev_dir, "events_summary.csv"), index=False)

                        # Per-UAV scatter for detected events by this UAV
                        if total_detected_u > 0:
                            subu = df_ev[by_det & has_cx].copy()
                            fig_u, ax_u = plt.subplots(figsize=(11, 5))
                            for pri, (color, marker) in pri_styles.items():
                                su = subu[subu["priority_norm"] == pri]
                                if not su.empty and "spawn_t" in su.columns:
                                    ss_u = su[su["spawn_t"].notna()]
                                    if not ss_u.empty:
                                        ax_u.scatter(ss_u["cx"].values, ss_u["spawn_t"].values,
                                                     s=26, c=color, marker=marker, alpha=0.4, label=f"{pri} spawn")
                                if not su.empty and "detected_t" in su.columns:
                                    dd_u = su[su["detected_t"].notna()]
                                    if not dd_u.empty:
                                        ax_u.scatter(dd_u["cx"].values, dd_u["detected_t"].values,
                                                     s=34, c=color, marker=marker, edgecolors="none", alpha=0.9, label=f"{pri} detected")

                            # Highlight High investigated by this UAV
                            hii = df_ev[is_high & by_inv & has_cx & has_invest]
                            if not hii.empty:
                                ax_u.scatter(hii["cx"].values, hii["investigated_t"].values,
                                             s=65, facecolors="none", edgecolors="black", linewidths=1.2,
                                             marker="o", label="High investigated")

                            ax_u.set_title(f"{disp_uid}: Events (Appearance & Detection)")
                            ax_u.set_xlabel("Ground Location (x)")
                            ax_u.set_ylabel("Time (s)")
                            ax_u.grid(True, linestyle=":", alpha=0.5)
                            ax_u.legend(loc="best", frameon=True)
                            fig_u.tight_layout()
                            out_u_png = os.path.join(u_ev_dir, "events_scatter.png")
                            fig_u.savefig(out_u_png, dpi=300)
                            plt.close(fig_u)
                            print(f"[events][{disp_uid}] saved: {out_u_png}")

            else:
                print("[events] event_detail.csv not found or empty; skipping event plots.")
        except Exception as e:
            print(f"[events] plotting failed: {e}")

        # ----- 3D flight paths (MATLAB-like classic style) -----
        try:
            # Build path to the run's flight_ticks.csv
            ticks_csv_path = os.path.join(self.run_dir, "flight_ticks.csv")
            if os.path.exists(ticks_csv_path):
                plt.style.use('classic')
                df = pd.read_csv(ticks_csv_path)
                required_cols = {"uav_id", "t", "x", "y", "z"}
                if required_cols.issubset(set(df.columns)) and not df.empty:
                    out_dir = os.path.join(self.run_dir, 'plots', 'uav_paths')
                    os.makedirs(out_dir, exist_ok=True)
                    saved_paths = []
                    unique_ids = sorted(df['uav_id'].dropna().unique().tolist())
                    for idx, uid in enumerate(unique_ids, start=1):
                        g = df[df['uav_id'] == uid].copy()
                        if g.empty:
                            continue
                        # Sort by time before plotting
                        g.sort_values(by='t', inplace=True)
                        fig = plt.figure(figsize=(8, 6))
                        ax = fig.add_subplot(111, projection='3d')
                        # Use default color cycle; a single line per UAV
                        ax.plot(g['x'].values, g['y'].values, g['z'].values, linewidth=1.5)
                        ax.set_title(f"UAV{idx} Flight Path")
                        ax.set_xlabel("X")
                        ax.set_ylabel("Y")
                        ax.set_zlabel("Z (Altitude)")
                        ax.grid(True)
                        out_path = os.path.join(out_dir, f"UAV{idx}_flight_path.png")
                        fig.savefig(out_path, dpi=300, bbox_inches='tight')
                        plt.close(fig)
                        saved_paths.append(out_path)
                    if saved_paths:
                        for p in saved_paths:
                            print(f"[plots] saved: {p}")
                else:
                    print("[plots] 3D paths skipped: flight_ticks.csv missing required columns or empty.")
            else:
                print("[plots] 3D paths skipped: flight_ticks.csv not found.")
        except Exception as e:
            print(f"[plots] 3D path plotting error: {e}")
