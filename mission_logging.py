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
