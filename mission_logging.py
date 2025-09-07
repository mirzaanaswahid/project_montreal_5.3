# mission_logging.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Iterable
from collections import defaultdict, Counter
import csv, os, datetime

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
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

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
             current_event_id: Optional[str]):
        self.ticks.append({
            "t": float(t), "dt": float(dt), "uav_id": self.uav_id,
            "state": state, "x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]),
            "V_h": float(V_h), "vz": float(vz), "psi": float(psi),
            "battery_pct": float(battery_pct), "P_elec": float(P_elec),
            "cmotor_J": float(cmotor_J), "egain_J": float(egain_J),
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
        self.run_dir = ts_run_folder(base_dir, run_name)
        self.uav_logs: Dict[str, FlightLogger] = {}
        # authoritative list of appearances (so we count events even if undetected)
        self._appearances: Dict[str, Dict[str, Any]] = {}

    # attach loggers (one per agent)
    def add_uav_logger(self, logger: FlightLogger):
        self.uav_logs[logger.uav_id] = logger

    # tell the aggregator an event appeared (call from sim/world)
    def register_event_appearance(self, event_id: str, spawn_t: float,
                                  priority: str, region_id: str, in_aoi: bool):
        rec = self._appearances.setdefault(event_id, {
            "event_id": event_id, "spawn_t": float(spawn_t),
            "priority": priority, "region_id": region_id, "in_aoi": bool(in_aoi)
        })
        rec["spawn_t"] = min(float(spawn_t), rec["spawn_t"])
        if not rec.get("priority"): rec["priority"] = priority
        if rec.get("region_id", "") == "": rec["region_id"] = region_id
        rec["in_aoi"] = bool(in_aoi)

        # also mirror into every UAV logger so exports are self-contained
        for lg in self.uav_logs.values():
            lg.event_spawned(event_id, spawn_t, priority, region_id, in_aoi)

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

        # write raw CSVs (single run folder)
        _write_csv(os.path.join(self.run_dir, "flight_ticks.csv"), ticks)
        _write_csv(os.path.join(self.run_dir, "state_transitions.csv"), transitions)
        _write_csv(os.path.join(self.run_dir, "thermal_sessions.csv"), thermals)
        _write_csv(os.path.join(self.run_dir, "event_detail.csv"), list(events.values()))
        _write_csv(os.path.join(self.run_dir, "comms.csv"), comms)
        # NEW: detections CSV
        _write_csv(os.path.join(self.run_dir, "thermal_detections.csv"), th_dets)

        # per-UAV slices (optional but handy)
        by_uav_dir = os.path.join(self.run_dir, "by_uav")
        for uid in self.uav_logs:
            _write_csv(os.path.join(by_uav_dir, f"{uid}_flight_ticks.csv"),
                       [r for r in ticks if r["uav_id"] == uid])
            _write_csv(os.path.join(by_uav_dir, f"{uid}_thermal_sessions.csv"),
                       [r for r in thermals if r["uav_id"] == uid])
            _write_csv(os.path.join(by_uav_dir, f"{uid}_state_transitions.csv"),
                       [r for r in transitions if r["uav_id"] == uid])
            _write_csv(os.path.join(by_uav_dir, f"{uid}_comms.csv"),
                       [r for r in comms if r["uav_id"] == uid])
            # NEW:
            _write_csv(os.path.join(by_uav_dir, f"{uid}_thermal_detections.csv"),
                       [r for r in th_dets if r["uav_id"] == uid])

        # summaries / metrics
        self._export_metrics(ticks, transitions, thermals, events)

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
