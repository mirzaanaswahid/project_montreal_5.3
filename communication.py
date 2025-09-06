#!/usr/bin/env python3
"""
communication.py - Inter-agent messaging system for EAGLE
Handles all agent-to-agent communications with perfect delivery (no loss, no delay)
and deterministic ordering.
"""
import json
import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Set
from enum import Enum
import numpy as np


class MessageType(Enum):
    """EAGLE message types (TaskOffer pattern)"""
    # Event / task assignment (generic)
    HANDOVER_REQUEST = "HANDOVER_REQUEST"      # ask others to cover an event/task
    TASK_OFFER       = "TASK_OFFER"            # proposer offers a task to a peer/group
    TASK_ACCEPT      = "TASK_ACCEPT"           # recipient accepts offered task
    TASK_DECLINE     = "TASK_DECLINE"          # recipient declines offered task
    TASK_ASSIGN      = "TASK_ASSIGN"           # assign task to specific agent
    TASK_CLAIMED     = "TASK_CLAIMED"          # agent claims to handle a task
    TASK_CANCEL      = "TASK_CANCEL"           # cancel a task
    FALL_BACK_INVESTIGATING = "FALL_BACK_INVESTIGATING"  # initiator falls back to handle

    # Thermal-related
    THERMAL_DISCOVERED = "THERMAL_DISCOVERED"  # share a detected thermal (data-only)
    THERMAL_OFFER      = "THERMAL_OFFER"       # offer thermal exploitation to peers
    THERMAL_ACCEPT     = "THERMAL_ACCEPT"      # accept thermal offer
    THERMAL_DECLINE    = "THERMAL_DECLINE"     # decline thermal offer

    # Patrol Coordination
    PATROL_HANDOVER_REQUEST = "PATROL_HANDOVER_REQUEST"
    PATROL_RESUME_NOTICE   = "PATROL_RESUME_NOTICE"

    # Safety
    COLLISION_ALERT = "COLLISION_ALERT"

    # State sharing
    AGENT_STATE = "AGENT_STATE"
    HEARTBEAT   = "HEARTBEAT"


@dataclass
class Message:
    """Standard message format for EAGLE communications"""
    msg_id: str
    msg_type: MessageType
    sender_id: str
    timestamp: float
    data: Dict[str, Any]
    ttl: float = 30.0  # seconds
    recipients: Optional[Set[str]] = None  # None = broadcast
    priority: int = 0  # 0=normal, 1=high, 2=critical

    def to_dict(self) -> dict:
        return {
            "msg_id": self.msg_id,
            "msg_type": self.msg_type.value,
            "sender_id": self.sender_id,
            "timestamp": self.timestamp,
            "data": self.data,
            "ttl": self.ttl,
            "recipients": list(self.recipients) if self.recipients else None,
            "priority": self.priority
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'Message':
        return cls(
            msg_id=d["msg_id"],
            msg_type=MessageType(d["msg_type"]),
            sender_id=d["sender_id"],
            timestamp=d["timestamp"],
            data=d["data"],
            ttl=d.get("ttl", 30.0),
            recipients=set(d["recipients"]) if d.get("recipients") else None,
            priority=d.get("priority", 0)
        )


class MessageFactory:
    """Factory class for creating typed messages (TaskOffer pattern)"""

    # ---------------------- Generic task flows ----------------------

    @staticmethod
    def create_handover_request(sender_id: str, event_id: str, event_position: List[float],
                                event_type: str, priority_score: float, reason: str,
                                timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.HANDOVER_REQUEST,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "event_id": event_id,
                "event_position": event_position,
                "event_type": event_type,
                "priority": priority_score,
                "reason": reason,
                "timestamp": timestamp
            },
            priority=1
        )

    @staticmethod
    def create_task_offer(sender_id: str, task_id: str, task_type: str,
                          offer_to: Optional[Set[str]],
                          cost_estimate_J: Optional[float],
                          window_start: float, window_end: float,
                          tier_hint: Optional[str], timestamp: float) -> Message:
        """
        Generic task offer (e.g., EVENT investigation). Broadcast if offer_to=None.
        """
        return Message(
            msg_id="",
            msg_type=MessageType.TASK_OFFER,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "task_id": task_id,
                "task_type": task_type,          # e.g., "EVENT"
                "offered_by": sender_id,
                "cost_estimate_J": cost_estimate_J,   # optional
                "window": [window_start, window_end], # acceptance validity window
                "tier_hint": tier_hint,               # optional: expected tier
                "timestamp": timestamp
            },
            recipients=offer_to,
            priority=1
        )

    @staticmethod
    def create_task_accept(sender_id: str, task_id: str, task_type: str,
                           timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.TASK_ACCEPT,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "task_id": task_id,
                "task_type": task_type,
                "accepted_by": sender_id,
                "timestamp": timestamp
            },
            priority=1
        )

    @staticmethod
    def create_task_decline(sender_id: str, task_id: str, task_type: str,
                            reason: str, timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.TASK_DECLINE,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "task_id": task_id,
                "task_type": task_type,
                "declined_by": sender_id,
                "reason": reason,
                "timestamp": timestamp
            }
        )

    @staticmethod
    def create_task_assign(sender_id: str, task_id: str, task_type: str,
                           timestamp: float, *, recipients: Optional[Set[str]] = None,
                           payload: Optional[Dict[str, Any]] = None,
                           priority: int = 1) -> Message:
        """Used to assign patrol coverage to a chosen agent (handover)."""
        return Message(
            msg_id="",
            msg_type=MessageType.TASK_ASSIGN,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "task_id": task_id,
                "task_type": task_type,
                "assigned_by": sender_id,
                "timestamp": timestamp,
                **(payload or {})
            },
            recipients=recipients,
            priority=priority
        )

    @staticmethod
    def create_fall_back_investigating(sender_id: str, event_id: str, position: List[float],
                                       reason: str, timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.FALL_BACK_INVESTIGATING,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "event_id": event_id,
                "position": position,
                "reason": reason,
                "timestamp": timestamp
            },
            priority=2
        )

    # ---------------------- Thermal flows ----------------------

    @staticmethod
    def create_thermal_discovered(sender_id: str, thermal_id: str, position: List[float],
                                  strength: float, radius: float,
                                  top_height: Optional[float] = None,
                                  base_height: Optional[float] = None,
                                  spawn_time: Optional[float] = None,
                                  end_time: Optional[float] = None,
                                  timestamp: float = 0.0) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.THERMAL_DISCOVERED,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "thermal_id": thermal_id,
                "position": position,
                "strength": strength,
                "radius": radius,
                "top_height": top_height,
                "base_height": base_height,
                "spawn_time": spawn_time,
                "end_time": end_time,
                "discoverer_id": sender_id,
                "timestamp": timestamp
            }
        )

    @staticmethod
    def create_thermal_offer(sender_id: str, thermal_id: str, offer_to: Optional[Set[str]],
                             benefit_score_J: Optional[float],
                             window_start: float, window_end: float,
                             tier_hint: Optional[str], timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.THERMAL_OFFER,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "thermal_id": thermal_id,
                "offered_by": sender_id,
                "benefit_score_J": benefit_score_J,    # optional
                "window": [window_start, window_end],
                "tier_hint": tier_hint,
                "timestamp": timestamp
            },
            recipients=offer_to,
            priority=1
        )

    @staticmethod
    def create_thermal_accept(sender_id: str, thermal_id: str, timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.THERMAL_ACCEPT,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "thermal_id": thermal_id,
                "accepted_by": sender_id,
                "timestamp": timestamp
            },
            priority=1
        )

    @staticmethod
    def create_thermal_decline(sender_id: str, thermal_id: str, reason: str,
                               timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.THERMAL_DECLINE,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "thermal_id": thermal_id,
                "declined_by": sender_id,
                "reason": reason,
                "timestamp": timestamp
            }
        )

    # ---------------------- Patrol / Safety / State ----------------------

    @staticmethod
    def create_patrol_handover_request(sender_id: str, patrol_area_id: str,
                                       current_waypoints: List[List[float]], reason: str,
                                       task_position: List[float], timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.PATROL_HANDOVER_REQUEST,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "requesting_agent_id": sender_id,
                "patrol_area_id": patrol_area_id,
                "current_waypoints": current_waypoints,
                "reason": reason,
                "task_position": task_position,
                "timestamp": timestamp
            }
        )

    @staticmethod
    def create_patrol_resume_notice(sender_id: str, patrol_area_id: str,
                                    current_position: List[float], timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.PATROL_RESUME_NOTICE,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "agent_id": sender_id,
                "patrol_area_id": patrol_area_id,
                "current_position": current_position,
                "timestamp": timestamp
            }
        )

    @staticmethod
    def create_collision_alert(sender_id: str, target_agent_id: str, alerting_position: List[float],
                               distance: float, failure_type: str, timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.COLLISION_ALERT,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "alerting_agent_id": sender_id,
                "target_agent_id": target_agent_id,
                "alerting_position": alerting_position,
                "distance": distance,
                "severity": "critical",
                "failure_type": failure_type,
                "timestamp": timestamp
            },
            recipients={target_agent_id} if target_agent_id != "broadcast" else None,
            priority=2
        )

    @staticmethod
    def create_agent_state(sender_id: str, position: List[float], velocity: List[float],
                           battery_level: float, current_task: str, task_id: str,
                           state: str, health_status: str, tier_status: str,
                           timestamp: float,
                           FEnergy_J: Optional[float] = None,
                           J_value: Optional[float] = None) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.AGENT_STATE,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "agent_id": sender_id,
                "position": position,
                "velocity": velocity,
                "battery_level": battery_level,
                "current_task": current_task,
                "task_id": task_id,
                "state": state,
                "health_status": health_status,
                "tier_status": tier_status,
                "FEnergy_J": FEnergy_J,
                "J_value": J_value,
                "timestamp": timestamp
            }
        )

    @staticmethod
    def create_heartbeat(sender_id: str, position: List[float], battery_level: float,
                         operational: bool, timestamp: float) -> Message:
        return Message(
            msg_id="",
            msg_type=MessageType.HEARTBEAT,
            sender_id=sender_id,
            timestamp=timestamp,
            data={
                "agent_id": sender_id,
                "position": position,
                "battery_level": battery_level,
                "operational": operational,
                "timestamp": timestamp
            }
        )


class CommunicationNetwork:
    """
    Perfect UAV communication network with:
    - No packet loss (100% delivery)
    - Range-based connectivity
    - Zero delay
    - Deterministic ordering: priority desc, then timestamp, then sender_id
    - Message history for debugging
    """

    def __init__(self,
                 comm_range: float = 5000.0,  # meters
                 base_delay: float = 0.0,     # zero delay for perfect comm
                 enable_logging: bool = True):

        self.comm_range = comm_range
        self.base_delay = base_delay

        self.inbox: Dict[str, deque] = defaultdict(deque)
        self.outbox: Dict[str, List[Message]] = defaultdict(list)

        self.agent_positions: Dict[str, np.ndarray] = {}

        self.message_history: List[Message] = []
        self.message_counter = 0

        self.factory = MessageFactory()

        self.stats = {
            "posted": 0,
            "delivered": 0,
            "out_of_range": 0,
            "expired": 0
        }

        self.sim_time: float = 0.0

        if enable_logging:
            self.logger = logging.getLogger("EAGLE_Comms")
            self.logger.setLevel(logging.INFO)
            if not self.logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                ))
                self.logger.addHandler(handler)
        else:
            self.logger = None

    def register_agent(self, agent_id: str, position: np.ndarray):
        self.agent_positions[agent_id] = position.copy()
        if agent_id not in self.inbox:
            self.inbox[agent_id] = deque()
        self._log(f"Agent {agent_id} registered at position {position}")

    def update_agent_position(self, agent_id: str, position: np.ndarray):
        if agent_id in self.agent_positions:
            self.agent_positions[agent_id] = position.copy()

    def set_sim_time(self, t: float) -> None:
        self.sim_time = float(t)

    def _next_msg_id(self, sender_id: str) -> str:
        self.message_counter += 1
        return f"{sender_id}_{self.message_counter:06d}"

    def send_message(self, msg: Message):
        msg.msg_id = self._next_msg_id(msg.sender_id)
        msg.timestamp = self.sim_time
        self.message_history.append(msg)
        self.outbox[msg.sender_id].append(msg)
        self.stats["posted"] += 1
        self._log(f"Message queued: {msg.msg_type.value} from {msg.sender_id} (priority={msg.priority})")

    def broadcast(self, sender_id: str, msg_type: MessageType, data: Dict[str, Any], priority: int = 0):
        msg = Message(
            msg_id="",
            msg_type=msg_type,
            sender_id=sender_id,
            timestamp=self.sim_time,
            data=data,
            recipients=None,
            priority=priority
        )
        self.send_message(msg)

    def send_to(self, sender_id: str, recipient_id: str, msg_type: MessageType,
                data: Dict[str, Any], priority: int = 0):
        msg = Message(
            msg_id="",
            msg_type=msg_type,
            sender_id=sender_id,
            timestamp=self.sim_time,
            data=data,
            recipients={recipient_id},
            priority=priority
        )
        self.send_message(msg)

    def process_communications(self, current_time: float):
        """
        Process all pending communications with perfect delivery.
        Zero delay. Deterministic ordering by priority, timestamp, sender_id.
        """
        self.sim_time = current_time

        # Flatten all pending messages, sort deterministically
        pending: List[Message] = []
        for sender_id, messages in self.outbox.items():
            if sender_id not in self.agent_positions:
                continue
            pending.extend(messages)

        # priority desc, timestamp asc, sender_id asc, msg_id asc for stability
        pending.sort(key=lambda m: (-m.priority, m.timestamp, m.sender_id, m.msg_id))

        for msg in pending:
            # TTL check against current_time (sim clock)
            if current_time - msg.timestamp > msg.ttl:
                self.stats["expired"] += 1
                self._log(f"Message expired: {msg.msg_id}")
                continue

            sender_id = msg.sender_id
            sender_pos = self.agent_positions.get(sender_id, None)
            if sender_pos is None:
                continue

            # Determine recipients
            if msg.recipients:
                recipients = msg.recipients
            else:
                recipients = set(self.agent_positions.keys()) - {sender_id}

            for recipient_id in recipients:
                rpos = self.agent_positions.get(recipient_id, None)
                if rpos is None:
                    continue

                # Range-based connectivity remains
                # distance = float(np.linalg.norm(sender_pos - rpos))
                # if distance > self.comm_range:
                #     self.stats["out_of_range"] += 1
                #     self._log(f"Out of range: {sender_id} -> {recipient_id} ({distance:.0f}m)")
                #     continue

                # Zero delay: deliver at message timestamp (or current_time)
                delivery_time = msg.timestamp + self.base_delay  # base_delay==0.0
                self.inbox[recipient_id].append((delivery_time, msg))
                self._log(f"Message scheduled: {msg.msg_type.value} to {recipient_id} at t={delivery_time:.3f}")

        self.outbox.clear()

    def get_messages(self, agent_id: str, current_time: float) -> List[Message]:
        """Return all messages that have arrived for an agent, deterministically ordered."""
        if agent_id not in self.inbox:
            return []

        delivered: List[Message] = []
        remaining = deque()

        while self.inbox[agent_id]:
            delivery_time, msg = self.inbox[agent_id].popleft()
            # TTL check at receipt time
            if current_time - msg.timestamp > msg.ttl:
                self.stats["expired"] += 1
                continue
            if delivery_time <= current_time:
                delivered.append(msg)
                self.stats["delivered"] += 1
            else:
                remaining.append((delivery_time, msg))

        self.inbox[agent_id] = remaining

        # Deterministic order: priority desc, timestamp asc, sender_id asc, msg_id asc
        delivered.sort(key=lambda m: (-m.priority, m.timestamp, m.sender_id, m.msg_id))
        return delivered

    def get_messages_by_type(self, agent_id: str, msg_type: MessageType,
                             current_time: float) -> List[Message]:
        return [m for m in self.get_messages(agent_id, current_time) if m.msg_type == msg_type]

    def check_connectivity(self, agent1_id: str, agent2_id: str) -> bool:
        if agent1_id not in self.agent_positions or agent2_id not in self.agent_positions:
            return False
        d = float(np.linalg.norm(self.agent_positions[agent1_id] - self.agent_positions[agent2_id]))
        return d <= self.comm_range

    def get_neighbors(self, agent_id: str, max_range: Optional[float] = None) -> List[str]:
        if agent_id not in self.agent_positions:
            return []
        if max_range is None:
            max_range = self.comm_range
        pos = self.agent_positions[agent_id]
        return [oid for oid, opos in self.agent_positions.items()
                if oid != agent_id and float(np.linalg.norm(pos - opos)) <= max_range]

    def get_network_stats(self) -> Dict[str, Any]:
        total_sent = len(self.message_history)
        total_pending = sum(len(inbox) for inbox in self.inbox.values())

        from collections import defaultdict as _dd
        msg_type_counts = _dd(int)
        for msg in self.message_history:
            msg_type_counts[msg.msg_type.value] += 1

        delivery_rate = 0.0
        if self.stats["posted"] > 0:
            successful = self.stats["delivered"]
            attempted = self.stats["posted"] - self.stats["expired"]
            if attempted > 0:
                delivery_rate = (successful / attempted) * 100

        stats = dict(self.stats)
        stats.update({
            "total_messages_sent": total_sent,
            "messages_pending_delivery": total_pending,
            "message_types": dict(msg_type_counts),
            "agents_connected": len(self.agent_positions),
            "delivery_rate": f"{delivery_rate:.1f}%"
        })
        return stats

    def save_message_log(self, filename: str = "eagle_comms.json"):
        def convert_numpy_to_list(obj):
            """Recursively convert numpy arrays to lists for JSON serialization."""
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_to_list(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_to_list(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(convert_numpy_to_list(item) for item in obj)
            elif hasattr(obj, '__dict__'):
                # Handle objects with attributes
                return convert_numpy_to_list(obj.__dict__)
            else:
                return obj

        log_data = {
            "stats": convert_numpy_to_list(self.get_network_stats()),
            "messages": [convert_numpy_to_list(msg.to_dict()) for msg in self.message_history[-1000:]]
        }
        with open(filename, 'w') as f:
            json.dump(log_data, f, indent=2)
        self._log(f"Saved message log to {filename}")

    def clear_expired_messages(self, current_time: float):
        for agent_id in self.inbox:
            remaining = deque()
            while self.inbox[agent_id]:
                delivery_time, msg = self.inbox[agent_id].popleft()
                if current_time - msg.timestamp <= msg.ttl:
                    remaining.append((delivery_time, msg))
                else:
                    self.stats["expired"] += 1
            self.inbox[agent_id] = remaining

    def _log(self, message: str):
        if self.logger:
            self.logger.info(message)


# Example usage and testing
if __name__ == "__main__":
    network = CommunicationNetwork(
        comm_range=5000.0,
        base_delay=0.0,  # zero delay
        enable_logging=True
    )

    network.register_agent("UAV1", np.array([0, 0, 400]))
    network.register_agent("UAV2", np.array([1000, 1000, 400]))
    network.register_agent("UAV3", np.array([2000, 2000, 400]))
    network.register_agent("UAV4", np.array([3000, 3000, 400]))

    t0 = 0.0
    network.set_sim_time(t0)

    mf = network.factory

    # queue test messages (TaskOffer style)
    network.send_message(mf.create_handover_request("UAV1", "evt_001", [500, 500], "anomaly", 0.9, "low_battery", t0))
    network.send_message(mf.create_task_offer("UAV1", "evt_001", "EVENT", offer_to=None,
                                              cost_estimate_J=12000.0, window_start=t0, window_end=t0+20.0,
                                              tier_hint="HEALTHY_NOMAD", timestamp=t0))
    network.send_message(mf.create_thermal_discovered("UAV2", "th_100_200", [100, 200], 3.5, 100,
                                                      top_height=900.0, base_height=200.0,
                                                      spawn_time=t0, end_time=t0+300.0, timestamp=t0))
    network.send_message(mf.create_thermal_offer("UAV2", "th_100_200", offer_to=None,
                                                 benefit_score_J=2500.0, window_start=t0, window_end=t0+5.0,
                                                 tier_hint="LOW_BATTERY", timestamp=t0))
    network.send_message(mf.create_agent_state("UAV3", [2000, 2000, 400], [10, 5, 0], 75.0,
                                               "patrolling", "", "NOMINAL", "HEALTHY", "HEALTHY_NOMAD", t0))
    network.send_message(mf.create_collision_alert("UAV1", "UAV2", [500, 500, 400], 150.0, "sensor_failure", t0))

    network.process_communications(t0)

    t1 = 0.0  # zero-delay system
    network.set_sim_time(t1)

    print("\n" + "="*60)
    print("EAGLE Communication Network Test - Perfect Communication (TaskOffer)")
    print("="*60)

    for agent_id in ["UAV1", "UAV2", "UAV3", "UAV4"]:
        messages = network.get_messages(agent_id, t1)
        if messages:
            print(f"\n{agent_id} received {len(messages)} messages:")
            for msg in messages:
                print(f"  - {msg.msg_type.value} from {msg.sender_id} (priority={msg.priority})")

    print("\n" + "-"*60)
    print("Network Statistics:")
    print("-"*60)
    stats = network.get_network_stats()
    for key, value in stats.items():
        if key != "message_types":
            print(f"  {key}: {value}")

    print("\n  Message type breakdown:")
    for msg_type, count in stats["message_types"].items():
        print(f"    {msg_type}: {count}")

    print("\n" + "-"*60)
    print("Connectivity Test:")
    print("-"*60)
    for agent_id in ["UAV1", "UAV2", "UAV3", "UAV4"]:
        neighbors = network.get_neighbors(agent_id)
        print(f"  {agent_id} neighbors: {neighbors}")

    network.save_message_log("test_eagle_comms_taskoffer.json")
    print("\n✓ Message log saved to test_eagle_comms_taskoffer.json")
