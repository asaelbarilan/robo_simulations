"""Local sensor boundary for the open directed-service facility.

Used by the experimental local_facility learner. Assumptions: omnidirectional ideal ranging,
readable station gauges, visually identifiable peers and service activity.
Known station coordinates and team identities are static priors. No cameras,
walls/occlusion, noisy detection or communication are modeled here.
Absent observations mean unknown, never refusal to help. Visible servicing
is an activity observation, not proof that resource transfer occurred.
"""
from dataclasses import dataclass
import math
import numpy as np

from .persistent_facility import SERVICE


@dataclass(frozen=True)
class PeerDetection:
    identity: int
    position: tuple[float, float, float]
    service_station: int | None


@dataclass(frozen=True)
class FacilityObservation:
    time: int
    observer: int
    own_position: tuple[float, float, float]
    own_phase: int
    own_load: float
    station_positions: tuple[tuple[float, float, float], ...]
    station_loads: tuple[float | None, ...]
    peers: tuple[PeerDetection | None, ...]


def observe(world, observer: int, radius: float = 5.0) -> FacilityObservation:
    """Read world state only inside the sensor; return immutable percepts.

Recipient attribution uses proximity to known static stations rather than the
agent's private command/recipient variable. Identity recognition is an explicit
ideal-sensor assumption that must be ablated in subsequent training.
"""
    if not math.isfinite(radius) or radius < 0:
        raise ValueError('radius must be finite and nonnegative')
    if not 0 <= observer < world.cfg.agents:
        raise ValueError('observer')
    origin = world.pos[observer]
    station_distance = np.linalg.norm(world.stations - origin, axis=1)
    loads = tuple(float(world.dirt[j]) if station_distance[j] <= radius else None
                  for j in range(world.cfg.agents))
    detections = []
    for j in range(world.cfg.agents):
        if j == observer or np.linalg.norm(world.pos[j] - origin) > radius:
            detections.append(None)
            continue
        station = None
        if world.phase[j] == SERVICE:
            # Both the peer and station must be visible for attribution.
            nearby = np.flatnonzero((np.linalg.norm(world.stations - world.pos[j], axis=1) < .35)
                                   & (station_distance <= radius))
            if len(nearby) == 1:
                station = int(nearby[0])
        detections.append(PeerDetection(j, tuple(float(x) for x in world.pos[j]), station))
    return FacilityObservation(int(world.time), observer, tuple(float(x) for x in origin),
                               int(world.phase[observer]), float(world.dirt[observer]),
                               tuple(tuple(float(x) for x in p) for p in world.stations),
                               loads, tuple(detections))


class ObservationMemory:
    """Last actually observed value plus timestamp; no inference or reward.

Memory is separate from current visibility. Missing observations do not refresh
the clock or erase past observations, and stale values expire when queried.
"""
    def __init__(self, agents: int):
        self.gauges = [None] * agents
        self.peers = [None] * agents
        self.time = -1
        self.observer = None

    def update(self, observation: FacilityObservation):
        if observation.time <= self.time:
            raise ValueError('observations must have increasing times')
        if self.observer is not None and observation.observer != self.observer:
            raise ValueError('memory belongs to one observer')
        if len(observation.peers) != len(self.peers) or len(observation.station_loads) != len(self.gauges):
            raise ValueError('population mismatch')
        self.time, self.observer = observation.time, observation.observer
        for target, values in [(self.gauges, observation.station_loads), (self.peers, observation.peers)]:
            for j, value in enumerate(values):
                if value is not None:
                    target[j] = (observation.time, value)

    def recall(self, kind: str, identity: int, now: int, max_age: int):
        """Return (age, percept), or None if never seen/expired."""
        if kind not in ('gauges', 'peers'):
            raise ValueError('kind')
        if max_age < 0 or now < self.time:
            raise ValueError('invalid age or time')
        values = self.gauges if kind == 'gauges' else self.peers
        if not 0 <= identity < len(values):
            raise ValueError('identity')
        item = values[identity]
        if item is None or now - item[0] > max_age:
            return None
        return now - item[0], item[1]
