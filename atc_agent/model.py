"""Aircraft state and trajectory model.  SIMULATION ONLY: flat local plane in nautical miles, instantaneous turns,
constant speed and vertical rate between maneuvers. Heading is degrees clockwise from north."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

LATERAL_NM = 5.0          # en-route lateral separation minimum (illustrative; real values depend on airspace and rules)
VERTICAL_FT = 1000.0
CLIMB_FPM = 1500.0


@dataclass(frozen=True)
class Aircraft:
    id: str
    x: float              # NM east
    y: float              # NM north
    alt: float            # ft
    speed: float          # knots
    heading: float        # degrees
    vrate: float = 0.0    # ft/min


@dataclass(frozen=True)
class Maneuver:
    start: float                   # minutes from now
    dheading: float = 0.0
    dspeed: float = 0.0
    target_alt: float | None = None

    def describe(self) -> str:
        parts = []
        if self.dheading:
            parts.append(f"turn {'right' if self.dheading > 0 else 'left'} {abs(self.dheading):.0f} degrees")
        if self.target_alt is not None:
            parts.append(f"{'climb' if self.target_alt > 0 else 'descend'} to {self.target_alt:.0f} ft")
        if self.dspeed:
            parts.append(f"{'increase' if self.dspeed > 0 else 'reduce'} speed {abs(self.dspeed):.0f} kt")
        return " and ".join(parts) or "no change"


def _step(x, y, alt, speed, heading, vrate, target, dt):
    """Advance dt minutes. If a target altitude is set, climb/descend toward it at CLIMB_FPM."""
    h = math.radians(heading)
    x += speed / 60 * math.sin(h) * dt
    y += speed / 60 * math.cos(h) * dt
    if target is not None:
        delta = target - alt
        alt += math.copysign(min(abs(delta), CLIMB_FPM * dt), delta) if delta else 0.0
    else:
        alt += vrate * dt
    return x, y, alt


def position(a: Aircraft, t: float, maneuvers: tuple[Maneuver, ...] = ()) -> tuple[float, float, float]:
    """Position t minutes ahead, applying maneuvers in order of start time."""
    x, y, alt, speed, heading, vrate, target = a.x, a.y, a.alt, a.speed, a.heading, a.vrate, None
    now = 0.0
    for m in sorted(maneuvers, key=lambda m: m.start):
        if m.start >= t:
            break
        if m.start > now:
            x, y, alt = _step(x, y, alt, speed, heading, vrate, target, m.start - now)
            now = m.start
        heading += m.dheading
        speed += m.dspeed
        if m.target_alt is not None:
            target = m.target_alt
    x, y, alt = _step(x, y, alt, speed, heading, vrate, target, t - now)
    return x, y, alt


def with_maneuvers(a: Aircraft, ms: tuple[Maneuver, ...]):
    return lambda t: position(a, t, ms)


def separation(p: tuple, q: tuple) -> tuple[float, float]:
    return math.hypot(p[0] - q[0], p[1] - q[1]), abs(p[2] - q[2])


def lost_separation(p: tuple, q: tuple, lateral=LATERAL_NM, vertical=VERTICAL_FT) -> bool:
    lat, vert = separation(p, q)
    return lat < lateral and vert < vertical


def state_at(a: Aircraft, t: float, maneuvers: tuple[Maneuver, ...] = ()) -> Aircraft:
    """Snapshot of the aircraft at time t (position AND current heading, speed, vertical rate), for re-planning."""
    x, y, alt = position(a, t, maneuvers)
    heading, speed, target = a.heading, a.speed, None
    for m in sorted(maneuvers, key=lambda m: m.start):
        if m.start <= t:
            heading, speed = heading + m.dheading, speed + m.dspeed
            if m.target_alt is not None:
                target = m.target_alt
    if target is not None:
        vrate = 0.0 if abs(target - alt) < 1e-6 else math.copysign(CLIMB_FPM, target - alt)
    else:
        vrate = a.vrate
    return Aircraft(a.id, x, y, alt, speed, heading % 360, vrate)
