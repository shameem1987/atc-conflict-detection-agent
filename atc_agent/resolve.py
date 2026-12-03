"""Advisories are VERIFIED before they are proposed: every candidate is re-simulated against ALL aircraft
(not just the pair in conflict) so a fix never creates a new conflict."""
from __future__ import annotations

from dataclasses import dataclass, field

from .detect import Conflict
from .model import LATERAL_NM, VERTICAL_FT, Aircraft, Maneuver, lost_separation, position, separation

ALT_MIN, ALT_MAX = 29000.0, 41000.0
RESPONSE_DELAY_MIN = 1.0         # time for the controller to issue and the crew to execute


@dataclass
class Advisory:
    aircraft: str
    maneuver: Maneuver
    cost: float
    verified_min_lateral: float
    verified_min_vertical: float
    conflict: Conflict
    alternatives: list = field(default_factory=list)
    explanation: str = ""


def candidates(a: Aircraft, delay: float):
    for dh in (10, -10, 20, -20, 30, -30, 40, -40):
        yield Maneuver(delay, dheading=dh), abs(dh) / 10 * 1.0
    base = round(a.alt / 1000) * 1000                  # advisories use whole flight levels, never a noisy raw reading
    for da in (1000, -1000, 2000, -2000):
        if ALT_MIN <= base + da <= ALT_MAX:
            yield Maneuver(delay, target_alt=float(base + da)), abs(da) / 1000 * 2.0
    for ds in (20, -20, 40, -40):
        yield Maneuver(delay, dspeed=ds), abs(ds) / 20 * 3.0       # speed changes work slowly, so they cost more


def verify(fleet: list[Aircraft], mover: Aircraft, m: Maneuver, horizon: float, margin: float = 1.0, step: float = 1 / 12,
           pending: dict | None = None) -> tuple[bool, float, float]:
    """True if, with `m` applied, the mover loses separation with NO aircraft (plus a safety margin) over the horizon.
    `pending` = {aircraft id: maneuvers already APPROVED but not yet flown (start times relative to now)}. Ignoring them lets two
    advisories issued close together interact: each looks safe against a trajectory the other is about to change."""
    pending = pending or {}
    min_lat, min_vert = 1e9, 1e9
    n = int(horizon / step)
    mine = tuple(pending.get(mover.id, ())) + (m,)
    for others in (o for o in fleet if o.id != mover.id):
        theirs = tuple(pending.get(others.id, ()))
        for k in range(n + 1):
            t = k * step
            lat, vert = separation(position(mover, t, mine), position(others, t, theirs))
            if lat < LATERAL_NM + margin and vert < VERTICAL_FT + 200:
                return False, lat, vert
            if lat < min_lat or (lat == min_lat and vert < min_vert):
                min_lat, min_vert = lat, vert
    return True, min_lat, min_vert


def propose(fleet: list[Aircraft], conflict: Conflict, horizon: float = 15.0, delay: float = RESPONSE_DELAY_MIN, pending: dict | None = None) -> Advisory | None:
    """Cheapest verified single maneuver for either aircraft, or None (a human must decide: escalate)."""
    by = {a.id: a for a in fleet}
    found: list[tuple[float, Aircraft, Maneuver, tuple]] = []
    for ac in (by[conflict.a], by[conflict.b]):
        if conflict.t_start <= delay:
            continue                                   # too late for a response-delay maneuver: escalate
        for m, cost in candidates(ac, delay):
            ok, lat, vert = verify(fleet, ac, m, horizon, pending=pending)
            if ok:
                found.append((cost + (0.01 if ac.id == conflict.b else 0.0), ac, m, (lat, vert)))
    if not found:
        return None
    found.sort(key=lambda f: (f[0], f[1].id, f[2].describe()))
    cost, ac, m, (lat, vert) = found[0]
    alts = [{"aircraft": f[1].id, "action": f[2].describe(), "cost": round(f[0], 2)} for f in found[1:4]]
    return Advisory(ac.id, m, round(cost, 2), round(lat, 2), round(vert), conflict, alts,
                    f"{ac.id}: {m.describe()}. Predicted loss of separation with {conflict.b if ac.id == conflict.a else conflict.a} in {conflict.t_start:.1f} min "
                    f"(closest {conflict.min_lateral:.1f} NM / {conflict.min_vertical:.0f} ft). Verified against all {len(fleet) - 1} other aircraft over {horizon:.0f} min: "
                    f"minimum separation after the maneuver {lat:.1f} NM / {vert:.0f} ft.")
