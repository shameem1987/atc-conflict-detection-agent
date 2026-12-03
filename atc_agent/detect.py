"""Analytic conflict prediction by linear extrapolation (closed-form, no time stepping)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .model import LATERAL_NM, VERTICAL_FT, Aircraft, lost_separation, position, separation


@dataclass(frozen=True)
class Conflict:
    a: str
    b: str
    t_start: float          # minutes until predicted loss of separation begins
    t_end: float
    cpa_t: float            # time of closest approach inside the window
    min_lateral: float
    min_vertical: float

    @property
    def pair(self) -> tuple[str, str]:
        return tuple(sorted((self.a, self.b)))


def _window_lateral(r0x, r0y, vx, vy, R):
    a = vx * vx + vy * vy
    c = r0x * r0x + r0y * r0y - R * R
    if a < 1e-12:
        return (-math.inf, math.inf) if c <= 0 else None
    b = 2 * (r0x * vx + r0y * vy)
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    s = math.sqrt(disc)
    return (-b - s) / (2 * a), (-b + s) / (2 * a)


def _window_vertical(dz0, dvz, V):
    if abs(dvz) < 1e-9:
        return (-math.inf, math.inf) if abs(dz0) < V else None
    t1, t2 = (-V - dz0) / dvz, (V - dz0) / dvz
    return min(t1, t2), max(t1, t2)


def predict_pair(p: Aircraft, q: Aircraft, lookahead: float, lateral: float, vertical: float) -> Conflict | None:
    pv = (p.speed / 60 * math.sin(math.radians(p.heading)), p.speed / 60 * math.cos(math.radians(p.heading)))
    qv = (q.speed / 60 * math.sin(math.radians(q.heading)), q.speed / 60 * math.cos(math.radians(q.heading)))
    rx, ry = p.x - q.x, p.y - q.y
    vx, vy = pv[0] - qv[0], pv[1] - qv[1]
    lat = _window_lateral(rx, ry, vx, vy, lateral)
    ver = _window_vertical(p.alt - q.alt, p.vrate - q.vrate, vertical)
    if lat is None or ver is None:
        return None
    t0, t1 = max(lat[0], ver[0], 0.0), min(lat[1], ver[1], lookahead)
    if t0 >= t1:
        return None
    a = vx * vx + vy * vy
    cpa = max(t0, min(t1, -(rx * vx + ry * vy) / a)) if a > 1e-12 else t0
    return Conflict(p.id, q.id, round(t0, 3), round(t1, 3), round(cpa, 3),
                    math.hypot(rx + vx * cpa, ry + vy * cpa), abs((p.alt - q.alt) + (p.vrate - q.vrate) * cpa))


def scan_pair(p: Aircraft, q: Aircraft, mp: tuple, mq: tuple, lookahead: float, lateral: float, vertical: float, step: float = 1 / 12) -> Conflict | None:
    """Stepped prediction along INTENDED trajectories (cleared maneuvers included). Used only for pairs where an approved
    maneuver changes the straight-line assumption, e.g. a climb that will level off at a cleared altitude."""
    inside, best = [], None
    for k in range(int(lookahead / step) + 1):
        t = k * step
        lat, vert = separation(position(p, t, mp), position(q, t, mq))
        if lat < lateral and vert < vertical:
            inside.append(t)
            if best is None or lat < best[1]:
                best = (t, lat, vert)
    if not inside:
        return None
    return Conflict(p.id, q.id, round(inside[0], 3), round(inside[-1], 3), round(best[0], 3), best[1], best[2])


def detect(aircraft: list[Aircraft], lookahead: float = 10.0, margin_nm: float = 0.0, lateral: float = LATERAL_NM,
           vertical: float = VERTICAL_FT, vertical_margin_ft: float = 0.0, pending: dict | None = None) -> list[Conflict]:
    """Predicted losses of separation within `lookahead` minutes. A margin makes alerts earlier and more conservative.
    `pending` = {id: approved maneuvers, times relative to now}; pairs involving them are scanned along intended paths."""
    pending = pending or {}
    out = []
    for i, p in enumerate(aircraft):
        for q in aircraft[i + 1:]:
            mp, mq = tuple(pending.get(p.id, ())), tuple(pending.get(q.id, ()))
            if mp or mq:
                c = scan_pair(p, q, mp, mq, lookahead, lateral + margin_nm, vertical + vertical_margin_ft)
            else:
                c = predict_pair(p, q, lookahead, lateral + margin_nm, vertical + vertical_margin_ft)
            if c:
                out.append(c)
    return sorted(out, key=lambda c: c.t_start)
