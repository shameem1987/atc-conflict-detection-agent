"""Seeded traffic scenarios, noisy surveillance, unplanned crew maneuvers, ground truth, and a closed loop with the agent."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .detect import detect
from .model import Aircraft, Maneuver, lost_separation, position, state_at
from .resolve import RESPONSE_DELAY_MIN, propose

POS_SIGMA_NM, HDG_SIGMA, SPD_SIGMA, ALT_SIGMA = 0.2, 1.0, 4.0, 50.0


def make_scenario(seed: int, n: int = 10, p_dev: float = 0.0, designed: int = 2, sector: float = 100.0) -> dict:
    rng = random.Random(f"atc-{seed}")
    ac: list[Aircraft] = []
    for k in range(designed):                         # pairs deliberately aimed at the same point at the same level
        px, py = rng.uniform(-30, 30), rng.uniform(-30, 30)
        tc, fl = rng.uniform(4.0, 9.0), rng.choice([31000, 33000, 35000, 37000])
        h1 = rng.uniform(0, 360)
        h2 = (h1 + rng.uniform(60, 180) * rng.choice([-1, 1])) % 360
        for j, h in enumerate((h1, h2)):
            v = rng.uniform(420, 480)
            d = v / 60 * tc
            ac.append(Aircraft(f"C{k}{'AB'[j]}", px - d * math.sin(math.radians(h)), py - d * math.cos(math.radians(h)), fl + rng.choice([0, 0, 500, -500]), v, h))
    while len(ac) < n:
        ac.append(Aircraft(f"R{len(ac):02d}", rng.uniform(-sector / 2, sector / 2), rng.uniform(-sector / 2, sector / 2), rng.choice(range(29000, 41001, 1000)),
                           rng.uniform(400, 490), rng.uniform(0, 360), rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 1500, -1500])))
    deviations = {}
    for a in ac:
        if rng.random() < p_dev:                      # an unplanned turn the surveillance system cannot know about
            deviations[a.id] = (Maneuver(rng.uniform(1, 10), dheading=rng.choice([-1, 1]) * rng.uniform(15, 30)),)
    return {"aircraft": ac, "deviations": deviations}


def observe(truth: list[Aircraft], rng: random.Random) -> list[Aircraft]:
    return [Aircraft(a.id, a.x + rng.gauss(0, POS_SIGMA_NM), a.y + rng.gauss(0, POS_SIGMA_NM), a.alt + rng.gauss(0, ALT_SIGMA), a.speed + rng.gauss(0, SPD_SIGMA),
                     (a.heading + rng.gauss(0, HDG_SIGMA)) % 360, a.vrate) for a in truth]


def true_losses(aircraft: list[Aircraft], plans: dict[str, tuple], horizon: float, step: float = 1 / 12) -> dict[tuple, dict]:
    """Ground truth: first loss of separation per pair over [0, horizon], sampled every 5 seconds."""
    out: dict[tuple, dict] = {}
    n = int(horizon / step)
    for i, a in enumerate(aircraft):
        for b in aircraft[i + 1:]:
            for k in range(n + 1):
                t = k * step
                p, q = position(a, t, plans.get(a.id, ())), position(b, t, plans.get(b.id, ()))
                if lost_separation(p, q):
                    out[tuple(sorted((a.id, b.id)))] = {"t": round(t, 2), "lateral": math.hypot(p[0] - q[0], p[1] - q[1]), "vertical": abs(p[2] - q[2])}
                    break
    return out


def _intent(issued: tuple, now: float) -> tuple:
    """What the agent knows it has cleared: future maneuvers (times relative to now) plus the cleared altitude of any climb or descent
    already under way (so extrapolation levels off at the cleared level instead of climbing forever)."""
    out = [Maneuver(m.start - now, m.dheading, m.dspeed, m.target_alt) for m in issued if m.start > now]
    out += [Maneuver(0.0, target_alt=m.target_alt) for m in issued if m.start <= now and m.target_alt is not None]
    return tuple(out)


@dataclass
class LoopResult:
    losses: dict
    advisories: list = field(default_factory=list)
    escalations: list = field(default_factory=list)


def closed_loop(scn: dict, seed: int, with_agent: bool, horizon: float = 12.0, tick: float = 0.5, lookahead: float = 10.0,
                margin_nm: float = 1.0, noise: bool = True) -> LoopResult:
    rng = random.Random(f"obs-{seed}")
    plans: dict[str, tuple] = {a.id: tuple(scn["deviations"].get(a.id, ())) for a in scn["aircraft"]}
    by = {a.id: a for a in scn["aircraft"]}
    advisories, escalations, handled = [], [], {}
    issued: dict[str, tuple] = {a.id: () for a in scn["aircraft"]}        # advisories only: the agent cannot know about unplanned crew turns
    if with_agent:
        t = 0.0
        while t < horizon - 1e-9:
            truth_now = [state_at(by[i], t, plans[i]) for i in by]
            obs = observe(truth_now, rng) if noise else truth_now
            pending = {i: _intent(ms, t) for i, ms in issued.items()}
            for c in detect(obs, lookahead, margin_nm, pending=pending):
                if t - handled.get(c.pair, -99) < 2.0:
                    continue
                adv = propose(obs, c, horizon=15.0, pending=pending)
                handled[c.pair] = t
                if adv is None:
                    escalations.append({"t": t, "pair": c.pair, "reason": "no verified single maneuver" if c.t_start > RESPONSE_DELAY_MIN else "too late for a response-delay maneuver"})
                    continue
                m = adv.maneuver
                approved = Maneuver(t + m.start, m.dheading, m.dspeed, m.target_alt)
                plans[adv.aircraft] = plans[adv.aircraft] + (approved,)                                             # controller approves
                issued[adv.aircraft] = issued[adv.aircraft] + (approved,)
                advisories.append({"t": t, "pair": c.pair, "aircraft": adv.aircraft, "action": m.describe()})
            t += tick
    return LoopResult(true_losses(scn["aircraft"], plans, horizon + 3), advisories, escalations)
