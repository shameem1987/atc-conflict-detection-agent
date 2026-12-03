from __future__ import annotations

import math
import random
from statistics import mean

from .detect import detect
from .model import Aircraft
from .sim import closed_loop, make_scenario, observe, true_losses


def _proximity_alert(obs: list[Aircraft], radius: float = 15.0) -> set:
    return {tuple(sorted((a.id, b.id))) for i, a in enumerate(obs) for b in obs[i + 1:]
            if math.hypot(a.x - b.x, a.y - b.y) < radius and abs(a.alt - b.alt) < 1000}


def detection(seeds: list[int], p_dev: float, lookahead: float = 10.0) -> dict:
    variants = {"agent, margin 0 NM": 0.0, "agent, margin 1 NM": 1.0, "agent, margin 2 NM": 2.0}
    tp = {k: 0 for k in [*variants, "strawman: proximity now, no prediction"]}
    fp, fn, lead = dict(tp), dict(tp), {k: [] for k in tp}
    for s in seeds:
        scn = make_scenario(s, p_dev=p_dev)
        truth = {a.id: a for a in scn["aircraft"]}
        obs = observe(scn["aircraft"], random.Random(f"obs-{s}"))
        real = true_losses(scn["aircraft"], scn["deviations"], lookahead)
        preds = {name: {c.pair: c for c in detect(obs, lookahead, m)} for name, m in variants.items()}
        preds["strawman: proximity now, no prediction"] = {p: None for p in _proximity_alert(obs)}
        for name, pr in preds.items():
            for pair in pr:
                if pair in real:
                    tp[name] += 1
                    if pr[pair] is not None:
                        lead[name].append(real[pair]["t"] - 0)             # warning time = time until the real loss, from the moment of prediction
                else:
                    fp[name] += 1
            fn[name] += sum(1 for pair in real if pair not in pr)
    return {name: {"recall": round(tp[name] / max(tp[name] + fn[name], 1), 3), "precision": round(tp[name] / max(tp[name] + fp[name], 1), 3),
                   "true_conflicts_found": tp[name], "missed": fn[name], "false_alerts": fp[name],
                   "mean_warning_min": round(mean(lead[name]), 1) if lead[name] else None} for name in tp}


def closed_loop_eval(seeds: list[int], p_dev: float, **kw) -> dict:
    base_n = agent_n = prevented = induced = adv_n = unnecessary = escal = 0
    for s in seeds:
        scn = make_scenario(s, p_dev=p_dev)
        base = closed_loop(scn, s, False, **kw)
        res = closed_loop(scn, s, True, **kw)
        base_n += len(base.losses); agent_n += len(res.losses)
        prevented += len(set(base.losses) - set(res.losses)); induced += len(set(res.losses) - set(base.losses))
        adv_n += len(res.advisories); escal += len(res.escalations)
        unnecessary += sum(1 for a in res.advisories if a["pair"] not in base.losses)
    return {"scenarios": len(seeds), "losses_without_agent": base_n, "losses_with_agent": agent_n, "prevented": prevented, "newly_induced": induced,
            "advisories": adv_n, "advisories_for_pairs_that_never_conflicted": unnecessary, "escalations": escal}
