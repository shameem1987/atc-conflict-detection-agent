"""python -m atc_agent.cli demo | evaluate"""
from __future__ import annotations

import argparse

from .detect import detect
from .evaluate import closed_loop_eval, detection
from .sim import closed_loop, make_scenario


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="atc_agent", description="Conflict detection and verified advisories (SIMULATION ONLY, not for operational use)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo"); d.add_argument("--seed", type=int, default=3); d.add_argument("--p-dev", type=float, default=0.0)
    e = sub.add_parser("evaluate"); e.add_argument("--seeds", type=int, default=100); e.add_argument("--seed-start", type=int, default=1001)
    a = p.parse_args(argv)
    if a.cmd == "demo":
        scn = make_scenario(a.seed, p_dev=a.p_dev)
        print(f"{len(scn['aircraft'])} aircraft. Conflicts predicted at t=0:")
        for c in detect(scn["aircraft"], 10, 0.0):
            print(f"  {c.a}/{c.b}: loss of separation in {c.t_start:.1f} min (closest {c.min_lateral:.1f} NM, {c.min_vertical:.0f} ft)")
        base, res = closed_loop(scn, a.seed, False), closed_loop(scn, a.seed, True)
        print(f"\nWithout the agent: {len(base.losses)} real loss(es) of separation: {sorted(base.losses)}")
        print(f"With the agent (controller approves each verified advisory): {len(res.losses)} loss(es): {sorted(res.losses)}")
        for ad in res.advisories:
            print(f"  t={ad['t']:.1f} min  advise {ad['aircraft']} to {ad['action']}  (pair {ad['pair'][0]}/{ad['pair'][1]})")
        for es in res.escalations:
            print(f"  t={es['t']:.1f} min  ESCALATE {es['pair']}: {es['reason']}: controller decision required")
        return 0
    ids = list(range(a.seed_start, a.seed_start + a.seeds))
    for pd in (0.0, 0.3):
        print(f"\n=== {a.seeds} scenarios, unplanned maneuvers: {'none' if pd == 0 else f'{pd:.0%} of aircraft'} ===")
        print("Detection (10-minute lookahead):")
        for name, v in detection(ids, pd).items():
            print(f"  {name:38} recall {v['recall']:.0%}  precision {v['precision']:.0%}  found {v['true_conflicts_found']}, missed {v['missed']}, false alerts {v['false_alerts']}")
        print("Closed loop (agent proposes, simulated controller approves):")
        for k, v in closed_loop_eval(ids, pd).items():
            print(f"  {k:46} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
