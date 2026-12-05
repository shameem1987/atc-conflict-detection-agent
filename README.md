# atc-conflict-detection-agent

> **Simulation and decision-support research only. Not for operational use.** Real air traffic control relies on certified systems, validated procedures, and controllers who hold the authority and the accountability. This project shows how a conflict-detection and advisory agent can be built, verified and evaluated in simulation. The separation minima here (5 NM / 1,000 ft) and the flat-plane, instantaneous-turn kinematics are illustrative simplifications.

**Predicts loss-of-separation conflicts in closed form, then proposes the least intrusive maneuver, and only if re-simulation proves it is safe against *every* aircraft, including maneuvers already cleared but not yet flown. If no safe fix exists, it escalates to the human instead of guessing.**

<p align="center">
  <img src="./assets/demo-preview.png" alt="atc-conflict-detection-agent simulation demo output and 100-seed benchmark" width="100%" />
</p>

```
surveillance snapshot (noisy) -> closed-form conflict prediction (10 min lookahead)
   -> candidate maneuvers (heading, flight level, speed), cheapest first
   -> VERIFY each against all other aircraft, including cleared-but-pending maneuvers
   -> advisory with explanation + alternatives   |   none verified -> ESCALATE to the controller
```

## See it work
```bash
python -m atc_agent.cli demo --seed 3
```
```
Conflicts predicted at t=0:
  C1A/C1B: loss of separation in 4.0 min (closest 0.0 NM, 500 ft)
  C0A/C0B: loss of separation in 7.8 min (closest 0.0 NM, 500 ft)
Without the agent: 2 real loss(es) of separation
With the agent (controller approves each verified advisory): 0 loss(es)
  t=0.0 min  advise C1A to climb to 38000 ft  (pair C1A/C1B)
  t=0.0 min  advise C0A to turn left 10 degrees  (pair C0A/C0B)
```
Each advisory carries its reasoning, for example: *"Verified against all 9 other aircraft over 15 min: minimum separation after the maneuver 6.2 NM / 0 ft."*

## Measured results
`python -m atc_agent.cli evaluate --seeds 100 --seed-start 1001`: 100 ten-aircraft scenarios per row, with noisy surveillance (0.2 NM position, 1 degree heading, 4 kt speed). Each includes two designed conflicts plus random traffic. The detector margin (1 NM) was fixed before these runs.

| | No surprises | **30% of aircraft make an unplanned turn** |
|---|---|---|
| Real conflicts found (recall, margin 1 NM) | 216 of 216 (**100%**) | 170 of 173 (**98%**) |
| Precision (alerts that become real) | 85% | 67% |
| Real losses of separation, no agent | 218 | 177 |
| Real losses of separation, with agent | **7** | **7** |
| Losses **newly induced** by the agent | **0** | **0** |
| Advisories issued | 329 | 341 |
| Advisories for pairs that **never would have conflicted** | **73 (22%)** | **139 (41%)** |
| Escalated to the human | 20 | 20 |

Margin trade-off (no surprises): margin 0 NM misses 2 real conflicts with 24 false alerts; margin 2 NM misses none but raises 49 false alerts. A "strawman" that only looks at current proximity (no prediction) finds 2% of conflicts, which shows why prediction matters.

### Read these results critically
- **The cost of safety is controller workload.** When crews make unplanned turns, 41% of advisories are for conflicts that would never have happened. Real deployments live or die on nuisance-alert rates. This is the number to improve.
- **The simulated world is kind.** The verifier and the simulator share the same kinematics, the simulated controller approves instantly, and crews execute exactly one minute later with no performance limits, wind or turn dynamics. Real response variability would reduce the margin.
- The few remaining losses I inspected were conflicts first detected too late for a response-delay maneuver; they are escalated, not ignored.
- **Bugs this evaluation found (and tests now guard):** advisories were first verified only against straight-line paths, which let two advisories issued seconds apart interact and *induce* a conflict (seed 2028). A climbing aircraft was extrapolated to climb forever, hiding a conflict at its cleared level. Both were fixed by verifying and predicting along the aircraft's **cleared intent**; induced losses went to zero.

## Design choices
| Choice | Why |
|---|---|
| Closed-form prediction (quadratic for lateral, linear for vertical) | Exact, fast, and checked in tests against brute-force stepping over hundreds of random pairs |
| Verify against **all** aircraft, with a margin | A fix that creates a new conflict is worse than none |
| Verify against **pending cleared maneuvers** | Advisories issued close together must not interact |
| Advisories use whole flight levels | Noisy readings never become clearances |
| Cheapest maneuver first (small turn < level change < speed change) | Minimises controller and crew workload; speed changes act slowly so cost more |
| **Escalate** when too late or nothing verifies | The agent never invents a plan to look useful |

## Use it
```python
from atc_agent.model import Aircraft
from atc_agent.detect import detect
from atc_agent.resolve import propose
fleet = [Aircraft("AAL1", -40, 0, 35000, 450, 90), Aircraft("DLH2", 40, 0.5, 35000, 450, 270)]
c = detect(fleet, lookahead=10, margin_nm=1.0)[0]
advisory = propose(fleet, c)        # None means: escalate to a human
print(advisory.explanation if advisory else "escalate")
```
Aircraft state is `(id, x NM east, y NM north, altitude ft, speed kt, heading deg, vertical rate ft/min)`.

## Limits
Flat plane; constant speed and vertical rate; instantaneous turns; one maneuver per advisory; no wind, performance envelopes, airspace structure, weather or terrain; separation standards simplified. Detection assumes constant intent between surveillance updates. This is a research prototype.

## Tests
`python -m pytest -q`: 22 tests, including exact hand-computed conflict timings, a property test against brute-force stepping, verification and escalation behaviour, and regression tests for the two failure modes above.
