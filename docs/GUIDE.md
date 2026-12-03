# Guide

**Scope reminder:** simulation and research only; never connect this to live traffic or use it to separate real aircraft.

## 1. Run it
```powershell
git clone https://github.com/shameem1987/atc-conflict-detection-agent.git
cd atc-conflict-detection-agent
python -m atc_agent.cli demo --seed 3
python -m atc_agent.cli demo --seed 8 --p-dev 0.3
python -m atc_agent.cli evaluate --seeds 100 --seed-start 1001
```
Python 3.10+, no dependencies. Use `py` on Windows if `python` is not found.

## 2. Read the demo
Conflicts at `t=0` are what the detector predicts from the first snapshot. "Without the agent" is the ground truth if nobody acts. Each advisory line is a maneuver the controller would approve. `ESCALATE` lines mean no verified safe single maneuver exists, or it is too late for a one-minute response.

## 3. Try your own geometry
```python
from atc_agent.model import Aircraft
from atc_agent.detect import detect
fleet = [Aircraft("A", 0, 0, 35000, 450, 90), Aircraft("B", 30, 30, 35000, 450, 180)]
print(detect(fleet, 10, margin_nm=1.0))
```
Heading 0 is north, 90 east. Positions are NM from an arbitrary origin.

## 4. Tune and study the trade-off
`margin_nm` (detector) trades missed conflicts against nuisance alerts; sweep it in `evaluate.py`. `RESPONSE_DELAY_MIN` and the candidate list live in `resolve.py`. Rerun `evaluate` after every change, and watch `advisories_for_pairs_that_never_conflicted`: it is the workload cost.

## 5. Extend
Add wind and turn dynamics in `model.py`; add a probabilistic detector (conflict probability from trajectory uncertainty) behind `detect`; add multi-maneuver advisories in `resolve.py`; add a rule that preserves airspace structure (routes, sector boundaries). Keep verification against all aircraft and cleared intent.

## Troubleshooting
| Symptom | Cause |
|---|---|
| Many `ESCALATE` lines | Conflicts detected with less than the response delay left. Increase lookahead or margin |
| Advisories for pairs that never conflict | Noise and unplanned turns. Lower the margin or add a probabilistic detector |
| Tests slow | The verification re-simulates every candidate; reduce the horizon or step for experiments |
