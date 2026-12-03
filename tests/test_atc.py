import math
import random

from atc_agent.cli import main
from atc_agent.detect import detect, predict_pair, scan_pair
from atc_agent.evaluate import closed_loop_eval, detection
from atc_agent.model import CLIMB_FPM, Aircraft, Maneuver, lost_separation, position, separation, state_at
from atc_agent.resolve import candidates, propose, verify
from atc_agent.sim import POS_SIGMA_NM, closed_loop, make_scenario, observe, true_losses


def A(id, x=0, y=0, alt=35000, speed=450, hdg=90, vr=0.0):
    return Aircraft(id, x, y, alt, speed, hdg, vr)


# ---- kinematics ------------------------------------------------------------------------------------
def test_straight_line_motion_and_headings():
    x, y, alt = position(A("a", speed=600, hdg=90), 6)           # 600 kt = 10 NM/min, due east
    assert abs(x - 60) < 1e-9 and abs(y) < 1e-9 and alt == 35000
    x, y, _ = position(A("a", speed=600, hdg=0), 3)               # due north
    assert abs(x) < 1e-9 and abs(y - 30) < 1e-9
    assert position(A("a", vr=1000), 2)[2] == 37000


def test_turn_speed_change_and_altitude_target():
    a = A("a", speed=600, hdg=90)
    x, y, _ = position(a, 4, (Maneuver(2, dheading=-90),))        # east for 2 min, then north for 2 min
    assert abs(x - 20) < 1e-9 and abs(y - 20) < 1e-9
    assert abs(position(a, 4, (Maneuver(2, dspeed=-300),))[0] - (20 + 5 * 2)) < 1e-9
    _, _, alt = position(a, 10, (Maneuver(0, target_alt=36000),))
    assert alt == 36000                                           # reaches the target and stops
    assert position(a, 0.4, (Maneuver(0, target_alt=36000),))[2] == 35000 + CLIMB_FPM * 0.4


def test_state_at_reports_current_heading_and_vertical_rate():
    a = A("a", hdg=90)
    s = state_at(a, 1.0, (Maneuver(0.5, dheading=30, target_alt=38000),))
    assert s.heading == 120 and s.vrate == CLIMB_FPM
    assert state_at(a, 10.0, (Maneuver(0.0, target_alt=36000),)).vrate == 0.0          # target reached


def test_separation_boundaries_are_strict():
    p, q = (0, 0, 35000), (5.0, 0, 35000)
    assert not lost_separation(p, q) and lost_separation(p, (4.99, 0, 35000))
    assert not lost_separation(p, (1, 0, 36000)) and lost_separation(p, (1, 0, 35999))


# ---- detection (closed form, hand-verified) ----------------------------------------------------------------
def test_head_on_conflict_timing_is_exact():
    c = predict_pair(A("a", -40, 0, hdg=90), A("b", 40, 0, hdg=270), 10, 5.0, 1000)
    assert abs(c.t_start - 5.0) < 1e-3 and abs(c.t_end - (5.0 + 10 / 15)) < 1e-3       # closing 15 NM/min; zone is 10 NM across
    assert c.min_lateral < 1e-6


def test_non_conflicts():
    assert predict_pair(A("a", -40, 0, hdg=90), A("b", 40, 0, hdg=270, alt=37000), 10, 5.0, 1000) is None     # 2000 ft apart
    assert predict_pair(A("a", 0, 0, hdg=90), A("b", 0, 20, hdg=90), 10, 5.0, 1000) is None                    # parallel, 20 NM abeam
    assert predict_pair(A("a", 0, 0, hdg=90), A("b", 50, 0, hdg=90), 10, 5.0, 1000) is None                    # same track, same speed
    assert predict_pair(A("a", 0, 0, hdg=270), A("b", 50, 0, hdg=90), 10, 5.0, 1000) is None                   # diverging


def test_lookahead_margin_and_already_inside():
    far = (A("a", -120, 0, hdg=90), A("b", 120, 0, hdg=270))                            # loss at (240-5)/15 = 15.7 min
    assert detect(list(far), 10) == [] and len(detect(list(far), 20)) == 1
    base = predict_pair(*[A("a", -40, 0, hdg=90), A("b", 40, 0, hdg=270)], 10, 5.0, 1000).t_start
    wide = predict_pair(*[A("a", -40, 0, hdg=90), A("b", 40, 0, hdg=270)], 10, 7.0, 1000).t_start
    assert wide < base                                                                  # a margin warns earlier
    inside = predict_pair(A("a", 0, 0, hdg=90), A("b", 2, 0, hdg=90), 10, 5.0, 1000)
    assert inside and inside.t_start == 0.0                                             # already in violation, same velocity


def test_vertical_convergence_creates_a_timed_conflict():
    c = predict_pair(A("a", -20, 0, hdg=90, speed=480), A("b", 20, 0, hdg=270, speed=480, alt=38000, vr=-1500), 10, 5.0, 1000)
    assert c is not None and c.min_vertical <= 1000


def test_closed_form_matches_brute_force_on_random_pairs():
    rng = random.Random(11)
    checked = conflicts = 0
    for _ in range(400):
        p = A("p", rng.uniform(-25, 25), rng.uniform(-25, 25), rng.choice([34000, 35000, 36000]), rng.uniform(380, 500), rng.uniform(0, 360), rng.choice([0, 0, 1500, -1500]))
        q = A("q", rng.uniform(-25, 25), rng.uniform(-25, 25), rng.choice([34000, 35000, 36000]), rng.uniform(380, 500), rng.uniform(0, 360), rng.choice([0, 0, 1500, -1500]))
        c = predict_pair(p, q, 10, 5.0, 1000)
        brute = next((k / 600 for k in range(0, 6001) if lost_separation(position(p, k / 600), position(q, k / 600))), None)    # 0.1 s steps
        checked += 1
        if brute is None:
            assert c is None or c.t_end - c.t_start < 0.01
        else:
            conflicts += 1
            assert c is not None and abs(c.t_start - brute) < 0.02, (c, brute)
    assert conflicts >= 10


# ---- resolution ---------------------------------------------------------------------------------------------------
def test_advisory_resolves_head_on_conflict_in_the_real_trajectory():
    fleet = [A("a", -40, 0, hdg=90), A("b", 40, 0.5, hdg=270), A("c", 0, 60, 33000, hdg=180)]
    adv = propose(fleet, detect(fleet, 10)[0])
    assert adv is not None and adv.verified_min_lateral >= 6.0 - 1e-9 and adv.cost > 0 and "Verified against all 2 other aircraft" in adv.explanation
    plans = {adv.aircraft: (adv.maneuver,)}
    assert true_losses(fleet, plans, 15) == {}                                          # the fix works when flown
    assert true_losses(fleet, {}, 15) != {}                                             # and the conflict was real


def test_cheapest_maneuver_is_chosen_and_altitudes_are_flight_levels():
    fleet = [A("a", -40, 0, alt=34980, hdg=90), A("b", 40, 0.5, alt=35020, hdg=270)]
    adv = propose(fleet, detect(fleet, 10)[0])
    assert adv.maneuver.dheading and abs(adv.maneuver.dheading) == 10                   # a 10-degree turn is the cheapest fix
    assert all(m.target_alt % 1000 == 0 for m, _ in candidates(fleet[0], 1.0) if m.target_alt is not None)


def test_verification_rejects_a_fix_that_creates_a_new_conflict():
    mover = A("m", 0, 0, hdg=90, speed=480)
    blocker = A("x", 10, -10, hdg=0, speed=0)                                           # parked where a hard right turn would lead
    ok, lat, _ = verify([mover, blocker], mover, Maneuver(1.0, dheading=90), 10)
    assert not ok and lat < 6.0
    assert verify([mover, blocker], mover, Maneuver(1.0, dheading=-90), 10)[0]


def test_too_late_conflicts_are_escalated_not_guessed():
    fleet = [A("a", -8, 0, hdg=90), A("b", 8, 0, hdg=270)]                              # loss in about 0.1 min: before any response is possible
    c = detect(fleet, 10)[0]
    assert c.t_start < 1.0 and propose(fleet, c) is None


# ---- simulation -----------------------------------------------------------------------------------------------------
def test_scenarios_are_deterministic_and_contain_designed_conflicts():
    s1, s2 = make_scenario(5, p_dev=0.3), make_scenario(5, p_dev=0.3)
    assert s1 == s2 and make_scenario(5) != make_scenario(6)
    pairs = {c.pair for c in detect(make_scenario(5)["aircraft"], 10)}
    assert ("C0A", "C0B") in pairs or ("C1A", "C1B") in pairs
    assert make_scenario(5, p_dev=0.0)["deviations"] == {}


def test_observation_noise_has_the_stated_scale():
    base = [A("a", 10, 20)]
    errs = [observe(base, random.Random(i))[0].x - 10 for i in range(2000)]
    sd = (sum(e * e for e in errs) / len(errs)) ** 0.5
    assert abs(sd - POS_SIGMA_NM) < 0.03


def test_closed_loop_reduces_real_losses_and_never_acts_without_the_flag():
    for seed in range(1, 21):
        scn = make_scenario(seed)
        base, res = closed_loop(scn, seed, False), closed_loop(scn, seed, True)
        assert base.advisories == [] and len(res.losses) <= len(base.losses)
        assert not (set(res.losses) - set(base.losses))                                 # the agent induced no new loss of separation


# ---- evaluation floors on seeds not used while developing --------------------------------------------------------------------
def test_detection_and_closed_loop_floors():
    ids = list(range(2001, 2031))
    d = detection(ids, 0.0)
    assert d["agent, margin 1 NM"]["recall"] >= 0.97 and d["agent, margin 1 NM"]["precision"] >= 0.75
    assert d["strawman: proximity now, no prediction"]["recall"] < 0.2
    assert d["agent, margin 2 NM"]["false_alerts"] >= d["agent, margin 0 NM"]["false_alerts"]        # more margin, more nuisance
    cl = closed_loop_eval(ids, 0.0)
    assert cl["prevented"] >= 0.9 * cl["losses_without_agent"] and cl["newly_induced"] == 0
    noisy = closed_loop_eval(ids, 0.3)
    assert noisy["advisories_for_pairs_that_never_conflicted"] > cl["advisories_for_pairs_that_never_conflicted"]    # surprises cost workload


def test_cli():
    assert main(["demo", "--seed", "3"]) == 0
    assert main(["evaluate", "--seeds", "3"]) == 0


# ---- regressions for failures found while building --------------------------------------------------------------------
def test_cleared_climb_levels_off_instead_of_climbing_forever():
    """Found via seed 2028: extrapolating a climbing aircraft forever hid a conflict at its cleared level."""
    fleet = [A("A", -40, 0, 35000, 450, 90), A("B", 40, 0, 33000, 450, 270, vr=1500)]
    assert detect(fleet, 10) == []                                                       # straight-line: B is far above A by the time they meet
    c = detect(fleet, 10, pending={"B": (Maneuver(0.0, target_alt=35000),)})
    assert len(c) == 1 and 4.5 < c[0].t_start < 5.5                                      # with intent B levels at 35000: real conflict
    assert scan_pair(fleet[0], fleet[1], (), (Maneuver(0.0, target_alt=35000),), 10, 5.0, 1000) is not None


def test_verification_uses_other_aircrafts_cleared_intent():
    mover = A("M", -40, 0, 35000, 450, 90)
    other = A("X", 40, 0, 33000, 450, 270, vr=1500)
    climb = Maneuver(1.0, target_alt=36000)
    assert verify([mover, other], mover, climb, 10)[0] is True                           # naive: X climbs past, looks safe
    ok, _, vert = verify([mover, other], mover, climb, 10, pending={"X": (Maneuver(0.0, target_alt=35000),)})
    assert ok is False and vert < 1200                                                   # X levels at 35000, only 1000 ft below


def test_seed_2028_no_longer_induces_a_loss_of_separation():
    r = closed_loop_eval([2028], 0.0)
    assert r["newly_induced"] == 0 and r["losses_with_agent"] <= r["losses_without_agent"]


def test_closed_loop_never_induces_losses_on_either_surprise_level():
    for pd in (0.0, 0.3):
        assert closed_loop_eval(list(range(2001, 2031)), pd)["newly_induced"] == 0
