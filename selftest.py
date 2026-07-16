#!/usr/bin/env python3
"""
Self-tests for the DST harness itself.

A simulation testing tool that is not actually deterministic -- or whose
"replay" does not reproduce the original run, or whose shrinker changes the
bug -- is worse than useless, because it will lie to you with confidence.
These assertions pin down exactly those properties.

Run:  python3 selftest.py   (exits non-zero on any failure)
"""
from __future__ import annotations

import sys

from engine import Engine, HashDecisions
from harness import (Scenario, failure_rate, gen_workload, is_one_minimal,
                     run_plan, scenario_violation, search, shrink)
from sut import Transfer, build_world, check

N_NODES = 4
N_TX = 5
DROP = 0.3
LAT = (1, 3)

_passed = 0
_failed = 0


def ok(name: str, cond: bool, detail: str = "") -> None:
    global _passed, _failed
    mark = "PASS" if cond else "FAIL"
    if cond:
        _passed += 1
    else:
        _failed += 1
    print("  [%s] %s%s" % (mark, name, ("  -- " + detail) if detail else ""))


def hash_run(version, seed, enable_crashes, record_trace=False):
    """Run one seed with the live (hash) nondeterminism source, returning the
    engine plus the explicit plan it recorded."""
    transfers, crashes = gen_workload(seed, N_NODES, N_TX, enable_crashes)
    dec = HashDecisions(seed, DROP, LAT[0], LAT[1])
    eng = Engine(dec, record_trace=record_trace)
    build_world(eng, version, N_NODES, transfers, crashes)
    eng.run()
    sc = Scenario(N_NODES, transfers, set(dec.dropped), dict(dec.latencies),
                  crashes, default_lat=LAT[0])
    return eng, sc


# --------------------------------------------------------------------------
def test_determinism():
    print("determinism: same scenario replays byte-identically")
    all_same = True
    for seed in range(0, 200):
        _, sc = hash_run("v1", seed, False)
        f1 = run_plan("v1", sc, record_trace=True).trace_fingerprint()
        f2 = run_plan("v1", sc, record_trace=True).trace_fingerprint()
        if f1 != f2:
            all_same = False
            break
    ok("200 scenarios each replay to an identical fingerprint", all_same)


def test_replay_fidelity():
    print("replay fidelity: recorded plan reproduces the live run exactly")
    all_match = True
    bad = None
    for seed in range(0, 300):
        for enable_crashes in (False, True):
            for version in ("v1", "v2", "v3"):
                eng_live, sc = hash_run(version, seed, enable_crashes, record_trace=True)
                eng_replay = run_plan(version, sc, record_trace=True)
                same_bal = [eng_live.actors[n].balance for n in range(1, N_NODES + 1)] == \
                           [eng_replay.actors[n].balance for n in range(1, N_NODES + 1)]
                same_trace = eng_live.trace_fingerprint() == eng_replay.trace_fingerprint()
                if not (same_bal and same_trace):
                    all_match = False
                    bad = (version, seed, enable_crashes)
                    break
            if not all_match:
                break
        if not all_match:
            break
    ok("live hash-run and plan-replay agree on trace + balances (1800 runs)",
       all_match, "" if all_match else "mismatch at %r" % (bad,))


def test_happy_path_is_correct():
    print("happy path: with no faults, every version conserves money")
    all_ok = True
    for version in ("v1", "v2", "v3"):
        f, t = failure_rate(version, N_NODES, N_TX, drop_prob=0.0,
                            min_lat=1, max_lat=1, enable_crashes=False,
                            seeds=range(0, 500))
        if f != 0:
            all_ok = False
    ok("v1/v2/v3 all clean over 500 fault-free seeds", all_ok)


def test_v1_is_broken():
    print("v1 is genuinely broken under packet loss")
    f, t = failure_rate("v1", N_NODES, N_TX, DROP, LAT[0], LAT[1], False, range(0, 1000))
    ok("v1 fails on a large fraction of seeds", f > 500, "%d/%d failed" % (f, t))


def test_v2_fixes_packet_loss():
    print("v2 (idempotent) is immune to packet loss")
    f, t = failure_rate("v2", N_NODES, N_TX, DROP, LAT[0], LAT[1], False, range(0, 3000))
    ok("v2 clean over 3000 packet-loss seeds", f == 0, "%d failed" % f)


def test_v2_still_breaks_on_crash():
    print("v2 is NOT atomic: a crash still loses money")
    res = search("v2", N_NODES, N_TX, DROP, LAT[0], LAT[1], True, range(0, 3000))
    ok("v2 + crashes finds a violation", res is not None,
       res.violation.describe() if res else "none found")


def test_v3_fixes_crashes():
    print("v3 (durable log + recovery) survives crashes AND packet loss, SWEPT")
    # the whole point of the durable-log fix: correctness must hold across fault
    # intensity, not only at the one drop rate the demo happens to show.
    allclean = True
    detail = []
    for p in (0.3, 0.5, 0.7, 0.8):
        f, t = failure_rate("v3", N_NODES, N_TX, p, 1, 3, True, range(0, 3000))
        detail.append("%.0f%%:%d" % (p * 100, f))
        if f:
            allclean = False
    ok("v3 clean across drop 0.3..0.8 + crashes (3000 seeds each)", allclean,
       " ".join(detail))


def test_self_transfer_conserves():
    print("idempotency key is per-(txn,phase): self-transfers conserve under retry")
    # A self-transfer makes ONE node the target of both the DEBIT and the CREDIT
    # of the same txn. With the old txn-only key the CREDIT was wrongly deduped as
    # a duplicate of the DEBIT, destroying money. This pins the fix.
    # Tested in v2's clean regime (drop 0.3) to isolate the KEY fix from the
    # separate RETRY_CAP-exhaustion abandonment that bites everyone at high loss.
    # The old txn-only key destroyed money here even with zero drops.
    allok = True
    bad = None
    for seed in range(0, 500):
        t = [Transfer("t0", 1, 1, 40, 0)]
        dec = HashDecisions(seed, DROP, LAT[0], LAT[1])
        eng = Engine(dec)
        build_world(eng, "v2", N_NODES, t, [])
        eng.run()
        if check(eng, N_NODES) is not None:
            allok = False
            bad = seed
            break
    ok("v2 conserves on a self-transfer under retries (per-phase key)", allok,
       "" if allok else "failed at seed %d" % bad)


def test_shrink_is_sound_and_minimal():
    print("shrinking: result still fails, same kind, and is 1-minimal")
    res = search("v1", N_NODES, N_TX, DROP, LAT[0], LAT[1], False, range(0, 3000))
    sr = shrink("v1", res.scenario, res.violation.kind)
    v = scenario_violation("v1", sr.scenario)
    still = v is not None and v.kind == res.violation.kind
    minimal = is_one_minimal("v1", sr.scenario, res.violation.kind)
    smaller = sr.scenario.size() <= res.scenario.size()
    ok("shrunk scenario still violates with the same kind", still)
    ok("shrunk scenario is 1-minimal", minimal)
    ok("shrunk scenario is no larger than the original", smaller,
       "%s -> %s" % (res.scenario.size(), sr.scenario.size()))


def test_shrink_preserves_across_versions():
    print("shrinking works for the crash bug too")
    res = search("v2", N_NODES, N_TX, DROP, LAT[0], LAT[1], True, range(0, 3000))
    sr = shrink("v2", res.scenario, res.violation.kind)
    v = scenario_violation("v2", sr.scenario)
    ok("v2 crash bug shrinks to a still-failing 1-minimal scenario",
       v is not None and v.kind == res.violation.kind
       and is_one_minimal("v2", sr.scenario, res.violation.kind),
       "size %s" % (sr.scenario.size(),))


def main():
    print("=" * 60)
    print("DST harness self-tests")
    print("=" * 60)
    for fn in (test_determinism, test_replay_fidelity, test_happy_path_is_correct,
               test_v1_is_broken, test_v2_fixes_packet_loss,
               test_v2_still_breaks_on_crash, test_v3_fixes_crashes,
               test_self_transfer_conserves,
               test_shrink_is_sound_and_minimal, test_shrink_preserves_across_versions):
        fn()
    print("=" * 60)
    print("passed %d, failed %d" % (_passed, _failed))
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main()
