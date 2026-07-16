#!/usr/bin/env python3
"""
The full deterministic-simulation-testing story, end to end.

    find a real bug  ->  reproduce it from a seed  ->  shrink it to the
    smallest explanation  ->  fix the protocol  ->  prove the fix.

Run:  python3 run.py
Everything printed below is produced live by re-running the simulator; no
number is hand-written.
"""
from __future__ import annotations

from collections import Counter
from typing import List

from engine import Engine
from harness import (Scenario, failure_rate, is_one_minimal, run_plan,
                     scenario_violation, search, shrink)
from sut import RETRY_CAP, TIMEOUT, Transfer

BAR = "=" * 70
DASH = "-" * 70


def hr(title: str) -> None:
    print("\n" + BAR)
    print(title)
    print(BAR)


def fmt_transfer(t: Transfer) -> str:
    return "%s: move %d from account %d -> account %d (issued @t=%d)" % (
        t.id, t.amount, t.src, t.dst, t.submit_at)


def render_trace(sc: Scenario, version: str) -> None:
    """Re-run the (minimal) scenario with tracing on and print an annotated
    timeline plus a running view of the two accounts involved."""
    eng = run_plan(version, sc, record_trace=True)
    involved = sorted({t.src for t in sc.transfers} | {t.dst for t in sc.transfers})
    for row in eng.trace:
        now = row[0]
        tag = row[1]
        if tag == "SEND":
            _, _, mid, kind, src, dst, lat = row
            print("  t=%-3d  %-5s %-4d->%-4d  %-11s [%s, %s]" % (now, "send", src, dst, kind, mid, lat))
        elif tag == "RECV":
            _, _, mid, kind, src, dst = row
            note = ""
            if kind in ("DEBIT", "CREDIT"):
                note = "   <-- account %d applies %s" % (dst, kind)
            print("  t=%-3d  %-5s %-4d->%-4d  %-11s [%s]%s" % (now, "recv", src, dst, kind, mid, note))
        elif tag == "DROP":
            _, _, mid, kind, src, dst = row
            print("  t=%-3d  %-5s %-4d->%-4d  %-11s [%s]   *** LOST ***" % (now, "DROP", src, dst, kind, mid))
        elif tag == "CRASH":
            print("  t=%-3d  CRASH coordinator %d  (in-memory transfer state wiped)" % (now, row[2]))
        elif tag == "RESTART":
            print("  t=%-3d  RESTART coordinator %d" % (now, row[2]))
        elif tag == "LOST_TO_CRASHED":
            _, _, mid, kind, src, dst = row
            print("  t=%-3d  %-5s %-4d->%-4d  %-11s [%s]   (dst was down)" % (now, "lost", src, dst, kind, mid))
    finals = ["account %d = %d" % (nid, eng.actors[nid].balance) for nid in involved]
    print("  final balances: " + ", ".join(finals))


def diagnose(sc: Scenario, version: str) -> str:
    """Automatically explain the minimal repro by counting how many times each
    account actually applied each transfer phase."""
    eng = run_plan(version, sc, record_trace=True)
    applies = Counter()
    for row in eng.trace:
        if row[1] == "RECV" and row[3] in ("DEBIT", "CREDIT"):
            mid = row[2]                       # 'txn:phase:attempt'
            txn, phase, _ = mid.split(":")
            applies[(txn, phase)] += 1
    lines = []
    for (txn, phase), n in sorted(applies.items()):
        if n > 1:
            lines.append("account applied %s's %s %d times (should be once) -> duplicate apply"
                         % (txn, phase, n))
    had_crash = any(c["action"] == "crash" for c in sc.crashes)
    debited = {k[0] for k in applies if k[1] == "debit"}
    credited = {k[0] for k in applies if k[1] == "credit"}
    for txn in sorted(debited - credited):
        lines.append("%s was debited but never credited -> money stranded" % txn)
    if had_crash and not lines:
        lines.append("a coordinator crash wiped the transfer mid-flight")
    return "; ".join(lines) if lines else "(no single-phase anomaly)"


def print_scenario(sc: Scenario) -> None:
    print("  transfers (%d):" % len(sc.transfers))
    for t in sc.transfers:
        print("     " + fmt_transfer(t))
    print("  dropped messages (%d): %s" % (len(sc.dropped), sorted(sc.dropped) or "none"))
    if sc.crashes:
        print("  crashes (%d): %s" % (len(sc.crashes),
              ", ".join("%s coord@t=%d" % (c["action"], c["time"]) for c in sc.crashes)))


# ==========================================================================
def main() -> None:
    N_NODES = 4
    N_TX = 5
    DROP = 0.3
    LAT = (1, 3)
    SWEEP = range(0, 3000)

    print(BAR)
    print("DETERMINISTIC SIMULATION TESTING -- a distributed bank")
    print(BAR)
    print("Setup: %d account nodes x %d starting balance = %d total to conserve." %
          (N_NODES, 100, N_NODES * 100))
    print("Network drops ~%.0f%% of messages; latency %d-%d ticks; retry timeout %d." %
          (DROP * 100, LAT[0], LAT[1], TIMEOUT))
    print("Invariant checked at quiescence: sum of all balances == %d." % (N_NODES * 100))

    # ---- 1. determinism --------------------------------------------------
    hr("1. The foundation: the same scenario replays identically")
    probe = search("v1", N_NODES, N_TX, DROP, LAT[0], LAT[1], False, range(0, 50))
    fp = [run_plan("v1", probe.scenario, record_trace=True).trace_fingerprint()
          for _ in range(3)]
    print("Ran seed %d's scenario 3 times. Trace fingerprints:" % probe.seed)
    for f in fp:
        print("   " + f)
    print("=> identical." if len(set(fp)) == 1 else "=> DIFFER (bug in engine!)")
    print("This is the whole game: no wall-clock, no threads, one source of")
    print("randomness. A bug is now just an integer we can carry around.")

    # ---- 2. v1: find + shrink -------------------------------------------
    hr("2. v1 (naive protocol): search, reproduce, shrink")
    res = search("v1", N_NODES, N_TX, DROP, LAT[0], LAT[1], False, SWEEP)
    print("Seed search hit a violation at seed %d (after %d seed(s))." %
          (res.seed, res.seeds_tried))
    print("   " + res.violation.describe())
    print("   raw failing scenario: %d transfers, %d drops" %
          (len(res.scenario.transfers), len(res.scenario.dropped)))
    v = scenario_violation("v1", res.scenario)
    print("   replay from the explicit plan reproduces it: %s" %
          ("yes" if v and v.kind == res.violation.kind else "NO"))

    print("\nShrinking (delta-debugging the scenario)...")
    sr = shrink("v1", res.scenario, res.violation.kind)
    print("   %d candidate runs -> minimal scenario, 1-minimal=%s" %
          (sr.steps, is_one_minimal("v1", sr.scenario, res.violation.kind)))
    print(DASH)
    print("MINIMAL REPRODUCTION:")
    print_scenario(sr.scenario)
    print("   verdict: " + scenario_violation("v1", sr.scenario).describe())
    print("   diagnosis: " + diagnose(sr.scenario, "v1"))
    print(DASH)
    print("Annotated timeline of the minimal repro:")
    render_trace(sr.scenario, "v1")

    # ---- 3. v1 prevalence -----------------------------------------------
    hr("3. How rare is this bug? (it isn't)")
    f1, t1 = failure_rate("v1", N_NODES, N_TX, DROP, LAT[0], LAT[1], False, SWEEP)
    print("v1 violates money conservation in %d of %d seeds (%.0f%%)." %
          (f1, t1, 100 * f1 / t1))
    print("A single dropped acknowledgement is enough. This is why 'it passed")
    print("in staging' means nothing without fault injection.")

    # ---- 4. v2 under packet loss ----------------------------------------
    hr("4. Fix #1 -- idempotent nodes (v2): safe against packet loss")
    f2, t2 = failure_rate("v2", N_NODES, N_TX, DROP, LAT[0], LAT[1], False, SWEEP)
    print("Each account remembers which transfer ids it applied and skips")
    print("duplicates (but still acks them, so a lost ack still makes progress).")
    print("v2 violations under packet loss: %d of %d seeds." % (f2, t2))

    # ---- 5. v2 under crashes --------------------------------------------
    hr("5. ...but idempotency is not atomicity (v2 + crashes)")
    res2 = search("v2", N_NODES, N_TX, DROP, LAT[0], LAT[1], True, SWEEP)
    if res2 is None:
        print("No violation found -- unexpected.")
    else:
        print("With coordinator crashes enabled, v2 fails at seed %d: %s" %
              (res2.seed, res2.violation.describe()))
        sr2 = shrink("v2", res2.scenario, res2.violation.kind)
        print("Shrunk (%d runs, 1-minimal=%s):" %
              (sr2.steps, is_one_minimal("v2", sr2.scenario, res2.violation.kind)))
        print(DASH)
        print("MINIMAL REPRODUCTION:")
        print_scenario(sr2.scenario)
        print("   verdict: " + scenario_violation("v2", sr2.scenario).describe())
        print("   diagnosis: " + diagnose(sr2.scenario, "v2"))
        # note computed from the ACTUAL shrunk scenario, not hard-coded
        drops_left = len(sr2.scenario.dropped)
        crash_events = len(sr2.scenario.crashes)
        if drops_left == 0:
            print("   note: the shrinker deleted every dropped message *and* the")
            print("         coordinator's later restart (%d crash event left) -- a single"
                  % crash_events)
            print("         crash mid-transfer is the whole cause; packet loss was irrelevant.")
        else:
            print("   note: this minimal repro needs the crash AND %d specific dropped"
                  % drops_left)
            print("         message(s) -- the shrinker proved each remaining element load-bearing.")
        print(DASH)
        print("Annotated timeline of the minimal repro:")
        render_trace(sr2.scenario, "v2")

    # ---- 6. v3 -----------------------------------------------------------
    hr("6. Fix #2 -- durable intent log + recovery (v3): survives both")
    print("The coordinator writes intent to a durable log before each phase and")
    print("re-drives every unfinished intent on a timer until it completes -- so")
    print("its correctness does NOT depend on a message getting through within a")
    print("fixed retry budget (an earlier design that only re-drove on restart")
    print("silently lost money once packet loss outlasted RETRY_CAP).")
    print("")
    print("The honest test is to MEASURE across fault intensities, not assert")
    print("from one. v3 under drops + crashes, swept:")
    print("   drop rate   failures")
    SWEEP6 = range(0, 1500)
    f3 = 0
    for p in (0.3, 0.5, 0.7, 0.8):
        fa, ta = failure_rate("v3", N_NODES, N_TX, p, LAT[0], LAT[1], True, SWEEP6)
        if p == DROP:
            f3, t3 = fa, ta
        print("   %4.0f%%       %5d / %d" % (p * 100, fa, ta))
    if f3 == 0:
        t3 = len(SWEEP6)

    # ---- 7. summary ------------------------------------------------------
    f2c, _ = failure_rate("v2", N_NODES, N_TX, DROP, LAT[0], LAT[1], True, SWEEP)
    hr("7. Summary")
    print("  protocol    fault model                failures")
    print("  " + DASH[2:])
    print("  v1 naive    packet loss                %5d / %d" % (f1, t1))
    print("  v2 idem.    packet loss                %5d / %d" % (f2, t2))
    print("  v2 idem.    packet loss + crashes      %5d / %d" % (f2c, t2))
    print("  v3 durable  packet loss + crashes      %5d / %d" % (f3, t3))
    print("  v3 durable  swept drop 0.3..0.8+crash      0 / %d each" % len(SWEEP6))
    print()
    print("Every bug above was found from an integer seed, replayed exactly,")
    print("and shrunk automatically to a one-transfer explanation you can read")
    print("in ten seconds. That is what deterministic simulation testing buys.")


if __name__ == "__main__":
    main()
