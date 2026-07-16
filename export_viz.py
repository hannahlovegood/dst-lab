#!/usr/bin/env python3
"""Export the real minimal-repro event streams (with per-step balances) that
the Python simulator produces, as JSON for the HTML visualization. The numbers
in the web page are therefore exactly what the simulator computed, not a
hand-authored re-telling."""
from __future__ import annotations

import json

from harness import (failure_rate, is_one_minimal, run_plan, scenario_violation,
                     search, shrink)
from sut import BALANCE0

N_NODES, N_TX, DROP, LAT = 4, 5, 0.3, (1, 3)


def fold_balances(sc, version, trace):
    """Replay the trace's applies exactly as sut.py would, snapshotting the two
    involved accounts after every event."""
    amt = {t.id: t.amount for t in sc.transfers}
    involved = sorted({t.src for t in sc.transfers} | {t.dst for t in sc.transfers})
    bal = {n: BALANCE0 for n in range(1, N_NODES + 1)}
    applied = {n: set() for n in range(1, N_NODES + 1)}
    idem = version in ("v2", "v3")
    steps = []
    for row in trace:
        now, tag = row[0], row[1]
        step = {"t": now, "tag": tag}
        if tag in ("SEND", "RECV", "DROP", "LOST_TO_CRASHED"):
            mid, kind, src, dst = row[2], row[3], row[4], row[5]
            step.update(mid=mid, kind=kind, src=src, dst=dst)
            if tag == "RECV" and kind in ("DEBIT", "CREDIT"):
                txn = mid.split(":")[0]
                delta = -amt[txn] if kind == "DEBIT" else amt[txn]
                if not (idem and txn in applied[dst]):
                    applied[dst].add(txn)
                    bal[dst] += delta
                    step["applied"] = True
                else:
                    step["applied"] = False
        elif tag in ("CRASH", "RESTART"):
            step["actor"] = row[2]
        step["bal"] = {str(n): bal[n] for n in involved}
        steps.append(step)
    return {"involved": involved, "steps": steps,
            "final": {str(n): bal[n] for n in involved},
            "total": sum(bal.values())}


def one(version, enable_crashes, seeds):
    res = search(version, N_NODES, N_TX, DROP, LAT[0], LAT[1], enable_crashes, seeds)
    sr = shrink(version, res.scenario, res.violation.kind)
    sc = sr.scenario
    eng = run_plan(version, sc, record_trace=True)
    v = scenario_violation(version, sc)
    viz = fold_balances(sc, version, eng.trace)
    return {
        "version": version,
        "found_seed": res.seed,
        "raw_size": {"transfers": len(res.scenario.transfers),
                     "drops": len(res.scenario.dropped),
                     "crashes": len(res.scenario.crashes)},
        "shrink_runs": sr.steps,
        "one_minimal": is_one_minimal(version, sc, res.violation.kind),
        "transfers": [{"id": t.id, "src": t.src, "dst": t.dst,
                       "amount": t.amount} for t in sc.transfers],
        "dropped": sorted(sc.dropped),
        "crashes": sc.crashes,
        "violation": {"kind": v.kind, "expected": v.expected,
                      "actual": v.actual, "delta": v.delta},
        "viz": viz,
    }


def main():
    data = {
        "setup": {"nodes": N_NODES, "balance0": BALANCE0,
                  "total": N_NODES * BALANCE0, "drop_pct": int(DROP * 100)},
        "v1": one("v1", False, range(0, 3000)),
        "v2_crash": one("v2", True, range(0, 3000)),
        "rates": {},
    }
    sweep = range(0, 3000)
    for label, ver, crash in [("v1_drops", "v1", False), ("v2_drops", "v2", False),
                              ("v3_all", "v3", True)]:
        f, t = failure_rate(ver, N_NODES, N_TX, DROP, LAT[0], LAT[1], crash, sweep)
        data["rates"][label] = {"fail": f, "total": t}
    # v2 under crashes rate too
    f, t = failure_rate("v2", N_NODES, N_TX, DROP, LAT[0], LAT[1], True, sweep)
    data["rates"]["v2_crash"] = {"fail": f, "total": t}

    with open("dst_viz_data.json", "w") as fh:
        json.dump(data, fh, indent=2)
    print("wrote dst_viz_data.json")
    print("v1 minimal:", data["v1"]["violation"], "|", data["v1"]["viz"]["final"])
    print("v2+crash minimal:", data["v2_crash"]["violation"], "|", data["v2_crash"]["viz"]["final"])
    print("rates:", {k: v for k, v in data["rates"].items()})


if __name__ == "__main__":
    main()
