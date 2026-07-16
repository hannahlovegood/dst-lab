"""
The DST harness: generate scenarios, search seeds for a violation, replay a
found violation deterministically, and shrink it to a minimal explanation.

A `Scenario` is a fully explicit, self-contained description of one run:
transfers to issue, which messages the network drops, how long each delivered
message takes, and any crashes. Because it names messages by their *stable*
ids, it can be edited (remove a transfer, un-drop a message) and re-run to a
deterministic result -- which is exactly what delta-debugging shrinking needs.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

from engine import Engine, HashDecisions, PlanDecisions
from sut import Transfer, Violation, build_world, check


@dataclass
class Scenario:
    n_nodes: int
    transfers: List[Transfer]
    dropped: set = field(default_factory=set)
    latencies: Dict[str, int] = field(default_factory=dict)
    crashes: List[Dict] = field(default_factory=list)
    default_lat: int = 1

    def copy(self) -> "Scenario":
        return Scenario(
            self.n_nodes,
            [replace(t) for t in self.transfers],
            set(self.dropped),
            dict(self.latencies),
            [dict(c) for c in self.crashes],
            self.default_lat,
        )

    def size(self) -> Tuple[int, int, int]:
        return (len(self.transfers), len(self.dropped), len(self.crashes))


# --------------------------------------------------------------------------
# Workload generation (deterministic from a seed)
# --------------------------------------------------------------------------
def gen_workload(seed: int, n_nodes: int, n_transfers: int,
                 enable_crashes: bool) -> Tuple[List[Transfer], List[Dict]]:
    rng = random.Random(seed)
    transfers: List[Transfer] = []
    for i in range(n_transfers):
        src = rng.randint(1, n_nodes)
        dst = rng.randint(1, n_nodes)
        while dst == src:                     # transfers always cross nodes
            dst = rng.randint(1, n_nodes)
        amount = rng.choice([1, 5, 10, 25, 40])
        submit_at = rng.randint(0, max(1, n_transfers))
        transfers.append(Transfer("t%d" % i, src, dst, amount, submit_at))
    crashes: List[Dict] = []
    if enable_crashes:
        crash_at = rng.randint(1, 8)          # likely mid-transfer
        restart_at = crash_at + rng.randint(3, 10)
        crashes.append({"time": crash_at, "action": "crash", "actor": 0})
        crashes.append({"time": restart_at, "action": "restart", "actor": 0})
    return transfers, crashes


# --------------------------------------------------------------------------
# Running a scenario
# --------------------------------------------------------------------------
def run_plan(version: str, sc: Scenario, record_trace: bool = False) -> Engine:
    dec = PlanDecisions(sc.dropped, sc.latencies, sc.default_lat)
    eng = Engine(dec, record_trace=record_trace)
    build_world(eng, version, sc.n_nodes, sc.transfers, sc.crashes)
    eng.run()
    return eng


def scenario_violation(version: str, sc: Scenario) -> Optional[Violation]:
    return check(run_plan(version, sc), sc.n_nodes)


# --------------------------------------------------------------------------
# Seed search
# --------------------------------------------------------------------------
@dataclass
class SearchResult:
    seed: int
    scenario: Scenario
    violation: Violation
    seeds_tried: int


def search(version: str, n_nodes: int, n_transfers: int, drop_prob: float,
           min_lat: int, max_lat: int, enable_crashes: bool,
           seeds: range) -> Optional[SearchResult]:
    tried = 0
    for seed in seeds:
        tried += 1
        transfers, crashes = gen_workload(seed, n_nodes, n_transfers, enable_crashes)
        dec = HashDecisions(seed, drop_prob, min_lat, max_lat)
        eng = Engine(dec)
        build_world(eng, version, n_nodes, transfers, crashes)
        eng.run()
        v = check(eng, n_nodes)
        if v is not None:
            sc = Scenario(n_nodes, transfers, set(dec.dropped), dict(dec.latencies),
                          crashes, default_lat=min_lat)
            return SearchResult(seed, sc, v, tried)
    return None


def failure_rate(version: str, n_nodes: int, n_transfers: int, drop_prob: float,
                 min_lat: int, max_lat: int, enable_crashes: bool,
                 seeds: range) -> Tuple[int, int]:
    """How many of these seeds produce a violation. (count, total)"""
    fails = 0
    total = 0
    for seed in seeds:
        total += 1
        transfers, crashes = gen_workload(seed, n_nodes, n_transfers, enable_crashes)
        dec = HashDecisions(seed, drop_prob, min_lat, max_lat)
        eng = Engine(dec)
        build_world(eng, version, n_nodes, transfers, crashes)
        eng.run()
        if check(eng, n_nodes) is not None:
            fails += 1
    return fails, total


# --------------------------------------------------------------------------
# Shrinking (delta-debugging to a locally-minimal failing scenario)
# --------------------------------------------------------------------------
def _without_transfer(sc: Scenario, t: Transfer) -> Scenario:
    cand = sc.copy()
    cand.transfers = [x for x in cand.transfers if x.id != t.id]
    prefix = t.id + ":"
    cand.dropped = {m for m in cand.dropped if not m.startswith(prefix)}
    cand.latencies = {m: l for m, l in cand.latencies.items() if not m.startswith(prefix)}
    return cand


def _without_drop(sc: Scenario, mid: str) -> Scenario:
    cand = sc.copy()
    cand.dropped = {m for m in cand.dropped if m != mid}
    return cand


def _without_event(sc: Scenario, i: int) -> Scenario:
    """Remove a single crash/restart control event. Modelling crash and restart
    as independently-removable elements is what makes '1-minimal' honest: a
    causally-inert restart gets dropped instead of riding along forever."""
    cand = sc.copy()
    cand.crashes = [c for j, c in enumerate(cand.crashes) if j != i]
    return cand


@dataclass
class ShrinkResult:
    scenario: Scenario
    steps: int              # candidate runs performed
    kind: str


def shrink(version: str, sc: Scenario, target_kind: str) -> ShrinkResult:
    """Repeatedly try to remove one element (a transfer, a dropped message, a
    crash) while preserving a violation of the same kind, until no single
    removal helps. The result is 1-minimal: dropping any remaining element
    would make the bug disappear."""
    steps = 0

    def fails(cand: Scenario) -> bool:
        nonlocal steps
        steps += 1
        v = scenario_violation(version, cand)
        return v is not None and v.kind == target_kind

    changed = True
    while changed:
        changed = False
        for t in list(sc.transfers):
            cand = _without_transfer(sc, t)
            if fails(cand):
                sc, changed = cand, True
        for mid in sorted(sc.dropped):
            cand = _without_drop(sc, mid)
            if fails(cand):
                sc, changed = cand, True
        i = 0
        while i < len(sc.crashes):
            cand = _without_event(sc, i)
            if fails(cand):
                sc, changed = cand, True   # list shrank; re-check this index
            else:
                i += 1
    return ShrinkResult(sc, steps, target_kind)


def is_one_minimal(version: str, sc: Scenario, target_kind: str) -> bool:
    """Verify local minimality: no single-element removal preserves the bug."""
    def fails(cand: Scenario) -> bool:
        v = scenario_violation(version, cand)
        return v is not None and v.kind == target_kind

    if not fails(sc):
        return False                   # a non-failing scenario is not "minimal"
    for t in sc.transfers:
        if fails(_without_transfer(sc, t)):
            return False
    for mid in sc.dropped:
        if fails(_without_drop(sc, mid)):
            return False
    for i in range(len(sc.crashes)):
        if fails(_without_event(sc, i)):
            return False
    return True
