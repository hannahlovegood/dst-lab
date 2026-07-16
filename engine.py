"""
Deterministic simulation engine.

The one rule that makes deterministic simulation testing (DST) work:
*every* source of nondeterminism in the whole system flows through a single
object -- here, the `Decisions` source consulted by the network. There are no
real threads, no wall-clock time, no direct calls to `random` anywhere in the
engine or in the system under test. Given the same scenario, the engine
replays a byte-identical execution. That is the property everything else
(seed search, replay, shrinking) is built on.

Time is an integer tick counter. Concurrency is modelled as an event queue: a
min-heap ordered by (time, insertion-sequence). The insertion-sequence tie
breaker means two events scheduled for the same tick fire in a fixed order, so
"simultaneous" events are still deterministic.
"""
from __future__ import annotations

import hashlib
import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------
# Deterministic hashing: a stable, process-independent hash. Python's built-in
# hash() is salted per process (PYTHONHASHSEED), so it cannot be used for
# reproducibility. sha256 of the string always yields the same integer.
# --------------------------------------------------------------------------
def stable_hash(*parts: Any) -> int:
    key = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


# --------------------------------------------------------------------------
# Messages and events
# --------------------------------------------------------------------------
@dataclass
class Message:
    mid: str            # stable, unique message id (drives network fate)
    src: int
    dst: int
    kind: str
    body: Dict[str, Any]


@dataclass(order=True)
class _QEntry:
    time: int
    seq: int
    event: Any = field(compare=False)


# --------------------------------------------------------------------------
# Nondeterminism source
# --------------------------------------------------------------------------
class Decisions:
    """Base class. The engine asks it two questions per outbound message:
    should this message be dropped, and how long is it in flight."""

    def drop(self, mid: str) -> bool:
        raise NotImplementedError

    def latency(self, mid: str) -> int:
        raise NotImplementedError


class HashDecisions(Decisions):
    """Search-mode source. A message's fate is a pure function of
    (seed, mid), so it is stable no matter what order messages are created
    in -- which is exactly what makes shrinking robust: removing transfer B
    never perturbs the fate of transfer A's messages.

    Every fate that is actually queried is *recorded*, so after a run we can
    hand back an explicit FaultPlan that reproduces it exactly.
    """

    def __init__(self, seed: int, drop_prob: float, min_lat: int, max_lat: int):
        self.seed = seed
        self.drop_prob = drop_prob
        self.min_lat = min_lat
        self.max_lat = max_lat
        self.dropped: set = set()
        self.latencies: Dict[str, int] = {}

    def drop(self, mid: str) -> bool:
        d = (stable_hash(self.seed, "drop", mid) % 1000) < int(self.drop_prob * 1000)
        if d:
            self.dropped.add(mid)
        return d

    def latency(self, mid: str) -> int:
        if mid in self.latencies:
            return self.latencies[mid]
        span = self.max_lat - self.min_lat + 1
        lat = self.min_lat + stable_hash(self.seed, "lat", mid) % span
        self.latencies[mid] = lat
        return lat


class PlanDecisions(Decisions):
    """Replay/shrink-mode source. Purely a lookup against an explicit plan.
    A message not named in the plan is *delivered* at a default latency --
    this is what lets us shrink the dropped-set: remove a mid and it simply
    starts getting through.
    """

    def __init__(self, dropped: set, latencies: Dict[str, int], default_lat: int):
        self._dropped = dropped
        self._latencies = latencies
        self._default_lat = default_lat

    def drop(self, mid: str) -> bool:
        return mid in self._dropped

    def latency(self, mid: str) -> int:
        return self._latencies.get(mid, self._default_lat)


# --------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------
class Engine:
    def __init__(self, decisions: Decisions, record_trace: bool = False):
        self.now = 0
        self._seq = 0
        self._heap: List[_QEntry] = []
        self.actors: Dict[int, Any] = {}
        self.decisions = decisions
        self.record_trace = record_trace
        self.trace: List[Tuple] = []
        self.crashed: set = set()
        self.counters = {"sent": 0, "dropped": 0, "delivered": 0,
                         "timers": 0, "retries": 0}

    # -- registration -------------------------------------------------------
    def add_actor(self, actor) -> None:
        self.actors[actor.id] = actor
        actor.engine = self

    # -- scheduling primitives ---------------------------------------------
    def _push(self, time: int, event: Any) -> None:
        heapq.heappush(self._heap, _QEntry(time, self._seq, event))
        self._seq += 1

    def _log(self, *row) -> None:
        if self.record_trace:
            self.trace.append((self.now,) + row)

    def send(self, src: int, dst: int, kind: str, body: Dict[str, Any], mid: str) -> None:
        """A node hands a message to the network. The network -- and only the
        network -- consults the nondeterminism source."""
        self.counters["sent"] += 1
        if self.decisions.drop(mid):
            self.counters["dropped"] += 1
            self._log("DROP", mid, kind, src, dst)
            return
        lat = self.decisions.latency(mid)
        self._push(self.now + lat, ("deliver", Message(mid, src, dst, kind, dict(body))))
        self._log("SEND", mid, kind, src, dst, "lat=%d" % lat)

    def set_timer(self, actor_id: int, delay: int, token: Any) -> None:
        self.counters["timers"] += 1
        self._push(self.now + delay, ("timer", actor_id, token))

    def schedule_control(self, time: int, event: Any) -> None:
        """External events: client requests, crashes, restarts."""
        self._push(time, event)

    # -- the main loop ------------------------------------------------------
    def run(self, max_events: int = 200_000) -> None:
        processed = 0
        while self._heap:
            processed += 1
            if processed > max_events:
                raise RuntimeError("event budget exhausted -- system did not quiesce")
            entry = heapq.heappop(self._heap)
            self.now = entry.time
            self._dispatch(entry.event)

    def _dispatch(self, event: Any) -> None:
        kind = event[0]
        if kind == "deliver":
            msg: Message = event[1]
            if msg.dst in self.crashed:
                self._log("LOST_TO_CRASHED", msg.mid, msg.kind, msg.src, msg.dst)
                return
            self.counters["delivered"] += 1
            self._log("RECV", msg.mid, msg.kind, msg.src, msg.dst)
            self.actors[msg.dst].on_message(msg)
        elif kind == "timer":
            _, aid, token = event
            if aid in self.crashed:
                return
            self.actors[aid].on_timer(token)
        elif kind == "client":
            _, transfer = event
            self.actors[transfer.coordinator].on_client_request(transfer)
        elif kind == "crash":
            _, aid = event
            self.crashed.add(aid)
            self._log("CRASH", aid)
            self.actors[aid].on_crash()
        elif kind == "restart":
            _, aid = event
            self.crashed.discard(aid)
            self._log("RESTART", aid)
            self.actors[aid].on_restart()
        else:
            raise AssertionError("unknown event %r" % (event,))

    def trace_fingerprint(self) -> str:
        """A hash of the full trace -- two runs with identical fingerprints
        executed identically. Used to assert determinism."""
        return hashlib.sha256(repr(self.trace).encode("utf-8")).hexdigest()[:16]
