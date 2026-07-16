"""
System under test: a tiny distributed bank.

N account nodes, one account each, initial balance BALANCE0. A single
coordinator drives cross-node transfers. To move `amt` from account i to
account j it must DEBIT node i and CREDIT node j -- two messages to two
different nodes over an unreliable network.

The invariant we care about is the simplest one imaginable: **money is
conserved**. At quiescence the sum of all balances must equal the initial
total. Every correct transfer preserves it; every bug we plant breaks it.

Three protocol versions, selected by two boolean knobs:

    version   node.idempotent   coordinator.durable
    v1        False             False   (naive: retries double-apply)
    v2        True              False   (idempotent nodes: safe vs packet loss,
                                          but a coordinator crash loses atomicity)
    v3        True              True    (durable intent log + crash recovery)

Only the network is unreliable; account state and the durable log survive
crashes (they model a disk). The coordinator's *in-memory* per-transfer state
does not survive a crash -- that is the whole point of v3's durable log.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from engine import Engine

BALANCE0 = 100
TIMEOUT = 10          # retry timeout; deliberately > max network latency,
                      # so a retry only ever fires because a message was LOST,
                      # never merely because the network was slow.
RETRY_CAP = 25        # v1/v2 give up after this many attempts. NOTE: this also
                      # bounds v1/v2 CORRECTNESS -- a phase lost RETRY_CAP times
                      # is abandoned. v3 does not rely on it (see the sweeper).
SWEEP_INTERVAL = 6    # v3 only: how often the durable log is re-driven, so v3
                      # completes an intent no matter how many messages are lost.


@dataclass
class Transfer:
    id: str            # 't0', 't1', ...  (stable across shrinking)
    src: int           # source account node id
    dst: int           # destination account node id
    amount: int
    submit_at: int     # tick at which the client issues it
    coordinator: int = 0


# --------------------------------------------------------------------------
# Account node
# --------------------------------------------------------------------------
class AccountNode:
    """Owns exactly one account (its balance). Applies DEBIT/CREDIT and acks.

    idempotent=False (v1): applies every request it receives -- so a retried
    request is applied twice.
    idempotent=True  (v2/v3): remembers which operations it has applied and
    skips duplicates, but still acks them (so the coordinator can make progress
    even if the original ack was the thing that got lost).

    The idempotency key is (txn, phase), NOT txn alone: a single node can be the
    target of both the DEBIT and the CREDIT of one transfer (e.g. a self-
    transfer), and those are distinct operations that must each apply once.
    Keying on txn alone would wrongly dedup the second as a "duplicate."

    The balance and the applied-set model durable disk: they survive crashes.
    """

    def __init__(self, node_id: int, idempotent: bool):
        self.id = node_id
        self.idempotent = idempotent
        self.balance = BALANCE0
        self.applied: set = set()      # durable; holds (txn, phase) keys
        self.engine: Optional[Engine] = None

    def on_message(self, msg) -> None:
        kind = msg.kind
        txn = msg.body["txn"]
        amt = msg.body["amt"]
        attempt = msg.body["attempt"]
        if kind == "DEBIT":
            self._apply((txn, "debit"), -amt)
            self._ack("DEBIT_ACK", msg.src, txn, attempt)
        elif kind == "CREDIT":
            self._apply((txn, "credit"), +amt)
            self._ack("CREDIT_ACK", msg.src, txn, attempt)

    def _apply(self, key, delta: int) -> None:
        if self.idempotent:
            if key in self.applied:
                return                 # duplicate -> no-op (but we still ack)
            self.applied.add(key)
        self.balance += delta

    def _ack(self, kind: str, dst: int, txn: str, attempt: int) -> None:
        phase = "debit" if kind == "DEBIT_ACK" else "credit"
        mid = "%s:%sack:%d" % (txn, phase, attempt)
        self.engine.send(self.id, dst, kind, {"txn": txn, "attempt": attempt}, mid)

    # account state is durable: nothing to clear on crash
    def on_crash(self) -> None:
        pass

    def on_restart(self) -> None:
        pass


# --------------------------------------------------------------------------
# Coordinator
# --------------------------------------------------------------------------
class Coordinator:
    """Drives each transfer through two phases: debit source, then credit
    destination. Waits for an ack after each send and retries on timeout.

    durable=False (v1/v2): per-transfer progress lives only in memory. A crash
    wipes it and no one resumes the transfer -- if the debit had already gone
    through, that money is now stranded (destroyed).
    durable=True (v3): before each phase it records intent in a durable log
    (survives crashes). On restart it scans the log and resumes any unfinished
    transfer, which -- combined with idempotent nodes -- restores atomicity.
    """

    def __init__(self, coord_id: int, durable: bool):
        self.id = coord_id
        self.durable = durable
        self.mem: Dict[str, Dict[str, Any]] = {}   # in-memory, lost on crash
        self.log: Dict[str, Dict[str, Any]] = {}    # durable, survives crash
        self._sweep_pending = False                 # v3: a sweep timer is queued
        self.engine: Optional[Engine] = None

    # -- client entry point -------------------------------------------------
    def on_client_request(self, t: Transfer) -> None:
        self.mem[t.id] = {
            "src": t.src, "dst": t.dst, "amt": t.amount,
            "phase": "debit", "debit_attempt": 0, "credit_attempt": 0,
            "debit_acked": False, "credit_acked": False,
        }
        if self.durable:
            self.log[t.id] = {"src": t.src, "dst": t.dst, "amt": t.amount,
                              "state": "debiting"}
        self._send_phase(t.id, "debit", 0)
        if self.durable:
            self._ensure_sweep()

    # -- sending a phase (debit or credit) ----------------------------------
    def _send_phase(self, txn: str, phase: str, attempt: int) -> None:
        st = self.mem[txn]
        node = st["src"] if phase == "debit" else st["dst"]
        kind = "DEBIT" if phase == "debit" else "CREDIT"
        mid = "%s:%s:%d" % (txn, phase, attempt)
        self.engine.send(self.id, node, kind,
                         {"txn": txn, "amt": st["amt"], "attempt": attempt}, mid)
        if not self.durable:
            # v1/v2: a bounded per-phase retry timer. v3 relies on the sweeper
            # instead, so its correctness is not capped by RETRY_CAP.
            self.engine.set_timer(self.id, TIMEOUT, (phase, txn, attempt))

    # -- v3 durability: periodically re-drive every unfinished intent -------
    def _unfinished(self) -> bool:
        return any(r["state"] != "done" for r in self.log.values())

    def _ensure_sweep(self) -> None:
        if self._unfinished() and not self._sweep_pending:
            self._sweep_pending = True
            self.engine.set_timer(self.id, SWEEP_INTERVAL, ("sweep",))

    def _drive_all(self) -> None:
        for txn, rec in self.log.items():
            if rec["state"] == "done":
                continue
            st = self.mem.get(txn)
            if st is None:
                continue
            phase = "debit" if rec["state"] == "debiting" else "credit"
            key = "debit_attempt" if phase == "debit" else "credit_attempt"
            st[key] += 1
            self._send_phase(txn, phase, st[key])

    # -- acks ---------------------------------------------------------------
    def on_message(self, msg) -> None:
        txn = msg.body["txn"]
        st = self.mem.get(txn)
        if st is None:
            return                     # ack for a transfer we no longer track
        if msg.kind == "DEBIT_ACK" and not st["debit_acked"]:
            st["debit_acked"] = True
            st["phase"] = "credit"
            if self.durable:
                self.log[txn]["state"] = "crediting"
            self._send_phase(txn, "credit", 0)
        elif msg.kind == "CREDIT_ACK" and not st["credit_acked"]:
            st["credit_acked"] = True
            st["phase"] = "done"
            if self.durable:
                self.log[txn]["state"] = "done"

    # -- retry timers -------------------------------------------------------
    def on_timer(self, token) -> None:
        if token == ("sweep",):
            self._sweep_pending = False
            self._drive_all()
            self._ensure_sweep()       # reschedule only while work remains
            return
        phase, txn, attempt = token
        st = self.mem.get(txn)
        if st is None:
            return
        acked = st["debit_acked"] if phase == "debit" else st["credit_acked"]
        if acked:
            return                     # phase finished; stale timer
        cur = st["debit_attempt"] if phase == "debit" else st["credit_attempt"]
        if attempt != cur:
            return                     # superseded by a newer attempt
        if cur + 1 >= RETRY_CAP:
            return                     # give up (transfer abandoned)
        nxt = cur + 1
        if phase == "debit":
            st["debit_attempt"] = nxt
        else:
            st["credit_attempt"] = nxt
        self.engine.counters["retries"] += 1
        self._send_phase(txn, phase, nxt)

    # -- crash / recovery ---------------------------------------------------
    def on_crash(self) -> None:
        self.mem.clear()               # in-memory progress is gone
        self._sweep_pending = False    # the queued sweep timer dies with us

    def on_restart(self) -> None:
        if not self.durable:
            return                     # v1/v2: no recovery -> stranded transfers
        # v3: rebuild in-memory state from the durable log, then let the sweeper
        # re-drive every unfinished intent to completion.
        for txn, rec in self.log.items():
            if rec["state"] == "done":
                continue
            self.mem[txn] = {
                "src": rec["src"], "dst": rec["dst"], "amt": rec["amt"],
                "phase": "debit" if rec["state"] == "debiting" else "credit",
                "debit_attempt": 0, "credit_attempt": 0,
                "debit_acked": rec["state"] != "debiting",
                "credit_acked": False,
            }
        self._sweep_pending = False
        self._drive_all()
        self._ensure_sweep()


# --------------------------------------------------------------------------
# Building and checking a run
# --------------------------------------------------------------------------
VERSIONS = {
    "v1": {"idempotent": False, "durable": False},
    "v2": {"idempotent": True, "durable": False},
    "v3": {"idempotent": True, "durable": True},
}


def build_world(engine: Engine, version: str, n_nodes: int,
                transfers: List[Transfer], crashes: List[Dict[str, Any]]) -> None:
    cfg = VERSIONS[version]
    coord = Coordinator(0, durable=cfg["durable"])
    engine.add_actor(coord)
    for nid in range(1, n_nodes + 1):
        engine.add_actor(AccountNode(nid, idempotent=cfg["idempotent"]))
    for t in transfers:
        engine.schedule_control(t.submit_at, ("client", t))
    for c in crashes:
        engine.schedule_control(c["time"], (c["action"], c["actor"]))


def total_balance(engine: Engine, n_nodes: int) -> int:
    return sum(engine.actors[nid].balance for nid in range(1, n_nodes + 1))


@dataclass
class Violation:
    kind: str          # 'money_created' | 'money_destroyed'
    expected: int
    actual: int

    @property
    def delta(self) -> int:
        return self.actual - self.expected

    def describe(self) -> str:
        return "%s: expected total %d, got %d (delta %+d)" % (
            self.kind, self.expected, self.actual, self.delta)


def check(engine: Engine, n_nodes: int) -> Optional[Violation]:
    """The invariant. Runs at quiescence (empty event queue)."""
    expected = n_nodes * BALANCE0
    actual = total_balance(engine, n_nodes)
    if actual == expected:
        return None
    kind = "money_created" if actual > expected else "money_destroyed"
    return Violation(kind, expected, actual)
