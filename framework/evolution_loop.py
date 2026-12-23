"""The long-running evolution loop.

Each cycle:   propose candidates  ->  verify (A/B)  ->  gate  ->  measure

    proposer(cycle, store) -> List[CandidateCapability]   where candidates come from
    verifier.verify(candidates)                           e.g. ABVerifier with an
    gate.apply(results)                                   AlphaSpender and a
    evaluator(store) -> {metric: value}                   RotatingSuite

The loop adds no statistics of its own: the run-wide error guarantee comes from
the verifier's `AlphaSpender`, and the freshness of the held-out tasks from its
`RotatingSuite`. The loop adds what a long run needs around them:

* Independent progress metrics each cycle (`evaluator`), never used to decide.
* Optional ground-truth labels (`label_fn`, default `candidate.metadata["label"]`;
  "good" is a correct accept) so a run reports real false- and true-accept rates.
* Stopping rules: `max_cycles`, wall-clock `max_seconds`, alpha budget used up,
  held-out pool used up, `patience` cycles with nothing accepted, Ctrl-C.
* Resume: the cycle counter lives in the CapabilityStore beside the alpha budget
  and task-rotation position, and proposers are deterministic per cycle, so
  `run()` after a stop, crash or restart continues where it left off.
* A JSONL log (`log_path`), one line per cycle, flushed as it goes, so a long run
  can be watched and plotted.
"""
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .distillation import CandidateCapability
from .evolution_gate import VerifiedEvolutionGate
from .task_rotation import PoolExhausted

logger = logging.getLogger(__name__)

GOOD = "good"


@dataclass
class CycleRecord:
    cycle: int
    n_candidates: int = 0
    n_accepted: int = 0
    n_rejected: int = 0
    accepted_good: int = 0       # label == "good"
    accepted_bad: int = 0        # any other label  -> false accepts
    rejected_good: int = 0
    rejected_bad: int = 0
    unlabelled: int = 0          # candidates with no label
    alpha_spent: float = 0.0     # alpha used by this cycle's tests
    alpha_budget_spent: float = 0.0   # run-wide total so far
    heldout_round: int = -1
    store_size: int = 0          # capabilities in the store after the cycle
    metrics: Dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    reviews_waiting: int = 0     # skills paused for a person (with `desks`)
    alarms: int = 0              # monitor alarms raised this cycle (with `desks`)
    rollbacks_proposed: int = 0  # rollbacks paused for a person (with `desks`)


@dataclass
class RunSummary:
    records: List[CycleRecord]
    stop_reason: str
    cycles_done: int             # total over the whole run, including earlier calls

    def total(self, name: str) -> int:
        return sum(getattr(r, name) for r in self.records)

    @property
    def false_accept_rate(self) -> Optional[float]:
        """Accepted bad / bad candidates tested (None if none were tested)."""
        bad = self.total("accepted_bad") + self.total("rejected_bad")
        return self.total("accepted_bad") / bad if bad else None

    @property
    def true_accept_rate(self) -> Optional[float]:
        good = self.total("accepted_good") + self.total("rejected_good")
        return self.total("accepted_good") / good if good else None

    @property
    def final_metrics(self) -> Dict[str, float]:
        return dict(self.records[-1].metrics) if self.records else {}


class EvolutionLoop:
    def __init__(self, store, proposer: Callable, verifier,
                 evaluator: Optional[Callable] = None, gate=None,
                 label_fn: Optional[Callable[[CandidateCapability], Optional[str]]] = None,
                 log_path: Optional[str] = None,
                 on_cycle: Optional[Callable[[CycleRecord], None]] = None,
                 patience: Optional[int] = None, key: str = "evolution_loop",
                 desks=None):
        self._store = store
        self._proposer = proposer
        self._verifier = verifier
        self._evaluator = evaluator
        self._gate = gate or VerifiedEvolutionGate(store)
        self._label = label_fn or (lambda c: c.metadata.get("label"))
        self._log_path = log_path
        self._on_cycle = on_cycle
        self._patience = patience
        self._key = key
        self._desks = desks      # a PipelineDesks: review desk, monitor, rollback desk

    @property
    def cycles_done(self) -> int:
        return int(self._store.get_meta(self._key, {}).get("cycles_done", 0))

    def run(self, max_cycles: int, max_seconds: Optional[float] = None) -> RunSummary:
        """Run up to `max_cycles` more cycles; returns what happened this call."""
        records: List[CycleRecord] = []
        reason, idle, start = "max_cycles", 0, time.monotonic()
        try:
            for _ in range(max_cycles):
                if max_seconds is not None and time.monotonic() - start >= max_seconds:
                    reason = "time_budget"
                    break
                if self._budget_exhausted():
                    reason = "alpha_exhausted"
                    break
                try:
                    rec = self._run_cycle(self.cycles_done + 1)
                except PoolExhausted:
                    reason = "pool_exhausted"
                    break
                records.append(rec)
                idle = 0 if rec.n_accepted else idle + 1
                if self._patience and idle >= self._patience:
                    reason = "no_progress"
                    break
        except KeyboardInterrupt:
            reason = "interrupted"
            logger.warning("evolution loop interrupted after cycle %d", self.cycles_done)
        return RunSummary(records, reason, self.cycles_done)

    # -- internals ------------------------------------------------------------

    def _budget_exhausted(self) -> bool:
        spender = getattr(self._verifier, "alpha_spender", None)
        return bool(spender is not None and spender.exhausted)

    def _run_cycle(self, cycle: int) -> CycleRecord:
        t0 = time.monotonic()
        candidates = list(self._proposer(cycle, self._store))
        results = self._verifier.verify(candidates)      # may raise PoolExhausted
        decisions = self._gate.apply(results)

        rec = CycleRecord(cycle=cycle, n_candidates=len(candidates))
        for d in decisions:
            accepted = d.decision == "ACCEPT"
            rec.n_accepted += accepted
            rec.n_rejected += not accepted
            label = self._label(d.verification.candidate)
            if label is None:
                rec.unlabelled += 1
            elif label == GOOD:
                rec.accepted_good += accepted
                rec.rejected_good += not accepted
            else:
                rec.accepted_bad += accepted
                rec.rejected_bad += not accepted
        spender = getattr(self._verifier, "alpha_spender", None)
        rec.alpha_spent = sum(getattr(r, "alpha_spent", 0.0) for r in results)
        rec.alpha_budget_spent = spender.spent if spender is not None else 0.0
        rounds = [getattr(r, "heldout_round", -1) for r in results]
        rec.heldout_round = max(rounds) if rounds else -1
        rec.store_size = len(self._store.get_capabilities())
        if self._evaluator is not None:
            rec.metrics = dict(self._evaluator(self._store))
        if self._desks is not None:
            info = self._desks.after_cycle()
            rec.reviews_waiting = len(info["awaiting_review"])
            rec.alarms = len(info["alarms"])
            rec.rollbacks_proposed = len(info["rollbacks_proposed"])
        rec.seconds = time.monotonic() - t0

        self._store.set_meta(self._key, {"cycles_done": cycle})
        self._write_log(rec)
        if self._on_cycle is not None:
            self._on_cycle(rec)
        return rec

    def _write_log(self, rec: CycleRecord):
        if self._log_path:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec)) + "\n")


def harness_proposer(harness, tasks_fn: Callable[[int], List[str]]) -> Callable:
    """Adapt an `AgentHarness` as the loop's proposer: run its agent on this
    cycle's tasks, then its estimate -> route -> distil stages (no verification;
    the loop's verifier does that). The harness should share the loop's store."""
    def propose(cycle: int, store) -> List[CandidateCapability]:
        for task in tasks_fn(cycle):
            harness.step(task)
        return harness.propose_candidates(cycle)
    return propose
