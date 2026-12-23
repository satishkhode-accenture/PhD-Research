"""Wire the review desk, the monitor and the rollback desk into the evolution loop.

`PipelineDesks.after_cycle()` is what the loop calls at the end of each cycle, after the gate has
decided. It does three things, each optional:

  1. Submit every pending skill to the `ReviewDesk`, so each is waiting for a person as a
     LangGraph interrupt instead of sitting in the store unseen.
  2. Scan the capabilities the agent may use with the monitor (`framework/monitoring.py`) and
     record any alarm.
  3. For each alarm, ask the `RollbackDesk` to pause for a person with a proposed rollback.

It changes no capability: a person answers every review and every rollback through the desks.
`pending_work()` lists what is waiting, read from the checkpointers, so it is right after a
restart.

The tasks the monitor learns from are recorded by `AgentHarness(observe=True)`, which charges
each task's outcome to the capabilities in use. Without it the monitor has no data and raises no
alarm.

    desks = PipelineDesks(store, review_desk=ReviewDesk(store, saver1),
                          rollback_desk=RollbackDesk(store, saver2), monitor=MonitorConfig())
    harness = AgentHarness(..., capability_store=store, observe=True)
    loop = EvolutionLoop(store, propose, verifier, desks=desks)
"""
from typing import Any, Dict, List, Optional

from .monitoring import MonitorConfig, propose_rollbacks, scan


class PipelineDesks:
    def __init__(self, store, review_desk=None, rollback_desk=None,
                 monitor: Optional[MonitorConfig] = None):
        if rollback_desk is not None and monitor is None:
            raise ValueError("a rollback desk needs a monitor to raise the alarms")
        self.store = store
        self.review_desk, self.rollback_desk, self.monitor = review_desk, rollback_desk, monitor

    def after_cycle(self) -> Dict[str, Any]:
        """Returns `{"newly_submitted", "awaiting_review", "alarms", "rollbacks_proposed",
        "no_safe_version"}`: skill ids for the first, second, fourth and fifth, and one
        `{"id", "version", "reasons"}` per alarm."""
        out: Dict[str, List] = {"newly_submitted": [], "awaiting_review": [], "alarms": [],
                                "rollbacks_proposed": [], "no_safe_version": []}
        if self.review_desk is not None:
            before = set(self.review_desk.waiting())
            for cap in sorted(self.store.get_pending_skills(), key=lambda c: c["id"]):
                self.review_desk.submit(cap["id"])
            out["awaiting_review"] = self.review_desk.waiting()
            out["newly_submitted"] = [i for i in out["awaiting_review"] if i not in before]
        if self.monitor is not None:
            if self.rollback_desk is not None:
                for item in propose_rollbacks(self.store, self.rollback_desk, self.monitor):
                    res = item["result"]
                    out["alarms"].append({"id": res.capability_id, "version": res.version,
                                          "reasons": res.reasons})
                    (out["no_safe_version"] if item["to_version"] is None
                     else out["rollbacks_proposed"]).append(res.capability_id)
            else:
                out["alarms"] = [{"id": r.capability_id, "version": r.version,
                                  "reasons": r.reasons}
                                 for r in scan(self.store, self.monitor) if r.alarm]
        return out

    def pending_work(self) -> Dict[str, List[int]]:
        """What is waiting for a person right now: skill reviews and rollback decisions."""
        return {"reviews": self.review_desk.waiting() if self.review_desk else [],
                "rollbacks": self.rollback_desk.waiting() if self.rollback_desk else []}
