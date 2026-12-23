"""An evidence ledger and a human-confirmed rollback desk, the rollback run as a LangGraph graph.

Two things the platform needs once a capability is live:

  * `evidence_ledger(store, capability_id)` is one chronological record of what happened to a
    capability: the gate's accept decision with its bounds, every stored version, every human
    review, and every rollback. It only reads what the store already keeps.
  * `RollbackDesk(store, checkpointer)` restores an earlier version after a person confirms. The
    confirmation is a LangGraph `interrupt()` saved by a checkpointer, as in `langgraph_review`:

        START -> prepare --(version exists)--> ask --interrupt--> apply -> END
                      \\--(otherwise)--> END

      * prepare  builds the packet: the current version, the version to restore, both texts, and
                 whether the restored skill will be usable at once (it was approved before) or
                 will wait for review.
      * ask      pauses until a person confirms or cancels. No side effects.
      * apply    calls `CapabilityStore.rollback_capability`, so the allow-list, the stale-version
                 check and the audit trail apply. A cancel changes nothing.

    desk = RollbackDesk(store, SqliteSaver(sqlite3.connect("rollbacks.db", check_same_thread=False)))
    packet = desk.propose(skill_id, to_version=1)
    outcome = desk.decide(skill_id, True, "alice", "v2 broke the Kelmar tasks")
    desk.history(skill_id)                       # the checkpointer's record of each rollback run

What this is and is not: a person decides every rollback. Detecting a capability that
misbehaves, and proposing the rollback, is `framework/monitoring.py`.
"""
from typing import Any, Dict, List, Optional, TypedDict

from .capability_store import RecheckRequired, ReviewerNotAllowed, StaleReview


def evidence_ledger(store, capability_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Chronological entries `{at, kind, capability_id, ...}`. With `capability_id`, only that
    capability's; without, also the gate's rejections, which belong to no capability.

    kinds: gate_accept, gate_reject, version, review, alarm, rollback."""
    entries: List[Dict[str, Any]] = []
    for e in store.get_evolution_log():
        cid = e["candidate_id"]
        if capability_id is not None and cid != capability_id:
            continue
        entries.append({"at": e["created_at"], "kind": "gate_accept" if e["decision"] == "ACCEPT"
                        else "gate_reject", "capability_id": cid, "decision": e["decision"],
                        "lcb_delta_u": e["lcb_delta_u"], "ucb_f": e["ucb_f"], "ucb_r": e["ucb_r"],
                        "ucb_c": e["ucb_c"], "reason": e["reason"]})
    caps = ([store.get_capability(capability_id)] if capability_id is not None
            else store.get_capabilities())
    for cap in caps:
        if cap is None:
            continue
        for v in store.get_versions(cap["id"]):
            entries.append({"at": v["created_at"], "kind": "version", "capability_id": cap["id"],
                            "version": v["version"], "reason": v["reason"],
                            "approved": v["approved"]})
        for h in cap["metadata"].get("approval_history", []):
            entries.append({"at": h["at"], "kind": "review", "capability_id": cap["id"],
                            "action": h["action"], "reviewer": h["reviewer"], "note": h["note"],
                            "version": h["version"], "signed": "signature" in h})
        for a in store.get_alarms(cap["id"]):
            entries.append({"at": a["created_at"], "kind": "alarm", "capability_id": cap["id"],
                            "version": a["version"], "alarm": a["kind"],
                            "reasons": a["detail"].get("reasons", [])})
        for r in cap["metadata"].get("rollback_history", []):
            entries.append({"at": r["at"], "kind": "rollback", "capability_id": cap["id"],
                            "from_version": r["from_version"], "to_version": r["to_version"],
                            "reviewer": r["reviewer"], "note": r["note"]})
    order = {"gate_accept": 0, "gate_reject": 0, "version": 1, "review": 2, "alarm": 3, "rollback": 4}
    return sorted(entries, key=lambda e: (e["at"], order[e["kind"]]))


class RollbackState(TypedDict, total=False):
    cap_id: int
    to_version: int
    packet: Dict[str, Any]
    decision: Dict[str, Any]
    outcome: Dict[str, Any]


def _langgraph():
    try:
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Command, interrupt
    except ImportError as e:  # pragma: no cover - exercised only without the package
        raise ImportError("the rollback desk needs `pip install langgraph`") from e
    return StateGraph, START, END, interrupt, Command


class RollbackDesk:
    """One LangGraph rollback thread per capability, saved by `checkpointer`."""

    def __init__(self, store, checkpointer):
        self.store = store
        StateGraph, START, END, self._interrupt, self._Command = _langgraph()
        g = StateGraph(RollbackState)
        g.add_node("prepare", self._prepare)
        g.add_node("ask", self._ask)
        g.add_node("apply", self._apply)
        g.add_edge(START, "prepare")
        g.add_conditional_edges("prepare", self._route, {"ask": "ask", "end": END})
        g.add_edge("ask", "apply")
        g.add_edge("apply", END)
        self.graph = g.compile(checkpointer=checkpointer)

    # -- nodes ---------------------------------------------------------------------------
    def _prepare(self, state: RollbackState) -> Dict[str, Any]:
        cap = self.store.get_capability(state["cap_id"])
        if cap is None:
            return {"packet": {}, "outcome": {"status": "not_found", "id": state["cap_id"]}}
        target = next((v for v in self.store.get_versions(cap["id"])
                       if v["version"] == state["to_version"]), None)
        if target is None:
            return {"packet": {}, "outcome": {"status": "no_such_version", "id": cap["id"],
                                              "to_version": state["to_version"]}}
        if target["version"] == cap["version"]:
            return {"packet": {}, "outcome": {"status": "already_current", "id": cap["id"],
                                              "version": cap["version"]}}
        packet = {"id": cap["id"], "type": cap["store_type"],
                  "current_version": cap["version"], "current_content": cap["content"],
                  "to_version": target["version"], "restore_content": target["content"],
                  "restored_usable_at_once": bool(target["approved"]) or cap["store_type"] != "skill",
                  "versions": [{"version": v["version"], "reason": v["reason"],
                                "approved": v["approved"]} for v in self.store.get_versions(cap["id"])]}
        return {"packet": packet, "outcome": {}}

    @staticmethod
    def _route(state: RollbackState) -> str:
        return "end" if state.get("outcome") else "ask"

    def _ask(self, state: RollbackState) -> Dict[str, Any]:
        return {"decision": self._interrupt(state["packet"])}

    def _apply(self, state: RollbackState) -> Dict[str, Any]:
        d, packet = state["decision"], state["packet"]
        if not d.get("confirm"):
            return {"outcome": {"status": "cancelled", "id": packet["id"],
                                "reviewer": d.get("reviewer", "")}}
        try:
            version = self.store.rollback_capability(
                packet["id"], packet["to_version"], d.get("reviewer", ""), d.get("note", ""),
                expected_version=packet["current_version"])
        except (StaleReview, ReviewerNotAllowed, RecheckRequired, ValueError, KeyError) as e:
            return {"outcome": {"status": "error", "id": packet["id"],
                                "error": type(e).__name__, "message": str(e)}}
        cap = self.store.get_capability(packet["id"])
        return {"outcome": {"status": "rolled_back", "id": packet["id"], "version": version,
                            "restored_from": packet["to_version"], "reviewer": d.get("reviewer", ""),
                            "usable": cap["store_type"] != "skill" or cap["approved"]}}

    # -- the desk ------------------------------------------------------------------------
    def _config(self, cap_id: int) -> Dict[str, Any]:
        return {"configurable": {"thread_id": f"{self.store.store_id()}:rollback:{cap_id}"}}

    def _paused_packet(self, cap_id: int) -> Optional[Dict[str, Any]]:
        snap = self.graph.get_state(self._config(cap_id))
        if snap.next == ("ask",):
            for task in snap.tasks:
                for itr in task.interrupts:
                    return itr.value
        return None

    def propose(self, cap_id: int, to_version: int) -> Dict[str, Any]:
        """Prepare a rollback and pause for a person. Returns the packet, or the outcome if the
        rollback cannot be proposed. Proposing the same rollback again returns its packet; a
        different target, or a capability that has changed, restarts the proposal."""
        cap = self.store.get_capability(cap_id)
        paused = self._paused_packet(cap_id)
        if (paused is not None and cap is not None and paused["to_version"] == to_version
                and paused["current_version"] == cap["version"]):
            return paused
        out = self.graph.invoke({"cap_id": cap_id, "to_version": to_version}, self._config(cap_id))
        if "__interrupt__" in out:
            return out["__interrupt__"][0].value
        return out["outcome"]

    def waiting(self) -> List[int]:
        """Capabilities with a rollback paused for a decision, in id order (read from the
        checkpointer, so right after a restart)."""
        return [c["id"] for c in sorted(self.store.get_capabilities(), key=lambda c: c["id"])
                if self._paused_packet(c["id"]) is not None]

    def decide(self, cap_id: int, confirm: bool, reviewer: str, note: str = "") -> Dict[str, Any]:
        """Give the waiting rollback the person's decision; `confirm=False` cancels it."""
        if self._paused_packet(cap_id) is None:
            return {"status": "not_waiting", "id": cap_id}
        out = self.graph.invoke(
            self._Command(resume={"confirm": confirm, "reviewer": reviewer, "note": note}),
            self._config(cap_id))
        return out["outcome"]

    def history(self, cap_id: int) -> List[Dict[str, Any]]:
        """The checkpointer's record of this capability's rollback runs, oldest first: each
        saved step with the node that runs next and the outcome so far."""
        steps = []
        for snap in self.graph.get_state_history(self._config(cap_id)):
            steps.append({"step": snap.metadata.get("step"), "next": list(snap.next),
                          "to_version": snap.values.get("to_version"),
                          "outcome": (snap.values.get("outcome") or {}).get("status")})
        return list(reversed(steps))
