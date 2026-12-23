"""Human approval of pending skills as a LangGraph graph with `interrupt()` and a checkpointer.

Under `skill_approval="human"` an accepted skill waits for a person. This module runs that wait
as a LangGraph graph, so the pause is a real LangGraph interrupt and is saved by a LangGraph
checkpointer: the process can stop, restart and resume the same review.

    START -> prepare --(skill is pending)--> ask --interrupt--> apply -> END
                  \\--(not pending)--> END

  * prepare  reads the skill and builds the review packet: id, version, content, the work types
             it defines, and how many of them the usable capabilities already cover.
  * ask      pauses with `interrupt(packet)` until a person decides. It has no side effects, so
             LangGraph may re-run it on resume.
  * apply    records the decision with `CapabilityStore.review_capability`, so the signed audit
             trail, the reviewer allow-list, the stale-version check and the optional re-check
             rule all apply exactly as before. A refused decision comes back as an outcome with
             an error, and the skill stays pending.

    desk = ReviewDesk(store, SqliteSaver(sqlite3.connect("reviews.db", check_same_thread=False)))
    packet = desk.submit(skill_id)                     # paused; shows the reviewer the packet
    desk.waiting()                                     # skill ids awaiting a decision, after a restart too
    outcome = desk.decide(skill_id, True, "alice", "covers the new type")

What this is and is not: one review thread per skill, one reviewer decision per run. It does not
route reviews to people, notify anyone, or enforce a deadline. `langgraph` and a checkpointer
package are optional dependencies, imported when a desk is built.
"""
from typing import Any, Dict, List, Optional, TypedDict

from .acceptance_probe import types_of
from .benchmark import store_baseline
from .capability_store import RecheckRequired, ReviewerNotAllowed, StaleReview


class ReviewState(TypedDict, total=False):
    cap_id: int
    packet: Dict[str, Any]
    decision: Dict[str, Any]
    outcome: Dict[str, Any]


def _langgraph():
    try:
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Command, interrupt
    except ImportError as e:  # pragma: no cover - exercised only without the package
        raise ImportError("the review desk needs `pip install langgraph`") from e
    return StateGraph, START, END, interrupt, Command


class ReviewDesk:
    """Runs one LangGraph review thread per pending skill, saved by `checkpointer`."""

    def __init__(self, store, checkpointer):
        self.store = store
        StateGraph, START, END, self._interrupt, self._Command = _langgraph()
        g = StateGraph(ReviewState)
        g.add_node("prepare", self._prepare)
        g.add_node("ask", self._ask)
        g.add_node("apply", self._apply)
        g.add_edge(START, "prepare")
        g.add_conditional_edges("prepare", self._route, {"ask": "ask", "end": END})
        g.add_edge("ask", "apply")
        g.add_edge("apply", END)
        self.graph = g.compile(checkpointer=checkpointer)

    # -- nodes ---------------------------------------------------------------------------
    def _prepare(self, state: ReviewState) -> Dict[str, Any]:
        cap = self.store.get_capability(state["cap_id"])
        if cap is None or cap["store_type"] != "skill":
            return {"outcome": {"status": "not_a_skill", "id": state["cap_id"]}, "packet": {}}
        if cap["approved"] or cap["metadata"].get("approval_status") == "rejected":
            return {"outcome": {"status": "not_pending", "id": cap["id"],
                                "approved": cap["approved"]}, "packet": {}}
        usable = types_of("\n".join(c["content"] for c in store_baseline(self.store)()))
        types = types_of(cap["content"])
        packet = {"id": cap["id"], "version": cap["version"], "content": cap["content"],
                  "summary": cap["metadata"].get("summary", ""),
                  "types": sorted(types), "new_vs_usable": sorted(types - usable),
                  "redundant": bool(types) and not (types - usable)}
        return {"packet": packet, "outcome": {}}

    @staticmethod
    def _route(state: ReviewState) -> str:
        return "end" if state.get("outcome") else "ask"

    def _ask(self, state: ReviewState) -> Dict[str, Any]:
        return {"decision": self._interrupt(state["packet"])}

    def _apply(self, state: ReviewState) -> Dict[str, Any]:
        d, packet = state["decision"], state["packet"]
        try:
            cap = self.store.review_capability(
                packet["id"], bool(d["approve"]), d.get("reviewer", ""), d.get("note", ""),
                expected_version=packet["version"],
                require_recheck=bool(d.get("require_recheck")) and bool(d["approve"]))
        except (StaleReview, ReviewerNotAllowed, RecheckRequired, ValueError, KeyError) as e:
            return {"outcome": {"status": "error", "id": packet["id"],
                                "error": type(e).__name__, "message": str(e)}}
        return {"outcome": {"status": "approved" if cap["approved"] else "rejected",
                            "id": packet["id"], "reviewer": d.get("reviewer", "")}}

    # -- the desk ------------------------------------------------------------------------
    def _config(self, cap_id: int) -> Dict[str, Any]:
        return {"configurable": {"thread_id": f"{self.store.store_id()}:skill:{cap_id}"}}

    def _paused_packet(self, cap_id: int) -> Optional[Dict[str, Any]]:
        snap = self.graph.get_state(self._config(cap_id))
        if snap.next == ("ask",):
            for task in snap.tasks:
                for itr in task.interrupts:
                    return itr.value
        return None

    def submit(self, cap_id: int) -> Dict[str, Any]:
        """Start the review and pause for a person. Returns the review packet, or, if there is
        nothing to review, the outcome. Submitting a skill already waiting returns its packet
        again, unless the skill has changed since: then the review restarts on the new version."""
        cap = self.store.get_capability(cap_id)
        paused = self._paused_packet(cap_id)
        if paused is not None and cap is not None and paused.get("version") == cap["version"]:
            return paused
        out = self.graph.invoke({"cap_id": cap_id}, self._config(cap_id))
        if "__interrupt__" in out:
            return out["__interrupt__"][0].value
        return out["outcome"]

    def waiting(self) -> List[int]:
        """Pending skills whose review is paused awaiting a decision, in id order. Read from
        the checkpointer, so it is right after a restart."""
        return [c["id"] for c in sorted(self.store.get_pending_skills(), key=lambda c: c["id"])
                if self._paused_packet(c["id"]) is not None]

    def decide(self, cap_id: int, approve: bool, reviewer: str, note: str = "",
               require_recheck: bool = False) -> Dict[str, Any]:
        """Give the waiting review the person's decision. Returns the outcome."""
        if self._paused_packet(cap_id) is None:
            return {"status": "not_waiting", "id": cap_id}
        out = self.graph.invoke(
            self._Command(resume={"approve": approve, "reviewer": reviewer, "note": note,
                                  "require_recheck": require_recheck}),
            self._config(cap_id))
        return out["outcome"]
