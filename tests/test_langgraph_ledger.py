"""The evidence ledger and the LangGraph rollback desk (no network)."""
import sqlite3

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from langgraph.checkpoint.memory import InMemorySaver                         # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver                           # noqa: E402

from framework.capability_store import CapabilityStore                       # noqa: E402
from framework.langgraph_ledger import RollbackDesk, evidence_ledger         # noqa: E402

V1, V2 = "ROLE architect | handles: Kelmar", "ROLE architect | handles: Kelmar, Vossen"


def live_skill(st):
    """v1 approved, then edited to v2 and approved: the state a rollback is for."""
    sid = st.store_capability("skill", V1, [1], 0.7, 0.8,
                              metadata={"summary": "s", "approval_status": "pending"})
    st.log_evolution(sid, "ACCEPT", 0.12, 0.01, 0.02, 0.0, "passed")
    st.review_capability(sid, True, "alice", "ok v1")
    st.update_capability(sid, content=V2)
    st.review_capability(sid, True, "alice", "ok v2")
    return sid


def saver(path):
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def test_the_ledger_lists_gate_versions_reviews_and_rollbacks_in_order():
    with CapabilityStore() as st:
        sid = live_skill(st)
        st.log_evolution(None, "REJECT", -0.1, 0.5, 0.5, 0.0, "failed")
        st.rollback_capability(sid, 1, "bob", "v2 broke Kelmar")
        led = evidence_ledger(st, sid)
        kinds = [e["kind"] for e in led]
        assert kinds.count("gate_accept") == 1 and kinds.count("version") == 3
        assert kinds.count("review") == 3 and kinds.count("rollback") == 1
        assert all(e["capability_id"] == sid for e in led)
        assert [e["at"] for e in led] == sorted(e["at"] for e in led)
        accept = next(e for e in led if e["kind"] == "gate_accept")
        assert accept["lcb_delta_u"] == 0.12 and accept["reason"] == "passed"
        rb = next(e for e in led if e["kind"] == "rollback")
        assert (rb["from_version"], rb["to_version"], rb["reviewer"]) == (2, 1, "bob")
        # the unscoped ledger also carries the gate's rejection, which belongs to no capability
        assert any(e["kind"] == "gate_reject" for e in evidence_ledger(st))
        assert not any(e["kind"] == "gate_reject" for e in led)


def test_propose_pauses_with_both_texts_and_changes_nothing():
    with CapabilityStore() as st:
        sid = live_skill(st)
        desk = RollbackDesk(st, InMemorySaver())
        packet = desk.propose(sid, 1)
        assert packet["current_version"] == 2 and packet["to_version"] == 1
        assert packet["current_content"] == V2 and packet["restore_content"] == V1
        assert packet["restored_usable_at_once"] is True
        assert [v["version"] for v in packet["versions"]] == [1, 2]
        assert desk.waiting() == [sid]
        assert st.get_capability(sid)["content"] == V2 and st.get_capability(sid)["version"] == 2


def test_confirming_restores_the_old_version_and_records_it_in_the_ledger():
    with CapabilityStore() as st:
        sid = live_skill(st)
        desk = RollbackDesk(st, InMemorySaver())
        desk.propose(sid, 1)
        out = desk.decide(sid, True, "bob", "v2 broke Kelmar")
        assert out == {"status": "rolled_back", "id": sid, "version": 3, "restored_from": 1,
                       "reviewer": "bob", "usable": True}
        assert [c["content"] for c in st.get_active_capabilities("skill")] == [V1]
        assert any(e["kind"] == "rollback" and e["note"] == "v2 broke Kelmar"
                   for e in evidence_ledger(st, sid))
        assert desk.waiting() == []


def test_cancelling_changes_nothing():
    with CapabilityStore() as st:
        sid = live_skill(st)
        desk = RollbackDesk(st, InMemorySaver())
        desk.propose(sid, 1)
        assert desk.decide(sid, False, "bob")["status"] == "cancelled"
        assert st.get_capability(sid)["version"] == 2 and st.get_capability(sid)["content"] == V2


def test_the_pause_survives_a_restart(tmp_path):
    db, ck = tmp_path / "caps.db", tmp_path / "rollbacks.db"
    with CapabilityStore(str(db)) as st:
        sid = live_skill(st)
        RollbackDesk(st, saver(ck)).propose(sid, 1)
    with CapabilityStore(str(db)) as st:
        desk = RollbackDesk(st, saver(ck))
        assert desk.waiting() == [sid]
        assert desk.propose(sid, 1)["to_version"] == 1        # the same packet
        assert desk.decide(sid, True, "bob")["status"] == "rolled_back"
    with CapabilityStore(str(db)) as st:
        assert st.get_capability(sid)["content"] == V1


def test_refusals_leave_the_capability_as_it_was():
    with CapabilityStore() as st:
        st.set_reviewers(["alice"])
        sid = live_skill(st)
        desk = RollbackDesk(st, InMemorySaver())
        desk.propose(sid, 1)
        out = desk.decide(sid, True, "mallory")
        assert out["status"] == "error" and out["error"] == "ReviewerNotAllowed"
        assert st.get_capability(sid)["version"] == 2


def test_a_capability_edited_while_the_rollback_waits_is_not_rolled_back_on_the_old_packet():
    with CapabilityStore() as st:
        sid = live_skill(st)
        desk = RollbackDesk(st, InMemorySaver())
        old = desk.propose(sid, 1)
        st.update_capability(sid, content=V2 + " | more")      # v3
        out = desk.decide(sid, True, "alice")
        assert out["status"] == "error" and out["error"] == "StaleReview"
        new = desk.propose(sid, 1)                            # restarts on the new state
        assert new["current_version"] == old["current_version"] + 1


def test_proposals_that_cannot_run_return_an_outcome():
    with CapabilityStore() as st:
        sid = live_skill(st)
        desk = RollbackDesk(st, InMemorySaver())
        assert desk.propose(999, 1)["status"] == "not_found"
        assert desk.propose(sid, 9)["status"] == "no_such_version"
        assert desk.propose(sid, 2)["status"] == "already_current"
        assert desk.decide(sid, True, "alice")["status"] == "not_waiting"


def test_the_checkpointer_keeps_a_history_of_each_rollback_run():
    with CapabilityStore() as st:
        sid = live_skill(st)
        desk = RollbackDesk(st, InMemorySaver())
        assert desk.history(sid) == []
        desk.propose(sid, 1)
        desk.decide(sid, True, "bob", "undo")
        hist = desk.history(sid)
        assert hist and hist[-1]["outcome"] == "rolled_back" and hist[-1]["next"] == []
        assert any(h["next"] == ["ask"] for h in hist)         # it was paused for a person
        assert [h["step"] for h in hist] == sorted(h["step"] for h in hist)
