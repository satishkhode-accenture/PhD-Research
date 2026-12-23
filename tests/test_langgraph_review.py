"""Human skill approval as a LangGraph interrupt, saved by a checkpointer (no network)."""
import sqlite3

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from langgraph.checkpoint.sqlite import SqliteSaver                           # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver                         # noqa: E402

from framework.capability_store import CapabilityStore                       # noqa: E402
from framework.langgraph_review import ReviewDesk                             # noqa: E402

SKILL = "ROLE architect | handles: Kelmar"
SKILL2 = "ROLE analyst | handles: Vossen"


def pending(store, content=SKILL):
    return store.store_capability("skill", content, [1], 0.7, 0.8,
                                  metadata={"summary": "s", "approval_status": "pending"})


def saver(path):
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def test_submit_pauses_with_a_review_packet_and_approves_nothing():
    with CapabilityStore() as st:
        sid = pending(st)
        desk = ReviewDesk(st, InMemorySaver())
        packet = desk.submit(sid)
        assert packet["id"] == sid and packet["version"] == 1 and packet["content"] == SKILL
        assert packet["types"] and set(packet["new_vs_usable"]) == set(packet["types"])
        assert packet["redundant"] is False
        assert desk.waiting() == [sid]
        assert st.get_capability(sid)["approved"] is False
        assert st.get_active_capabilities("skill") == []


def test_a_human_approval_resumes_the_graph_and_goes_through_review_capability():
    with CapabilityStore() as st:
        sid = pending(st)
        desk = ReviewDesk(st, InMemorySaver())
        desk.submit(sid)
        out = desk.decide(sid, True, "alice", "covers Kelmar")
        assert out == {"status": "approved", "id": sid, "reviewer": "alice"}
        cap = st.get_capability(sid)
        assert cap["approved"] and cap["metadata"]["approval_status"] == "approved"
        hist = cap["metadata"]["approval_history"]
        assert hist[-1]["reviewer"] == "alice" and hist[-1]["action"] == "approve"
        assert hist[-1]["note"] == "covers Kelmar"
        assert desk.waiting() == []


def test_a_rejection_is_recorded_and_the_skill_stays_unusable():
    with CapabilityStore() as st:
        sid = pending(st)
        desk = ReviewDesk(st, InMemorySaver())
        desk.submit(sid)
        assert desk.decide(sid, False, "bob", "redundant")["status"] == "rejected"
        cap = st.get_capability(sid)
        assert not cap["approved"] and cap["metadata"]["approval_status"] == "rejected"
        assert st.get_active_capabilities("skill") == []


def test_the_pause_survives_a_restart(tmp_path):
    db, ck = tmp_path / "caps.db", tmp_path / "reviews.db"
    with CapabilityStore(str(db)) as st:
        sid = pending(st)
        pending(st, SKILL2)
        ReviewDesk(st, saver(ck)).submit(sid)
    # a new process: new store connection, new saver, new desk
    with CapabilityStore(str(db)) as st:
        desk = ReviewDesk(st, saver(ck))
        assert desk.waiting() == [sid]                       # only the one that was submitted
        assert desk.submit(sid)["id"] == sid                 # the same packet, not a new review
        assert desk.decide(sid, True, "alice")["status"] == "approved"
    with CapabilityStore(str(db)) as st:
        assert st.get_capability(sid)["approved"] is True


def test_submitting_twice_returns_the_same_waiting_packet_without_restarting():
    with CapabilityStore() as st:
        sid = pending(st)
        desk = ReviewDesk(st, InMemorySaver())
        assert desk.submit(sid) == desk.submit(sid)
        assert desk.waiting() == [sid]


def test_a_reviewer_outside_the_allow_list_is_refused_and_the_skill_stays_pending():
    with CapabilityStore() as st:
        st.set_reviewers(["alice"])
        sid = pending(st)
        desk = ReviewDesk(st, InMemorySaver())
        desk.submit(sid)
        out = desk.decide(sid, True, "mallory")
        assert out["status"] == "error" and out["error"] == "ReviewerNotAllowed"
        assert not st.get_capability(sid)["approved"]
        assert [c["id"] for c in st.get_pending_skills()] == [sid]
        desk.submit(sid)                                      # asks again
        assert desk.decide(sid, True, "alice")["status"] == "approved"


def test_a_skill_edited_while_waiting_is_not_approved_on_the_old_packet():
    with CapabilityStore() as st:
        sid = pending(st)
        desk = ReviewDesk(st, InMemorySaver())
        old = desk.submit(sid)
        st.update_capability(sid, content=SKILL + " | also: Vossen")
        out = desk.decide(sid, True, "alice")
        assert out["status"] == "error" and out["error"] == "StaleReview"
        assert not st.get_capability(sid)["approved"]
        new = desk.submit(sid)                                # the review restarts on the new text
        assert new["version"] == old["version"] + 1 and "Vossen" in new["content"]
        assert desk.decide(sid, True, "alice")["status"] == "approved"


def test_require_recheck_is_enforced_when_the_reviewer_asks_for_it():
    with CapabilityStore() as st:
        sid = pending(st)
        desk = ReviewDesk(st, InMemorySaver())
        desk.submit(sid)
        out = desk.decide(sid, True, "alice", require_recheck=True)
        assert out["status"] == "error" and out["error"] == "RecheckRequired"
        assert not st.get_capability(sid)["approved"]


def test_a_redundant_skill_is_flagged_in_the_packet():
    with CapabilityStore() as st:
        first = pending(st)
        ReviewDesk(st, InMemorySaver()).submit(first)
        st.review_capability(first, True, "alice")
        dup = pending(st, SKILL)                              # defines the same type again
        packet = ReviewDesk(st, InMemorySaver()).submit(dup)
        assert packet["redundant"] is True and packet["new_vs_usable"] == []


def test_nothing_to_review_returns_an_outcome_and_deciding_on_nothing_is_refused():
    with CapabilityStore() as st:
        mem = st.store_capability("memory", "a fact", [], 0.5, 0.5, approved=True)
        sid = pending(st)
        st.review_capability(sid, True, "alice")
        desk = ReviewDesk(st, InMemorySaver())
        assert desk.submit(mem)["status"] == "not_a_skill"
        assert desk.submit(sid)["status"] == "not_pending"
        assert desk.decide(sid, True, "alice")["status"] == "not_waiting"
        assert desk.decide(999, True, "alice")["status"] == "not_waiting"
