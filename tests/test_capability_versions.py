"""Version snapshots and rollback in the capability store."""
import sqlite3

import pytest

from framework.capability_store import (CapabilityStore, ReviewerNotAllowed, StaleReview)

V1, V2 = "ROLE architect | handles: Kelmar", "ROLE architect | handles: Kelmar, Vossen"


def approved_skill(st, content=V1):
    sid = st.store_capability("skill", content, [1], 0.7, 0.8,
                              metadata={"summary": "s", "approval_status": "pending"})
    st.review_capability(sid, True, "alice", "ok")
    return sid


def test_create_and_edit_each_write_a_snapshot():
    with CapabilityStore() as st:
        sid = approved_skill(st)
        st.update_capability(sid, content=V2)
        vs = st.get_versions(sid)
        assert [(v["version"], v["content"], v["reason"]) for v in vs] == \
               [(1, V1, "created"), (2, V2, "edited")]
        assert vs[0]["approved"] is True         # v1 was approved after it was stored


def test_a_review_is_recorded_on_the_versions_snapshot():
    with CapabilityStore() as st:
        sid = approved_skill(st)
        assert [v["approved"] for v in st.get_versions(sid)] == [True]
        st.update_capability(sid, content=V2)                  # v2 is pending
        assert [v["approved"] for v in st.get_versions(sid)] == [True, False]
        st.review_capability(sid, False, "alice", "no")
        assert [v["approved"] for v in st.get_versions(sid)] == [True, False]


def test_rolling_back_to_an_approved_skill_version_is_usable_at_once_and_signed():
    with CapabilityStore(approval_key="k") as st:
        sid = approved_skill(st)
        st.update_capability(sid, content=V2)                  # v2: pending
        st.review_capability(sid, True, "alice", "ok v2")
        assert st.get_active_capabilities("skill")[0]["content"] == V2
        v = st.rollback_capability(sid, 1, "bob", "v2 broke Kelmar tasks")
        cap = st.get_capability(sid)
        assert v == 3 and cap["version"] == 3 and cap["content"] == V1
        assert cap["approved"] is True and cap["metadata"]["approval_status"] == "approved"
        assert [c["content"] for c in st.get_active_capabilities("skill")] == [V1]
        assert st.verify_approvals() == []                     # the new approval verifies
        last = cap["metadata"]["approval_history"][-1]
        assert last["reviewer"] == "bob" and "rollback to v1" in last["note"]
        assert cap["metadata"]["rollback_history"][-1]["to_version"] == 1
        assert [x["version"] for x in st.get_versions(sid)] == [1, 2, 3]   # history not rewritten


def test_rolling_back_to_a_version_never_approved_leaves_the_skill_pending():
    with CapabilityStore() as st:
        sid = st.store_capability("skill", V1, [1], 0.7, 0.8,
                                  metadata={"summary": "s", "approval_status": "pending"})
        st.update_capability(sid, content=V2)                  # v1 was never approved
        st.rollback_capability(sid, 1, "bob", "undo")
        cap = st.get_capability(sid)
        assert cap["content"] == V1 and cap["approved"] is False
        assert cap["metadata"]["approval_status"] == "pending"
        assert st.get_active_capabilities("skill") == []


def test_rolling_back_a_memory_restores_the_text_and_keeps_it_usable():
    with CapabilityStore() as st:
        mem = st.store_capability("memory", "fact one", [], 0.5, 0.5, approved=True)
        st.update_capability(mem, content="fact two")
        assert st.rollback_capability(mem, 1, "bob", "wrong fact") == 3
        cap = st.get_capability(mem)
        assert cap["content"] == "fact one" and cap["approved"] is True


def test_rollback_checks_the_reviewer_the_version_and_staleness():
    with CapabilityStore() as st:
        sid = approved_skill(st)
        st.update_capability(sid, content=V2)
        with pytest.raises(ValueError):
            st.rollback_capability(sid, 1, "  ")
        with pytest.raises(ValueError):
            st.rollback_capability(sid, 1, "auto")
        with pytest.raises(KeyError):
            st.rollback_capability(sid, 9, "bob")
        with pytest.raises(ValueError):
            st.rollback_capability(sid, 2, "bob")              # already current
        with pytest.raises(StaleReview):
            st.rollback_capability(sid, 1, "bob", expected_version=1)
        st.set_reviewers(["alice"])
        with pytest.raises(ReviewerNotAllowed):
            st.rollback_capability(sid, 1, "bob")
        assert st.get_capability(sid)["version"] == 2


def test_the_rollback_history_cannot_be_forged_through_metadata():
    with CapabilityStore() as st:
        sid = approved_skill(st)
        with pytest.raises(ValueError):
            st.update_capability(sid, metadata={"rollback_history": []})


def test_a_database_without_snapshots_shows_its_live_row_as_the_only_version(tmp_path):
    db = tmp_path / "old.db"
    with CapabilityStore(str(db)) as st:
        sid = approved_skill(st)
    c = sqlite3.connect(str(db))
    c.execute("DELETE FROM capability_versions")
    c.commit()
    c.close()
    with CapabilityStore(str(db)) as st:
        vs = st.get_versions(sid)
        assert len(vs) == 1 and vs[0]["reason"] == "no snapshot" and vs[0]["content"] == V1
