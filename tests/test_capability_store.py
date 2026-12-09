"""Tests for framework.capability_store.CapabilityStore."""
import threading

import pytest

from framework.capability_store import CapabilityStore


@pytest.fixture
def store():
    with CapabilityStore() as s:
        yield s


def _cap(store, store_type="memory", **kw):
    args = dict(store_type=store_type, content="c", source_exp_ids=[1],
                utility_score=0.5, confidence=0.6)
    args.update(kw)
    return store.store_capability(**args)


# -- Experiences -------------------------------------------------------------

def test_store_and_get_experiences_newest_first(store):
    a = store.store_experience("t1", "a", "o", 0.1)
    b = store.store_experience("t2", "a", "o", 0.2, "high")
    rows = store.get_experiences()
    assert [r["id"] for r in rows] == [b, a]
    assert rows[0]["utility_class"] == "high"
    assert rows[1]["utility_class"] is None


def test_get_experiences_limit_and_class_filter(store):
    for i in range(5):
        store.store_experience(f"t{i}", "a", "o", 0.0, "high" if i % 2 else "low")
    assert len(store.get_experiences(limit=2)) == 2
    assert {r["utility_class"] for r in store.get_experiences(utility_class="high")} == {"high"}
    assert len(store.get_experiences(utility_class="high")) == 2
    assert store.get_experiences(utility_class="nope") == []


# -- Capabilities ------------------------------------------------------------

def test_store_capability_roundtrip(store):
    cid = _cap(store, "knowledge", content="fact", source_exp_ids=[1, 2],
               metadata={"k": "v"})
    cap = store.get_capability(cid)
    assert cap["store_type"] == "knowledge"
    assert cap["content"] == "fact"
    assert cap["source_exp_ids"] == [1, 2]
    assert cap["metadata"] == {"k": "v"}
    assert cap["version"] == 1
    assert cap["approved"] is False


def test_get_capability_missing_returns_none(store):
    assert store.get_capability(999) is None


def test_invalid_store_type_rejected(store):
    with pytest.raises(ValueError):
        _cap(store, "bogus")
    with pytest.raises(ValueError):
        store.get_capabilities(store_type="bogus")


def test_get_capabilities_filters(store):
    _cap(store, "memory")
    store.review_capability(_cap(store, "skill"), True, "dana")
    _cap(store, "skill")
    assert len(store.get_capabilities()) == 3
    assert len(store.get_capabilities("skill")) == 2
    approved = store.get_capabilities("skill", approved_only=True)
    assert len(approved) == 1 and approved[0]["approved"] is True
    assert len(store.get_capabilities(approved_only=True)) == 1


def test_get_capabilities_ordered_by_updated_desc(store):
    a = _cap(store)
    b = _cap(store)
    assert [c["id"] for c in store.get_capabilities()] == [b, a]
    store.update_capability(a, content="new")
    assert [c["id"] for c in store.get_capabilities()] == [a, b]


def test_update_bumps_version_and_merges_metadata(store):
    cid = _cap(store, metadata={"a": 1})
    assert store.update_capability(cid, metadata={"b": 2}, confidence=0.9) == 2
    cap = store.get_capability(cid)
    assert cap["metadata"] == {"a": 1, "b": 2}
    assert cap["confidence"] == 0.9
    assert cap["utility_score"] == 0.5      # untouched
    assert cap["content"] == "c"            # untouched
    assert store.update_capability(cid, utility_score=0.1) == 3


def test_update_missing_raises(store):
    with pytest.raises(KeyError):
        store.update_capability(123, content="x")


def test_editing_skill_content_resets_approval(store):
    cid = _cap(store, "skill")
    store.review_capability(cid, True, "dana")
    store.update_capability(cid, content="c")            # unchanged content
    assert store.get_capability(cid)["approved"] is True
    store.update_capability(cid, content="changed")
    assert store.get_capability(cid)["approved"] is False


def test_editing_non_skill_content_keeps_approval(store):
    cid = _cap(store, "memory", approved=True)
    store.update_capability(cid, content="changed")
    assert store.get_capability(cid)["approved"] is True


def test_approve_and_revoke_a_skill_go_through_review(store):
    cid = _cap(store, "skill")
    with pytest.raises(ValueError, match="named reviewer"):
        store.approve_capability(cid)                       # no anonymous approvals
    store.approve_capability(cid, "dana", note="ok")
    cap = store.get_capability(cid)
    assert cap["approved"] and cap["metadata"]["approval_history"][-1]["reviewer"] == "dana"
    store.revoke_approval(cid, "eli", note="regressed")
    cap = store.get_capability(cid)
    assert not cap["approved"] and cap["metadata"]["approval_history"][-1]["action"] == "reject"


def test_approve_and_revoke_other_types_just_set_the_flag(store):
    cid = _cap(store, "memory")
    store.approve_capability(cid)
    assert store.get_capability(cid)["approved"] is True
    store.revoke_approval(cid)
    assert store.get_capability(cid)["approved"] is False


def test_approve_revoke_missing_raise(store):
    with pytest.raises(KeyError):
        store.approve_capability(1)
    with pytest.raises(KeyError):
        store.revoke_approval(1)


def test_delete_capability(store):
    cid = _cap(store)
    assert store.delete_capability(cid) is True
    assert store.get_capability(cid) is None
    assert store.delete_capability(cid) is False


# -- Evolution log -----------------------------------------------------------

def test_evolution_log_roundtrip_newest_first(store):
    store.log_evolution(1, "ACCEPT", 0.3, 0.1, 0.1, 0.1, "good")
    store.log_evolution(None, "REJECT", -0.1, 0.9, 0.2, 0.3, "bad")
    log = store.get_evolution_log()
    assert [r["decision"] for r in log] == ["REJECT", "ACCEPT"]
    assert log[0]["candidate_id"] is None
    assert log[1]["lcb_delta_u"] == pytest.approx(0.3)
    assert log[1]["reason"] == "good"


# -- Summary / lifecycle -----------------------------------------------------

def test_summary_counts(store):
    assert store.summary() == {"memory": 0, "knowledge": 0, "skill": 0,
                               "experiences": 0, "evolutions": 0}
    _cap(store, "memory"); _cap(store, "skill"); _cap(store, "skill")
    store.store_experience("t", "a", "o", 1.0)
    store.log_evolution(1, "ACCEPT", 0, 0, 0, 0, "r")
    assert store.summary() == {"memory": 1, "knowledge": 0, "skill": 2,
                               "experiences": 1, "evolutions": 1}


def test_persists_to_file(tmp_path):
    path = str(tmp_path / "caps.db")
    with CapabilityStore(path) as s:
        cid = _cap(s, content="persisted")
    with CapabilityStore(path) as s:
        assert s.get_capability(cid)["content"] == "persisted"


def test_concurrent_writes(store):
    def work():
        for _ in range(25):
            store.store_experience("t", "a", "o", 0.0)
    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert store.summary()["experiences"] == 100


def test_close_prevents_further_use():
    s = CapabilityStore()
    s.close()
    with pytest.raises(Exception):
        s.summary()


# -- human review of skills --------------------------------------------------------

from framework.capability_store import StaleReview


def _pending_skill(store, content="do the thing"):
    cid = store.store_capability("skill", content, [], 0.8, 0.5,
                                 metadata={"approval_status": "pending"})
    return cid


def test_review_approve_records_an_audit_trail(store):
    cid = _pending_skill(store)
    cap = store.review_capability(cid, True, " dana ", note="looks right", expected_version=1)
    assert cap["approved"] and cap["metadata"]["approval_status"] == "approved"
    h = cap["metadata"]["approval_history"][-1]
    assert (h["action"], h["reviewer"], h["note"], h["version"]) == ("approve", "dana", "looks right", 1)


def test_review_reject_hides_it_from_the_queue(store):
    cid = _pending_skill(store)
    assert [c["id"] for c in store.get_pending_skills()] == [cid]
    cap = store.review_capability(cid, False, "dana", note="too broad")
    assert not cap["approved"] and cap["metadata"]["approval_status"] == "rejected"
    assert store.get_pending_skills() == []
    assert store.get_active_capabilities() == []


def test_rejecting_an_approved_skill_revokes_it(store):
    cid = _pending_skill(store)
    store.review_capability(cid, True, "dana")
    store.review_capability(cid, False, "eli", note="regressed")
    assert not store.get_capability(cid)["approved"]
    assert len(store.get_capability(cid)["metadata"]["approval_history"]) == 2


def test_review_needs_a_named_reviewer_and_a_skill(store):
    cid = _pending_skill(store)
    for bad in ("", "   ", None):
        with pytest.raises(ValueError, match="named reviewer"):
            store.review_capability(cid, True, bad)
    mem = _cap(store, "memory")
    with pytest.raises(ValueError, match="only skills"):
        store.review_capability(mem, True, "dana")
    with pytest.raises(KeyError):
        store.review_capability(999, True, "dana")
    assert not store.get_capability(cid)["approved"]


def test_review_of_a_changed_skill_is_refused(store):
    cid = _pending_skill(store)
    store.update_capability(cid, content="do something else entirely")    # version 2
    with pytest.raises(StaleReview, match="version 2"):
        store.review_capability(cid, True, "dana", expected_version=1)
    assert not store.get_capability(cid)["approved"]
    store.review_capability(cid, True, "dana", expected_version=2)
    assert store.get_capability(cid)["approved"]


def test_editing_an_approved_skill_sends_it_back_to_the_queue(store):
    cid = _pending_skill(store)
    store.review_capability(cid, True, "dana")
    store.update_capability(cid, content="changed")
    cap = store.get_capability(cid)
    assert not cap["approved"] and cap["metadata"]["approval_status"] == "pending"
    assert [c["id"] for c in store.get_pending_skills()] == [cid]
    assert cap["metadata"]["approval_history"][0]["reviewer"] == "dana"   # history kept


def test_active_capabilities_filter(store):
    mem = _cap(store, "memory")
    know = _cap(store, "knowledge")
    sk = _pending_skill(store)
    assert {c["id"] for c in store.get_active_capabilities()} == {mem, know}
    assert [c["id"] for c in store.get_active_capabilities("skill")] == []
    store.review_capability(sk, True, "dana")
    assert [c["id"] for c in store.get_active_capabilities("skill")] == [sk]


def test_recency_order_does_not_depend_on_clock_resolution(store, monkeypatch):
    """A coarse clock (Windows before Python 3.13 ticks every ~15 ms) returns the same
    time for back-to-back writes; ordering must still follow the order of the writes."""
    from framework import capability_store as cs
    monkeypatch.setattr(cs.time, "time", lambda: 1_000_000.0)    # a frozen clock
    a, b = _cap(store), _cap(store)
    assert [c["id"] for c in store.get_capabilities()] == [b, a]
    store.update_capability(a, content="new")
    assert [c["id"] for c in store.get_capabilities()] == [a, b]
    stamps = [store.get_capability(i)["updated_at"] for i in (a, b)]
    assert len(set(stamps)) == 2 and all(s >= 1_000_000.0 for s in stamps)
