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
    _cap(store, "skill", approved=True)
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
    cid = _cap(store, "skill", approved=True)
    store.update_capability(cid, content="c")            # unchanged content
    assert store.get_capability(cid)["approved"] is True
    store.update_capability(cid, content="changed")
    assert store.get_capability(cid)["approved"] is False


def test_editing_non_skill_content_keeps_approval(store):
    cid = _cap(store, "memory", approved=True)
    store.update_capability(cid, content="changed")
    assert store.get_capability(cid)["approved"] is True


def test_approve_and_revoke(store):
    cid = _cap(store, "skill")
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
