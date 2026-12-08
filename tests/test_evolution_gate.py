import pytest

from framework.capability_store import CapabilityStore
from framework.distillation import CandidateCapability
from framework.evolution_gate import VerifiedEvolutionGate
from framework.verification import VerificationResult


@pytest.fixture
def store():
    with CapabilityStore() as s:
        yield s


def vr(passed=True, dest="memory", reason="why"):
    c = CandidateCapability(dest, "content", 0.8, 0.7, "sum", [1, 2], {"extra": 1})
    return VerificationResult(c, 0.3, 0.1, 0.05, 0.2, 30, passed, reason)


def test_accept_stores_capability_and_logs(store):
    d = VerifiedEvolutionGate(store).apply([vr()])[0]
    assert d.decision == "ACCEPT" and d.capability_id is not None
    cap = store.get_capability(d.capability_id)
    assert cap["store_type"] == "memory" and cap["content"] == "content"
    assert cap["source_exp_ids"] == [1, 2]
    assert cap["utility_score"] == 0.7
    assert cap["confidence"] == 0.3                 # LCB(ΔU) stored as confidence
    assert cap["metadata"]["summary"] == "sum"
    assert cap["metadata"]["extra"] == 1
    assert cap["metadata"]["ucb_f"] == 0.1
    log = store.get_evolution_log()[0]
    assert (log["decision"], log["candidate_id"]) == ("ACCEPT", d.capability_id)


def test_reject_stores_nothing_and_logs(store):
    d = VerifiedEvolutionGate(store).apply([vr(False, reason="bad")])[0]
    assert d.decision == "REJECT" and d.capability_id is None and d.reason == "bad"
    assert store.get_capabilities() == []
    log = store.get_evolution_log()[0]
    assert (log["decision"], log["candidate_id"], log["reason"]) == ("REJECT", None, "bad")


def test_skills_auto_approved_others_not_when_auto(store):
    ds = VerifiedEvolutionGate(store, skill_approval="auto").apply([vr(dest="skill"), vr(dest="memory"), vr(dest="knowledge")])
    approved = {store.get_capability(d.capability_id)["store_type"]:
                store.get_capability(d.capability_id)["approved"] for d in ds}
    assert approved == {"skill": True, "memory": False, "knowledge": False}
    skill = store.get_capability(ds[0].capability_id)
    assert skill["metadata"]["approval_status"] == "approved"
    assert skill["metadata"]["approval_history"][0]["reviewer"] == "auto"


def test_skills_wait_for_a_human_by_default(store):
    ds = VerifiedEvolutionGate(store).apply([vr(dest="skill"), vr(dest="memory")])
    skill, mem = (store.get_capability(d.capability_id) for d in ds)
    assert not skill["approved"] and skill["metadata"]["approval_status"] == "pending"
    assert [d.pending_approval for d in ds] == [True, False]
    assert "pending human approval" in ds[0].reason
    assert "approval_status" not in mem["metadata"]
    assert [c["id"] for c in store.get_pending_skills()] == [skill["id"]]
    # the decision is ACCEPT (it passed verification); the log says so
    assert store.get_evolution_log()[-1]["decision"] == "ACCEPT"


def test_a_pending_skill_is_not_usable_until_reviewed(store):
    d = VerifiedEvolutionGate(store).apply([vr(dest="skill"), vr(dest="knowledge")])
    skill_id = d[0].capability_id
    assert [c["store_type"] for c in store.get_active_capabilities()] == ["knowledge"]
    store.review_capability(skill_id, True, "dana")
    assert {c["store_type"] for c in store.get_active_capabilities()} == {"knowledge", "skill"}
    assert store.get_pending_skills() == []


def test_invalid_skill_approval_mode(store):
    with pytest.raises(ValueError, match="skill_approval"):
        VerifiedEvolutionGate(store, skill_approval="maybe")


def test_mixed_batch_order_and_counts(store):
    ds = VerifiedEvolutionGate(store).apply([vr(), vr(False), vr()])
    assert [d.decision for d in ds] == ["ACCEPT", "REJECT", "ACCEPT"]
    assert store.summary()["evolutions"] == 3 and len(store.get_capabilities()) == 2


def test_empty_batch(store):
    assert VerifiedEvolutionGate(store).apply([]) == []
