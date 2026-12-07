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


def test_skills_auto_approved_others_not(store):
    ds = VerifiedEvolutionGate(store).apply([vr(dest="skill"), vr(dest="memory"), vr(dest="knowledge")])
    approved = {store.get_capability(d.capability_id)["store_type"]:
                store.get_capability(d.capability_id)["approved"] for d in ds}
    assert approved == {"skill": True, "memory": False, "knowledge": False}


def test_mixed_batch_order_and_counts(store):
    ds = VerifiedEvolutionGate(store).apply([vr(), vr(False), vr()])
    assert [d.decision for d in ds] == ["ACCEPT", "REJECT", "ACCEPT"]
    assert store.summary()["evolutions"] == 3 and len(store.get_capabilities()) == 2


def test_empty_batch(store):
    assert VerifiedEvolutionGate(store).apply([]) == []
