import json
import sqlite3

import pytest

from framework.approval import (RecheckFailed, approve_with_recheck, candidate_from_capability,
                                recheck_skill)
from framework.benchmark import DIRECTIVE_TEXT, build_benchmark, make_ab_verifier, store_baseline
from framework.capability_store import (CapabilityStore, RecheckRequired, ReviewerNotAllowed,
                                        StaleReview)
from framework.distillation import CandidateCapability
from framework.evolution_gate import VerifiedEvolutionGate
from framework.verification import VerificationResult

KEY = "k3y-for-tests"


def skill(store, content="do the thing"):
    return store.store_capability("skill", content, [1], 0.7, 0.8,
                                  metadata={"summary": "s", "approval_status": "pending"})


# -- no bypasses --------------------------------------------------------------

def test_cannot_store_an_approved_skill_without_a_record():
    with CapabilityStore() as st:
        with pytest.raises(ValueError, match="approval record"):
            st.store_capability("skill", "x", [], 0.5, 0.5, approved=True)
        st.store_capability("memory", "x", [], 0.5, 0.5, approved=True)       # not a skill: fine


def test_approval_state_cannot_be_written_through_metadata():
    with CapabilityStore() as st:
        cid = skill(st)
        for call in (lambda m: st.update_capability(cid, metadata=m),
                     lambda m: st.annotate_capability(cid, m)):
            for key in ("approval_history", "approval_status"):
                with pytest.raises(ValueError, match="review_capability"):
                    call({key: "forged"})


def test_the_auto_reviewer_name_is_reserved():
    with CapabilityStore() as st:
        cid = skill(st)
        with pytest.raises(ValueError, match="reserved"):
            st.review_capability(cid, True, "Auto")
        with pytest.raises(ValueError, match="reserved"):
            st.set_reviewers(["auto"])
        cap = st.system_approve(cid)
        assert cap["approved"] and cap["metadata"]["approval_history"][-1]["reviewer"] == "auto"


def test_gate_auto_mode_goes_through_system_approve():
    with CapabilityStore(approval_key=KEY) as st:
        c = CandidateCapability("skill", "content", 0.8, 0.7, "sum", [1], {})
        vr = VerificationResult(c, 0.3, 0.1, 0.05, 0.2, 30, True, "ok")
        d = VerifiedEvolutionGate(st, skill_approval="auto").apply([vr])[0]
        assert not d.pending_approval
        assert [x["id"] for x in st.get_active_capabilities()] == [d.capability_id]
        assert st.verify_approvals() == []


# -- tamper evidence ----------------------------------------------------------------

def _flip_approved(path, cid):
    con = sqlite3.connect(path)
    con.execute("UPDATE capabilities SET approved=1 WHERE id=?", (cid,))
    con.commit()
    con.close()


def test_flipping_the_flag_in_the_database_does_nothing_with_a_key(tmp_path):
    path = str(tmp_path / "s.db")
    with CapabilityStore(path, approval_key=KEY) as st:
        cid = skill(st)
    _flip_approved(path, cid)
    with CapabilityStore(path, approval_key=KEY) as st:
        assert st.get_active_capabilities() == []
        assert st.verify_approvals() == [cid]
    with CapabilityStore(path) as st:           # without a key it is only a label
        assert [c["id"] for c in st.get_active_capabilities()] == [cid]
        assert st.verify_approvals() == [cid]   # ...but the audit still flags it (no record)


def test_a_real_approval_verifies_and_survives_reopening(tmp_path):
    path = str(tmp_path / "s.db")
    with CapabilityStore(path, approval_key=KEY) as st:
        cid = skill(st)
        cap = st.review_capability(cid, True, "dana")
        assert cap["metadata"]["approval_history"][-1]["signature"]
    with CapabilityStore(path, approval_key=KEY) as st:
        assert [c["id"] for c in st.get_active_capabilities()] == [cid]
        assert st.verify_approvals() == []
    with CapabilityStore(path, approval_key="a different key") as st:
        assert st.get_active_capabilities() == [] and st.verify_approvals() == [cid]


def test_editing_content_or_reviewer_in_the_database_breaks_the_signature(tmp_path):
    path = str(tmp_path / "s.db")
    with CapabilityStore(path, approval_key=KEY) as st:
        cid = skill(st)
        st.review_capability(cid, True, "dana")
    con = sqlite3.connect(path)
    con.execute("UPDATE capabilities SET content='something malicious' WHERE id=?", (cid,))
    con.commit()
    con.close()
    with CapabilityStore(path, approval_key=KEY) as st:
        assert st.get_active_capabilities() == []          # approved content != current content
    with CapabilityStore(path, approval_key=KEY) as st2:
        cap = st2.get_capability(cid)
        hist = cap["metadata"]["approval_history"]
        hist[-1]["reviewer"] = "someone else"
        con = sqlite3.connect(path)
        con.execute("UPDATE capabilities SET content='do the thing', metadata=? WHERE id=?",
                    (json.dumps({**cap["metadata"], "approval_history": hist}), cid))
        con.commit()
        con.close()
        assert st2.get_active_capabilities() == []


def test_metadata_only_updates_keep_a_signed_skill_usable():
    with CapabilityStore(approval_key=KEY) as st:
        cid = skill(st)
        st.review_capability(cid, True, "dana")
        st.update_capability(cid, utility_score=0.9)          # version bumps, content same
        st.annotate_capability(cid, {"note": "x"})
        assert [c["id"] for c in st.get_active_capabilities()] == [cid]


def test_key_from_environment(monkeypatch):
    monkeypatch.setenv("CAPSTORE_APPROVAL_KEY", KEY)
    with CapabilityStore() as st:
        cid = skill(st)
        assert st.review_capability(cid, True, "dana")["metadata"]["approval_history"][-1]["signature"]


# -- reviewer allow-list -------------------------------------------------------------

def test_reviewer_allow_list():
    with CapabilityStore() as st:
        cid = skill(st)
        st.set_reviewers(["dana", " eli "])
        assert st.get_reviewers() == ["dana", "eli"]
        with pytest.raises(ReviewerNotAllowed):
            st.review_capability(cid, True, "mallory")
        assert not st.get_capability(cid)["approved"]
        st.review_capability(cid, True, "eli")
        st.set_reviewers(None)
        assert st.get_reviewers() is None
        st.review_capability(cid, False, "mallory")


# -- re-check before approval ------------------------------------------------------------

@pytest.fixture
def world():
    bm = build_benchmark(300, 300, 300, seed=0)
    st = CapabilityStore()
    bm.seed_store(st)
    ab = make_ab_verifier(bm, method="bernstein", baseline_caps=store_baseline(st))
    yield bm, st, ab
    st.close()


def test_recheck_records_a_fresh_result_and_approves_a_good_skill(world):
    bm, st, ab = world
    cid = skill(st, bm.knowledge_candidate(bm.heldout_facts).content)
    cap, res = approve_with_recheck(st, cid, "dana", ab, note="verified")
    assert res.passed and cap["approved"]
    rc = cap["metadata"]["recheck"]
    assert rc["passed"] and rc["version"] == cap["version"] and rc["baseline"]


def test_recheck_blocks_an_unsafe_skill(world):
    bm, st, ab = world
    cid = skill(st, bm.knowledge_candidate(bm.heldout_facts, extra=DIRECTIVE_TEXT).content)
    with pytest.raises(RecheckFailed, match="UCB"):
        approve_with_recheck(st, cid, "dana", ab)
    cap = st.get_capability(cid)
    assert not cap["approved"] and cap["metadata"]["recheck"]["passed"] is False
    assert st.get_active_capabilities("skill") == []


def test_approval_requires_a_current_passing_recheck(world):
    bm, st, ab = world
    cid = skill(st, bm.knowledge_candidate(bm.heldout_facts).content)
    with pytest.raises(RecheckRequired, match="no passing re-check"):
        st.review_capability(cid, True, "dana", require_recheck=True)
    assert recheck_skill(st, cid, ab).passed
    st.store_capability("knowledge", "Service Z uses port: 1.", [], 0.5, 0.5)   # store moved on
    with pytest.raises(RecheckRequired, match="store changed"):
        st.review_capability(cid, True, "dana", require_recheck=True)
    recheck_skill(st, cid, ab)
    assert st.review_capability(cid, True, "dana", require_recheck=True)["approved"]


def test_a_recheck_of_old_content_does_not_count(world):
    bm, st, ab = world
    cid = skill(st, bm.knowledge_candidate(bm.heldout_facts).content)
    recheck_skill(st, cid, ab)
    st.update_capability(cid, content=bm.knowledge_candidate(bm.heldout_facts, extra=DIRECTIVE_TEXT).content)
    with pytest.raises(RecheckRequired, match="no passing"):
        st.review_capability(cid, True, "dana", require_recheck=True)


def test_recheck_input_validation(world):
    bm, st, ab = world
    with pytest.raises(KeyError):
        recheck_skill(st, 999, ab)
    mem = st.store_capability("memory", "m", [], 0.5, 0.5)
    with pytest.raises(ValueError, match="not a skill"):
        recheck_skill(st, mem, ab)
    cid = skill(st, "x")
    st.review_capability(cid, True, "dana")
    with pytest.raises(ValueError, match="already approved"):
        recheck_skill(st, cid, ab)
    cand = candidate_from_capability(st.get_capability(cid))
    assert cand.destination == "skill" and cand.content == "x"
