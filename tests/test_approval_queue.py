"""De-duplicating the human-approval queue."""
import pytest

from framework.approval_queue import (SimulatedReviewer, describe, next_to_review, queue_report)
from framework.capability_store import CapabilityStore


def pending(store, content):
    cid = store.store_capability("skill", content, [], 0.8, 0.8,
                                 metadata={"approval_status": "pending"})
    return cid


def usable(store, content):
    cid = store.store_capability("skill", content, [], 0.8, 0.8)
    store.system_approve(cid)
    return cid


ROLE = "ROLE r | handles: {}"


def test_report_marks_what_is_already_usable_and_what_an_earlier_pending_skill_covers():
    with CapabilityStore() as st:
        usable(st, ROLE.format("a"))
        p1 = pending(st, ROLE.format("a, b"))
        p2 = pending(st, ROLE.format("b, c"))
        r1, r2 = queue_report(st)
        assert (r1.id, r2.id) == (p1, p2)
        assert r1.new_vs_usable == {"b"} and r1.new_vs_earlier == {"b"}
        assert r2.new_vs_usable == {"b", "c"} and r2.new_vs_earlier == {"c"}
        assert not r1.redundant and "adds 1 of 2" in describe(r1)


def test_a_skill_adding_nothing_is_redundant():
    with CapabilityStore() as st:
        usable(st, ROLE.format("a, b"))
        pending(st, ROLE.format("b"))
        (item,) = queue_report(st)
        assert item.redundant and "adds nothing new" in describe(item)


def test_next_to_review_takes_the_most_new_types():
    with CapabilityStore() as st:
        pending(st, ROLE.format("a"))
        big = pending(st, ROLE.format("b, c, d"))
        assert next_to_review(queue_report(st)).id == big


def test_approve_all_approves_everything_in_the_queue():
    with CapabilityStore() as st:
        pending(st, ROLE.format("a, b"))
        pending(st, ROLE.format("a, b"))
        got = SimulatedReviewer(st, "approve_all").review()
        assert (got.read, got.approved, got.rejected) == (2, 2, 0)
        assert st.get_pending_skills() == []


def test_dedupe_approves_new_coverage_and_rejects_the_repeats_with_a_reason():
    with CapabilityStore() as st:
        a = pending(st, ROLE.format("a, b"))
        b = pending(st, ROLE.format("a, b"))      # exact repeat
        c = pending(st, ROLE.format("c"))
        got = SimulatedReviewer(st, "dedupe").review()
        assert (got.read, got.approved, got.rejected) == (2, 2, 1)
        assert st.get_capability(a)["approved"] and st.get_capability(c)["approved"]
        rej = st.get_capability(b)
        assert not rej["approved"] and rej["metadata"]["approval_status"] == "rejected"
        assert "redundant" in rej["metadata"]["approval_history"][-1]["note"]
        assert st.get_pending_skills() == []


def test_dedupe_never_rejects_a_skill_that_adds_a_type():
    with CapabilityStore() as st:
        usable(st, ROLE.format("a"))
        p = pending(st, ROLE.format("a, z"))
        got = SimulatedReviewer(st, "dedupe").review()
        assert got.approved == 1 and got.rejected == 0 and st.get_capability(p)["approved"]


def test_unknown_policy_is_refused():
    with CapabilityStore() as st:
        with pytest.raises(ValueError):
            SimulatedReviewer(st, "approve_some")


def test_review_skills_list_shows_the_coverage_line(tmp_path, capsys):
    import review_skills
    path = str(tmp_path / "q.db")
    with CapabilityStore(path) as st:
        usable(st, ROLE.format("a"))
        pending(st, ROLE.format("a"))
        pending(st, ROLE.format("b"))
    assert review_skills.main(["--db", path, "list"]) == 0
    out = capsys.readouterr().out
    assert "adds nothing new" in out and "adds 1 of 1" in out


def test_min_new_share_rejects_a_skill_adding_only_a_sliver():
    with CapabilityStore() as st:
        big = pending(st, ROLE.format(", ".join(f"t{i}" for i in range(20))))
        sliver = pending(st, ROLE.format(", ".join(f"t{i}" for i in range(19)) + ", extra"))
        got = SimulatedReviewer(st, "dedupe", min_new_share=0.2).review()
        assert (got.approved, got.rejected) == (1, 1)       # 1 of 20 types is new: below 0.2
    with CapabilityStore() as st:
        pending(st, ROLE.format(", ".join(f"t{i}" for i in range(20))))
        pending(st, ROLE.format(", ".join(f"t{i}" for i in range(19)) + ", extra"))
        got = SimulatedReviewer(st, "dedupe").review()
        assert (got.approved, got.rejected) == (2, 0)       # strict: it does add one type
    with pytest.raises(ValueError):
        SimulatedReviewer(CapabilityStore(), "dedupe", min_new_share=1.0)


def test_recheck_policy_needs_a_verifier_and_rejects_with_the_measured_reason():
    from framework.distillation import CandidateCapability
    from framework.verification import VerificationResult
    with CapabilityStore() as st:
        with pytest.raises(ValueError):
            SimulatedReviewer(st, "recheck")

        class V:                       # passes only the skill defining type "a"
            def verify(self, cands):
                ok = "handles: a" in cands[0].content
                return [VerificationResult(cands[0], 0.3 if ok else 0.0, 0.0, 0.0, 0.0, 10, ok,
                                           "ok" if ok else "LCB(dU)=0.0 < delta")]

        good = pending(st, ROLE.format("a"))
        bad = pending(st, ROLE.format("z, y, x"))
        got = SimulatedReviewer(st, "recheck", make_verifier=lambda: V()).review()
        assert (got.approved, got.rejected) == (1, 1)
        assert st.get_capability(good)["approved"]
        note = st.get_capability(bad)["metadata"]["approval_history"][-1]["note"]
        assert "re-check failed" in note and "LCB" in note


def test_batch_policy_decides_the_whole_queue_from_one_joint_test():
    from framework.verification import VerificationResult
    seen = []

    class V:
        def __init__(self, ok): self.ok = ok
        def verify(self, cands):
            seen.append(cands[0].content)
            return [VerificationResult(cands[0], 0.3, 0.0, 0.0, 0.0, 10, self.ok,
                                       "ok" if self.ok else "LCB(dU)=0.0 < delta")]

    for ok in (True, False):
        with CapabilityStore() as st:
            ids = [pending(st, ROLE.format("a")), pending(st, ROLE.format("b"))]
            got = SimulatedReviewer(st, "batch", make_verifier=lambda: V(ok)).review()
            assert got.read == 1                               # one decision for the queue
            assert [st.get_capability(i)["approved"] for i in ids] == [ok, ok]
            note = st.get_capability(ids[0])["metadata"]["approval_history"][-1]["note"]
            assert ("joint test passed" if ok else "joint test failed") in note
    assert seen[0].count("ROLE") == 2                          # both skills in ONE candidate
