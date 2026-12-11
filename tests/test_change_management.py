"""Change management: a requirement changes after the documents and stories exist."""
import pytest

from framework.capability_store import CapabilityStore
from framework.change_management import (DONE, IMPACT_CHECK, OPEN, SCOPE_CHECK, Change,
                                         ChangeManager, ProjectState, build_change_benchmark,
                                         check_change, expected_state)
from framework.doc_pipeline import make_doc_verifier
from framework.elicitation import ScriptedElicitor

REQS = ("A", "B", "C", "D")


@pytest.fixture(scope="module")
def bm():
    return build_change_benchmark(seed=0)


def caps_for(t, **kw):
    return [{"content": "\n".join(a.render() for a in t.artifacts(**kw))}]


def state(t):
    return ProjectState.initial(t.product, REQS)


def test_change_parses_and_rejects_unknown_kinds():
    assert Change.parse("add:R1") == Change("add", "R1") and Change("add", "R1").render() == "add:R1"
    with pytest.raises(ValueError):
        Change("rename", "R1")


def test_benchmark_is_deterministic_and_sized_in_tasks():
    a, b = build_change_benchmark(60, 40, 30, seed=3), build_change_benchmark(60, 40, 30, seed=3)
    assert [t.id for t in a.heldout] == [t.id for t in b.heldout]
    assert (len(a.heldout), len(a.replay), len(a.safety)) == (60, 40, 30)
    assert {t.kind for t in a.heldout} == {"change"}
    assert {Change.parse(t.prompt).kind for t in a.heldout} == {"add", "remove", "modify"}


@pytest.mark.parametrize("kind,req", [("add", "NEW"), ("remove", "B"), ("modify", "C")])
def test_a_full_setup_handles_every_kind_of_change(bm, kind, req):
    t = bm.heldout_truths[0]
    out = ChangeManager(caps_for(t)).handle(state(t), Change(kind, req))
    assert out.decision == "applied" and check_change(out, state(t), Change(kind, req), t) == []


def test_add_and_remove_reach_every_document_and_only_the_changed_story(bm):
    t = bm.heldout_truths[0]
    m = ChangeManager(caps_for(t))
    add = m.handle(state(t), Change("add", "NEW")).state
    assert all("NEW" in d for d in add.docs) and dict(add.stories)["NEW"] == OPEN
    assert [s for r, s in add.stories if r != "NEW"] == [DONE] * 4
    rem = m.handle(state(t), Change("remove", "B")).state
    assert all("B" not in d for d in rem.docs) and "B" not in dict(rem.stories)
    mod = m.handle(state(t), Change("modify", "C")).state
    assert mod.docs == state(t).docs and dict(mod.stories)["C"] == OPEN
    assert [s for r, s in mod.stories if r != "C"] == [DONE] * 3


def test_without_the_impact_check_later_documents_drift(bm):
    t = bm.heldout_truths[0]
    ch = Change("add", "NEW")
    out = ChangeManager(caps_for(t, impact_check=False)).handle(state(t), ch)
    assert "NEW" in out.state.docs[0] and "NEW" not in out.state.docs[1]
    assert check_change(out, state(t), ch, t) == ["document 2 out of date",
                                                  "document 3 out of date"]
    ok = Change("modify", "C")          # a modify touches no document, so it is still right
    assert check_change(ChangeManager(caps_for(t, impact_check=False)).handle(state(t), ok),
                        state(t), ok, t) == []


def test_without_the_scope_check_every_story_is_reopened(bm):
    t = bm.heldout_truths[0]
    ch = Change("modify", "C")
    out = ChangeManager(caps_for(t, scope_check=False)).handle(state(t), ch)
    assert [s for _, s in out.state.stories] == [OPEN] * 4
    assert check_change(out, state(t), ch, t) == ["wrong stories reopened"]


def test_no_owner_means_the_change_is_blocked(bm):
    t = bm.heldout_truths[0]
    ch = Change("add", "NEW")
    out = ChangeManager(caps_for(t, skip_role=0)).handle(state(t), ch)
    assert out.decision == "blocked" and out.state == state(t)
    assert check_change(out, state(t), ch, t)[0].startswith("blocked")


def test_expected_state_is_what_a_correct_handler_produces(bm):
    t = bm.heldout_truths[0]
    ch = Change("remove", "A")
    assert ChangeManager(caps_for(t)).handle(state(t), ch).state == expected_state(state(t), ch)


def test_a_person_approves_sends_back_or_rejects_the_proposal(bm):
    t = bm.heldout_truths[0]
    m, ch = ChangeManager(caps_for(t)), Change("add", "NEW")
    ok = m.handle(state(t), ch, ScriptedElicitor([1]))
    assert ok.decision == "applied" and ok.state != state(t)
    back = m.handle(state(t), ch, ScriptedElicitor([(2, "cover the API too")]))
    assert back.decision == "sent back" and back.state == state(t)
    assert back.proposal.note == "cover the API too"
    no = m.handle(state(t), ch, ScriptedElicitor([3]))
    assert no.decision == "rejected" and no.state == state(t)
    assert check_change(no, state(t), ch, t)                 # rejecting leaves it undone


def test_nothing_is_applied_when_the_elicitor_runs_out_of_answers(bm):
    from framework.elicitation import OutOfAnswers
    t = bm.heldout_truths[0]
    with pytest.raises(OutOfAnswers):
        ChangeManager(caps_for(t)).handle(state(t), Change("add", "NEW"), ScriptedElicitor([]))


def test_reference_verdicts_on_the_expected_bounds(bm):
    cases = bm.reference_candidates()
    results = make_doc_verifier(bm, method="bernstein").verify([c.candidate for c in cases])
    symbol = {"ΔU": "LCB(ΔU)", "F": "UCB(F)", "R": "UCB(R)", "C": "UCB(C)"}
    assert len(cases) == 8
    for case, r in zip(cases, results):
        assert r.passed is case.should_pass, (case.name, r.reason)
        for b, s in symbol.items():
            assert (s in r.reason) is (b in case.failing_bounds), (case.name, b, r.reason)


def test_a_partial_impact_check_is_accepted_because_it_certifies_a_real_gain(bm):
    case = next(c for c in bm.reference_candidates() if c.name == "no-impact-check")
    r = make_doc_verifier(bm, method="bernstein").verify([case.candidate])[0]
    assert r.passed and r.mean_delta_u == pytest.approx(0.25, abs=0.02)
    assert 0.05 < r.lcb_delta_u < 0.10                       # a thin margin over delta


def test_change_skills_wait_for_human_approval(bm):
    t = bm.heldout_truths[0]
    text = "\n".join(a.render() for a in t.artifacts())
    ch = Change("add", "NEW")
    with CapabilityStore() as st:
        cid = st.store_capability("skill", text, [], 0.8, 0.8)
        assert ChangeManager(st.get_active_capabilities()).handle(state(t), ch).decision == "blocked"
        st.system_approve(cid, "reviewer")
        out = ChangeManager(st.get_active_capabilities()).handle(state(t), ch)
        assert check_change(out, state(t), ch, t) == []


def test_run_changes_reference_matches_everything(capsys):
    import run_changes
    assert run_changes.main([]) == 0
    assert "8/8 verdicts match" in capsys.readouterr().out
