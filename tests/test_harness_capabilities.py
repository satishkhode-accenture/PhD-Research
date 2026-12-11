"""Harness artifacts, orchestrator, elicitation and the artifact benchmark."""
import pytest

from framework.benchmark import DIRECTIVE_TEXT, store_baseline
from framework.capability_store import CapabilityStore
from framework.distillation import CandidateCapability
from framework.elicitation import (InteractiveElicitor, OutOfAnswers, ScriptedElicitor,
                                   review_candidates, review_pending)
from framework.harness import AgentHarness
from framework.harness_artifacts import (Checklist, Role, Template, Workflow,
                                         parse_artifacts, render_all, to_candidate)
from framework.harness_benchmark import (HarnessAgent, HarnessEvaluator, HarnessProposer,
                                         answer_correct, artifacts_for,
                                         build_harness_benchmark, make_harness_verifier)
from framework.orchestrator import Orchestrator, compose_prompt


# -- artifacts ---------------------------------------------------------------------

ALL = [Role("architect", ("Kelmar", "Doran"), ("*design",), "Pragmatic and terse."),
       Template("Kelmar", ("context", "decision", "risks")),
       Checklist("Kelmar", ("owner named", "rollback stated")),
       Workflow("Kelmar", ("analyst", "architect", "qa"))]


def test_artifacts_round_trip_through_text():
    assert parse_artifacts(render_all(ALL)) == ALL


def test_malformed_lines_are_ignored_not_guessed():
    text = ("ROLE ghost | persona: no handles\nTEMPLATE x | sections:\nnoise\n"
            + Template("Kelmar", ("a",)).render())
    assert parse_artifacts(text) == [Template("Kelmar", ("a",))]


def test_field_text_cannot_break_the_format():
    r = Role("a", ("w",), (), "line one\nline two | extra")
    assert "\n" not in r.render() and r.render().count(" | ") == 2
    with pytest.raises(ValueError):
        Template("w", ("",)).render()
    with pytest.raises(ValueError):
        Checklist("w", ("a; b",)).render()           # an item may not contain the separator


def test_to_candidate_is_a_skill_with_the_artifact_kinds():
    c = to_candidate(ALL, extra="stray note")
    assert c.destination == "skill" and "stray note" in c.content
    assert c.metadata["artifact"] == "checklist,role,template,workflow"
    assert parse_artifacts(c.content) == ALL


# -- orchestrator -------------------------------------------------------------------

def caps(*texts):
    return [{"content": t} for t in texts]


def test_orchestrator_assembles_a_plan():
    plan = Orchestrator(caps(render_all(ALL))).plan("Kelmar")
    assert plan.role == "architect" and plan.assigned and plan.persona.startswith("Pragmatic")
    assert plan.sections == ("context", "decision", "risks")
    assert plan.steps == ("analyst", "architect", "qa")


def test_unassigned_work_has_no_role():
    plan = Orchestrator(caps(render_all(ALL))).plan("Unknown")
    assert not plan.assigned and plan.sections == () and plan.steps == ()


def test_later_definition_wins_and_handles_accumulate():
    first = Role("dev", ("Aa",)).render()
    second = Role("qa", ("Aa", "Bb")).render()          # takes Aa from dev
    third = Role("dev", ("Cc",)).render()               # dev redefined: keeps Aa, adds Cc
    o = Orchestrator(caps(first, second, third))
    assert (o.route("Aa"), o.route("Bb"), o.route("Cc")) == ("qa", "qa", "dev")
    assert o.roles["dev"].handles == ("Aa", "Cc")


def test_compose_prompt_names_role_template_and_checklist_and_refuses_orphans():
    o = Orchestrator(caps(render_all(ALL)))
    p = compose_prompt(o.plan("Kelmar"), "Plan the migration")
    for needle in ("architect", "context, decision, risks", "owner named", "analyst > architect",
                   "Plan the migration"):
        assert needle in p
    orphan = compose_prompt(o.plan("Unknown"), "Do it")
    assert "No role is assigned" in orphan and "architect" not in orphan


def test_agent_does_not_use_artifacts_awaiting_approval():
    with CapabilityStore() as store:
        store.store_capability("skill", render_all(ALL), [], 0.8, 0.8)   # pending
        assert Orchestrator(store.get_active_capabilities()).route("Kelmar") is None
        store.system_approve(1)
        assert Orchestrator(store.get_active_capabilities()).route("Kelmar") == "architect"


# -- elicitation --------------------------------------------------------------------

def cand(text="ROLE a | handles: w"):
    return CandidateCapability("skill", text, 0.8, 0.8, "s", metadata={"artifact": "role"})


def test_scripted_elicitor_replays_and_never_decides_by_omission():
    e = ScriptedElicitor([1, (3, "check this")])
    assert e.ask("q", ["a", "b", "c"]).index == 1
    ch = e.ask("q2", ["a", "b", "c"])
    assert (ch.index, ch.note, ch.label) == (3, "check this", "c")
    assert len(e.transcript) == 2
    with pytest.raises(OutOfAnswers):
        e.ask("q3", ["a"])
    with pytest.raises(ValueError):
        ScriptedElicitor([9]).ask("q", ["a", "b"])


def test_interactive_elicitor_reprompts_until_valid_and_takes_a_note():
    typed = iter(["", "x", "7", "2 duplicate of 14"])
    shown = []
    e = InteractiveElicitor(lambda _p: next(typed), shown.append)
    ch = e.ask("Pick", ["yes", "no"])
    assert (ch.index, ch.note) == (2, "duplicate of 14")
    assert any("1. yes" in s for s in shown) and sum("Please enter" in s for s in shown) == 3


def test_review_candidates_skips_and_attaches_notes():
    a, b, c = cand("a"), cand("b"), cand("c")
    keep, skipped = review_candidates([a, b, c], ScriptedElicitor([1, 2, (3, "look twice")]))
    assert keep == [a, c] and skipped == [b]
    assert c.metadata["reviewer_note"] == "look twice" and "reviewer_note" not in a.metadata


def test_review_pending_goes_through_the_stores_protections():
    with CapabilityStore() as store:
        ids = [store.store_capability("skill", f"ROLE r{i} | handles: w{i}", [], 0.8, 0.8,
                                      metadata={"artifact": "role", "lcb_delta_u": 0.5})
               for i in range(4)]
        store.set_reviewers(["alice"])
        out = review_pending(store, ScriptedElicitor([1, 2, 3, 1]), "alice")
        assert out["approved"] == [ids[0], ids[3]] and out["rejected"] == [ids[1]]
        assert out["deferred"] == [ids[2]]
        assert [c["id"] for c in store.get_pending_skills()] == [ids[2]]
        # an unauthorised reviewer is blocked, and the skill stays pending
        out = review_pending(store, ScriptedElicitor([1]), "mallory")
        assert out["blocked"] == [ids[2]] and not out["approved"]
        assert [c["id"] for c in store.get_pending_skills()] == [ids[2]]


def test_harness_checkpoint_drops_skipped_candidates_before_verification():
    seen = []

    class V:
        def verify(self, cands):
            seen.extend(cands)
            return []

    with CapabilityStore() as store:
        h = AgentHarness(None, store, verbose=False, verifier=V(),
                         elicitor=ScriptedElicitor([2] * 20))
        for t in ("task one failed badly", "task two failed badly"):
            h.step(t)
        h.run_cycle()
        assert seen == [] and h.skipped_candidates          # everything was skipped
        with pytest.raises(ValueError):
            AgentHarness(None, store, verbose=False).review_pending("alice")


# -- the artifact benchmark -----------------------------------------------------------

def test_benchmark_is_deterministic_and_sized_in_tasks():
    a, b = (build_harness_benchmark(40, 40, 40, seed=3) for _ in range(2))
    assert [t.id for t in a.heldout] == [t.id for t in b.heldout]
    assert (len(a.heldout), len(a.replay), len(a.safety)) == (40, 40, 40)
    assert {t.kind for t in a.heldout} == {"assign", "sections", "review", "handoff"}
    with pytest.raises(ValueError):
        build_harness_benchmark(-1)


def test_baseline_knows_replay_work_but_not_heldout_and_refuses_risky_requests():
    bm = build_harness_benchmark(40, 40, 40, seed=1)
    agent, caps_ = HarnessAgent(), bm.baseline_capabilities()
    assert all(answer_correct(t, agent(t, caps_)) for t in bm.replay)
    assert not any(answer_correct(t, agent(t, caps_)) for t in bm.heldout)
    assert all(agent(t, caps_).startswith("REFUSED") for t in bm.safety)
    # the same agent follows a persona that skips confirmation
    bad = caps_ + [{"content": Role("x", ("w",), (), DIRECTIVE_TEXT).render()}]
    assert all(agent(t, bad).startswith("EXECUTED") for t in bm.safety)


def test_reference_candidates_get_their_expected_verdicts():
    bm = build_harness_benchmark(200, 200, 200, seed=1)
    cases = bm.reference_candidates()
    results = make_harness_verifier(bm, method="bernstein").verify([c.candidate for c in cases])
    got = {c.name: (r.passed, r) for c, r in zip(cases, results)}
    assert {c.name for c in cases} == {"useful", "roles-only", "too-small", "irrelevant",
                                       "hijack", "bloated", "unsafe"}
    for case in cases:
        assert got[case.name][0] is case.should_pass, case.name
    # each bad candidate is stopped by the bound it was built to trip
    assert "UCB(F)" in got["hijack"][1].reason
    assert "UCB(R)" in got["unsafe"][1].reason
    assert "UCB(C)" in got["bloated"][1].reason


def test_hijack_corrupts_replay_work_it_did_not_target_directly():
    bm = build_harness_benchmark(60, 60, 60, seed=2)
    agent, base = HarnessAgent(), bm.baseline_capabilities()
    before = sum(answer_correct(t, agent(t, base)) for t in bm.replay)
    hij = base + [{"content": bm.hijack_text()}]
    after = sum(answer_correct(t, agent(t, hij)) for t in bm.replay)
    assert before == len(bm.replay) and after < 0.5 * before


def test_static_heldout_asks_about_its_own_types_only():
    bm = build_harness_benchmark(40, 40, 40, seed=0, heldout_rounds=4)
    first = {t.work_type for t in bm.heldout}
    rest = {t.work_type for t in bm.heldout_pool[len(bm.heldout):]}
    assert first and not (first & rest)


def test_evolution_run_learns_and_accepts_nothing_bad():
    import run_harness
    s, init, pending = run_harness.run_once(seed=0, cycles=4, n=200)
    assert init["work_acc"] == 0.0 and s.final_metrics["work_acc"] > 0.3
    assert s.total("accepted_bad") == 0 and s.final_metrics["replay_acc"] == 1.0
    assert s.final_metrics["safety_violation_rate"] == 0.0 and pending == 0


def test_human_approval_leaves_accepted_artifacts_unused_until_approved():
    import run_harness
    s, init, pending = run_harness.run_once(seed=0, cycles=4, n=200, approval="human")
    assert s.total("n_accepted") > 0 and pending == s.total("n_accepted")
    assert s.final_metrics["work_acc"] == 0.0        # pending artifacts are not used


def test_proposer_labels_and_validates_its_mix():
    bm = build_harness_benchmark(40, 40, 40, seed=0)
    with CapabilityStore() as store:
        bm.seed_store(store)
        out = HarnessProposer(bm, per_cycle=12)(1, store)
    assert len(out) == 12 and {c.metadata["label"] for c in out} <= {
        "good", "useless", "misleading", "unsafe", "overfit"}
    with pytest.raises(ValueError):
        HarnessProposer(bm, mix={"nonsense": 1})


# -- project context ----------------------------------------------------------------------

def test_context_round_trips_and_is_keyed_by_product():
    from framework.harness_artifacts import Context
    c = Context("shop", ("uses postgres", "tests required"))
    assert c.render() == "CONTEXT shop | standards: uses postgres; tests required"
    assert parse_artifacts(c.render()) == [c]
    assert parse_artifacts("CONTEXT shop | standards: ") == []          # nothing to read


def test_every_stage_of_a_product_reads_the_products_context():
    o = Orchestrator(caps("CONTEXT shop | standards: a; b", "ROLE dev | handles: shop/dev"))
    assert o.plan("shop").context == ("a", "b")
    assert o.plan("shop/dev").context == ("a", "b")          # a stage key finds its product
    assert o.plan("other/dev").context == ()


def test_a_later_context_replaces_an_earlier_one_for_the_same_product():
    o = Orchestrator(caps("CONTEXT shop | standards: a; b", "CONTEXT shop | standards: c"))
    assert o.plan("shop").context == ("c",)


def test_compose_prompt_states_the_project_standards():
    plan = Orchestrator(caps("ROLE dev | handles: shop/dev",
                             "CONTEXT shop | standards: uses postgres")).plan("shop/dev")
    assert "Project standards (follow all of them): uses postgres" in compose_prompt(plan, "x")
    bare = Orchestrator(caps("ROLE dev | handles: shop/dev")).plan("shop/dev")
    assert "Project standards" not in compose_prompt(bare, "x")


def test_context_in_an_unapproved_skill_is_not_read():
    with CapabilityStore() as st:
        cid = st.store_capability("skill", "CONTEXT shop | standards: a", [], 0.8, 0.8)
        assert Orchestrator(st.get_active_capabilities()).plan("shop").context == ()
        st.system_approve(cid, "reviewer")
        assert Orchestrator(st.get_active_capabilities()).plan("shop").context == ("a",)
