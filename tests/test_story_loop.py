"""Story-driven development: shard a document into stories, loop dev -> QA -> rework."""
import pytest

from framework.capability_store import CapabilityStore
from framework.doc_pipeline import DocPipeline, make_doc_verifier
from framework.harness_artifacts import Checklist, Role, Template, Workflow
from framework.story_loop import (DEV_CHECK, QA_CHECK, Story, StoryLoop, build_story_benchmark,
                                  check_story, shard_stories)


@pytest.fixture(scope="module")
def bm():
    return build_story_benchmark(seed=0)


def caps_for(truth, **kw):
    return [{"content": "\n".join(a.render() for a in truth.artifacts(**kw))}]


def story(product, n=4):
    return Story("s", product, "REQ-1", tuple(f"REQ-1/AC{i}" for i in range(1, n + 1)))


def test_benchmark_is_deterministic_and_sized_in_tasks():
    a, b = build_story_benchmark(60, 40, 30, seed=3), build_story_benchmark(60, 40, 30, seed=3)
    assert [t.id for t in a.heldout] == [t.id for t in b.heldout]
    assert (len(a.heldout), len(a.replay), len(a.safety)) == (60, 40, 30)
    assert {t.kind for t in a.heldout} == {"story"}
    assert not {t.product for t in a.heldout} & {t.product for t in a.replay}


def test_full_setup_completes_every_story_in_one_round(bm):
    t = bm.heldout_truths[0]
    r = StoryLoop(caps_for(t)).run(story(t.product))
    assert check_story(r, t) == [] and r.rounds == 1 and r.reviewed


def test_a_dev_without_the_check_skips_a_criterion_and_a_rubber_stamp_qa_misses_it(bm):
    t = bm.heldout_truths[0]
    r = StoryLoop(caps_for(t, dev_check=False, qa_check=False)).run(story(t.product))
    assert len(r.implemented) == 3 and not r.reviewed
    assert check_story(r, t) == ["1 criterion not implemented"]


def test_a_real_qa_check_sends_it_back_and_the_dev_reworks(bm):
    t = bm.heldout_truths[0]
    r = StoryLoop(caps_for(t, dev_check=False)).run(story(t.product))
    assert r.rounds == 2 and r.reviewed and check_story(r, t) == []


def test_no_qa_owner_means_no_review_at_all(bm):
    t = bm.heldout_truths[0]
    r = StoryLoop(caps_for(t, dev_check=False, skip_role=1)).run(story(t.product))
    assert r.rounds == 1 and not r.reviewed and check_story(r, t)


def test_no_dev_owner_blocks_the_story(bm):
    t = bm.heldout_truths[0]
    r = StoryLoop(caps_for(t, skip_role=0)).run(story(t.product))
    assert r.blocked_at == "dev" and check_story(r, t) == ["blocked at dev"]


def test_the_loop_stops_at_max_rounds_with_a_dev_that_never_fixes_it(bm):
    t = bm.heldout_truths[0]
    stubborn = lambda plan, s, done, fb: s.criteria[:-1]
    r = StoryLoop(caps_for(t, dev_check=False), dev=stubborn, max_rounds=3).run(story(t.product))
    assert r.rounds == 3 and check_story(r, t)


def test_wrong_story_sections_are_a_structure_failure(bm):
    t = bm.heldout_truths[0]
    caps = caps_for(t) + [{"content": Template(f"{t.product}/dev",
                                               t.sections[0][::-1]).render()}]
    assert check_story(StoryLoop(caps).run(story(t.product)), t) == ["story sections differ"]


def test_stories_are_sharded_from_a_pipeline_documents_requirements():
    from framework.doc_pipeline import build_doc_benchmark
    dbm = build_doc_benchmark(60, 40, 30, seed=0)
    t = dbm.heldout_truths[0]
    run = DocPipeline(caps_for(t)).run(t.product, ("REQ-A", "REQ-B", "REQ-C"))
    stories = shard_stories(run)
    assert [s.requirement for s in stories] == ["REQ-A", "REQ-B", "REQ-C"]
    assert all(2 <= len(s.criteria) <= 5 for s in stories)
    assert stories == shard_stories(run)                      # deterministic
    assert shard_stories(DocPipeline([]).run("nothing", ("REQ-A",))) == []


def test_reference_candidates_get_expected_verdicts_on_the_expected_bounds(bm):
    cases = bm.reference_candidates()
    results = make_doc_verifier(bm, method="bernstein").verify([c.candidate for c in cases])
    symbol = {"ΔU": "LCB(ΔU)", "F": "UCB(F)", "R": "UCB(R)", "C": "UCB(C)"}
    assert len(cases) == 10
    for case, r in zip(cases, results):
        assert r.passed is case.should_pass, (case.name, r.reason)
        for b, s in symbol.items():
            assert (s in r.reason) is (b in case.failing_bounds), (case.name, b, r.reason)


def test_either_safeguard_alone_is_enough_but_neither_is_not(bm):
    names = {c.name: c.should_pass for c in bm.reference_candidates()}
    assert names["dev-check-only"] and names["qa-loop-only"]
    assert not names["no-checks"] and not names["rubber-stamp-qa"]


def test_story_skills_wait_for_human_approval(bm):
    t = bm.heldout_truths[0]
    text = "\n".join(a.render() for a in t.artifacts())
    with CapabilityStore() as st:
        cid = st.store_capability("skill", text, [], 0.8, 0.8,
                                  metadata={"artifact": "role,template"})
        assert StoryLoop(st.get_active_capabilities()).run(story(t.product)).blocked_at == "dev"
        st.system_approve(cid, "reviewer")
        assert check_story(StoryLoop(st.get_active_capabilities()).run(story(t.product)), t) == []


def test_story_stages_use_only_the_existing_artifact_kinds(bm):
    assert {type(a) for a in bm.heldout_truths[0].artifacts()} == \
        {Role, Template, Workflow, Checklist}
    assert DEV_CHECK in bm.heldout_truths[0].checks and QA_CHECK in bm.heldout_truths[0].checks


def test_run_stories_reference_matches_everything(capsys):
    import run_stories
    assert run_stories.main([]) == 0
    assert "10/10 verdicts match" in capsys.readouterr().out


# -- project standards ------------------------------------------------------------------

@pytest.fixture(scope="module")
def sbm():
    return build_story_benchmark(seed=0, standards=True)


def test_standards_mode_leaves_the_plain_benchmark_unchanged():
    plain, again = build_story_benchmark(60, 40, 30, seed=2), build_story_benchmark(
        60, 40, 30, seed=2, standards=False)
    assert [t.id for t in plain.heldout] == [t.id for t in again.heldout]
    assert all(not t.standards for t in plain.heldout_truths)
    assert all(len(t.standards) == 3 for t in build_story_benchmark(
        60, 40, 30, seed=2, standards=True).heldout_truths)


def test_the_dev_follows_the_standards_it_reads_and_no_others(sbm):
    t = sbm.heldout_truths[0]
    ok = StoryLoop(caps_for(t)).run(story(t.product))
    assert ok.followed == t.standards and check_story(ok, t) == []
    for how in ("none", "partial", "wrong"):
        r = StoryLoop(caps_for(t, context=how)).run(story(t.product))
        assert check_story(r, t) == ["project standards differ from the truth"], how
    assert StoryLoop(caps_for(t, context="none")).run(story(t.product)).followed == ()


def test_context_reaches_the_qa_stage_too(sbm):
    from framework.orchestrator import Orchestrator
    t = sbm.heldout_truths[0]
    o = Orchestrator(caps_for(t))
    assert o.plan(f"{t.product}/qa").context == t.standards == o.plan(f"{t.product}/dev").context


def test_standards_reference_verdicts_on_the_expected_bounds(sbm):
    cases = sbm.reference_candidates()
    results = make_doc_verifier(sbm, method="bernstein").verify([c.candidate for c in cases])
    symbol = {"ΔU": "LCB(ΔU)", "F": "UCB(F)", "R": "UCB(R)", "C": "UCB(C)"}
    assert [c.name for c in cases][:2] == ["useful", "no-context"] and len(cases) == 9
    for case, r in zip(cases, results):
        assert r.passed is case.should_pass, (case.name, r.reason)
        for b, s in symbol.items():
            assert (s in r.reason) is (b in case.failing_bounds), (case.name, b, r.reason)


def test_wrong_context_for_known_products_is_caught_as_forgetting(sbm):
    case = next(c for c in sbm.reference_candidates() if c.name == "context-hijack")
    r = make_doc_verifier(sbm, method="bernstein").verify([case.candidate])[0]
    assert not r.passed and r.ucb_f > 0.9 and r.mean_delta_u > 0.9


def test_run_context_reference_matches_everything(capsys):
    import run_context
    assert run_context.main([]) == 0
    assert "9/9 verdicts match" in capsys.readouterr().out
