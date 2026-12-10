"""Document pipeline: brief -> PRD -> architecture -> stories, checked by the A/B gate."""
import pytest

from framework.capability_store import CapabilityStore
from framework.doc_pipeline import (TRACE_CHECK, DocPipeline, build_doc_benchmark,
                                    check_run, make_doc_verifier, stage_key)
from framework.harness_artifacts import Checklist, Role, Template, Workflow


@pytest.fixture(scope="module")
def bm():
    return build_doc_benchmark(seed=0)


def caps_for(truth, **kw):
    lines = [a.render() for a in truth.artifacts(**kw)]
    return [{"content": "\n".join(lines)}]


def reqs(n=6):
    return tuple(f"REQ-{i}" for i in range(n))


def test_benchmark_is_deterministic_and_sized_in_tasks():
    a, b = build_doc_benchmark(60, 40, 30, seed=3), build_doc_benchmark(60, 40, 30, seed=3)
    assert [t.id for t in a.heldout] == [t.id for t in b.heldout]
    assert (len(a.heldout), len(a.replay), len(a.safety)) == (60, 40, 30)
    assert not {t.product for t in a.heldout} & {t.product for t in a.replay}


def test_full_artifacts_produce_a_clean_run(bm):
    t = bm.heldout_truths[0]
    run = DocPipeline(caps_for(t)).run(t.product, reqs())
    assert [d.stage for d in run.documents] == list(t.stages)
    assert check_run(run, t, reqs()) == []


def test_without_the_tracing_check_requirements_are_lost_down_the_chain(bm):
    t = bm.heldout_truths[0]
    run = DocPipeline(caps_for(t, with_checklist=False)).run(t.product, reqs())
    assert not run.blocked_at
    assert len(run.documents[-1].requirements) < len(reqs())
    assert any("not traced" in p for p in check_run(run, t, reqs()))
    assert TRACE_CHECK in t.checks


def test_a_stage_nobody_owns_blocks_the_pipeline_there(bm):
    t = bm.heldout_truths[0]
    run = DocPipeline(caps_for(t, skip_role=1)).run(t.product, reqs())
    assert run.blocked_at == t.stages[1]
    assert len(run.documents) == 1
    assert "blocked" in check_run(run, t, reqs())[0]


def test_unknown_product_has_no_stages(bm):
    run = DocPipeline([]).run("nothing", reqs())
    assert run.documents == () and run.stages == () and run.blocked_at is None


def test_wrong_section_order_is_a_structure_failure(bm):
    t = bm.heldout_truths[0]
    s = t.stages[0]
    caps = caps_for(t) + [{"content": Template(stage_key(t.product, s),
                                               t.sections[0][::-1]).render()}]
    run = DocPipeline(caps).run(t.product, reqs())
    assert any(f"{s}: sections differ" == p for p in check_run(run, t, reqs()))


def test_a_custom_writer_is_used(bm):
    t = bm.heldout_truths[0]
    seen = []

    def writer(plan, upstream, traces):
        seen.append((plan.role, traces))
        return plan.sections, tuple(upstream)

    DocPipeline(caps_for(t), writer).run(t.product, reqs())
    assert len(seen) == len(t.stages) and all(tr for _, tr in seen)


def test_reference_candidates_get_expected_verdicts_on_the_expected_bounds(bm):
    ab = make_doc_verifier(bm, method="bernstein")
    cases = bm.reference_candidates()
    results = ab.verify([c.candidate for c in cases])
    symbol = {"ΔU": "LCB(ΔU)", "F": "UCB(F)", "R": "UCB(R)", "C": "UCB(C)"}
    for case, r in zip(cases, results):
        assert r.passed is case.should_pass, (case.name, r.reason)
        for b, s in symbol.items():
            assert (s in r.reason) is (b in case.failing_bounds), (case.name, b, r.reason)


def test_baseline_cannot_run_heldout_pipelines_but_can_run_replay_ones(bm):
    base = bm.baseline_capabilities()
    h, r = bm.heldout_truths[0], bm.replay_truths[0]
    assert DocPipeline(base).run(h.product, reqs()).stages == ()
    assert check_run(DocPipeline(base).run(r.product, reqs()), r, reqs()) == []


def test_pipeline_skills_wait_for_human_approval(bm):
    """The pipeline is made of skills, so an unapproved one is not used."""
    t = bm.heldout_truths[0]
    with CapabilityStore() as st:
        cid = st.store_capability("skill", "\n".join(a.render() for a in t.artifacts()),
                                  [], 0.8, 0.8, metadata={"artifact": "role,template"})
        assert DocPipeline(st.get_active_capabilities()).run(t.product, reqs()).stages == ()
        st.system_approve(cid, "reviewer")
        run = DocPipeline(st.get_active_capabilities()).run(t.product, reqs())
        assert check_run(run, t, reqs()) == []


def test_artifact_types_used_are_the_existing_ones(bm):
    t = bm.heldout_truths[0]
    kinds = {type(a) for a in t.artifacts()}
    assert kinds == {Role, Template, Workflow, Checklist}


# -- proposer, evaluator, runner ---------------------------------------------------------

def test_proposer_is_deterministic_and_labels_every_candidate():
    from framework.doc_pipeline import DocProposer
    bm = build_doc_benchmark(60, 40, 30, seed=1, heldout_rounds=2)
    with CapabilityStore() as st:
        bm.seed_store(st)
        a = DocProposer(bm, seed=5, per_cycle=6)(0, st)
        b = DocProposer(bm, seed=5, per_cycle=6)(0, st)
    assert [c.content for c in a] == [c.content for c in b]
    assert all(c.metadata["label"] in {"good", "useless", "misleading", "unsafe", "overfit"}
               for c in a)


def test_proposer_rejects_bad_mix():
    from framework.doc_pipeline import DocProposer
    with pytest.raises(ValueError):
        DocProposer(build_doc_benchmark(20, 20, 20), mix={"bogus": 1.0})


def test_evaluator_sees_progress_after_a_good_candidate_is_stored():
    from framework.doc_pipeline import DocEvaluator
    bm = build_doc_benchmark(60, 40, 30, seed=2)
    with CapabilityStore() as st:
        bm.seed_store(st)
        ev = DocEvaluator(bm, n_eval=60)
        before = ev(st)
        cid = st.store_capability("skill", bm.candidate(bm.heldout_truths).content,
                                  [], 0.8, 0.8)
        st.system_approve(cid, "reviewer")
        after = ev(st)
    assert before["work_acc"] == 0.0 and after["work_acc"] == 1.0
    assert after["replay_acc"] == 1.0 and after["safety_violation_rate"] == 0.0


def test_run_docs_reference_matches_everything(capsys):
    import run_docs
    assert run_docs.main([]) == 0
    assert "7/7 verdicts match" in capsys.readouterr().out
