"""Learning project standards from reviewer corrections."""
import pytest

from framework.benchmark import store_baseline
from framework.capability_store import CapabilityStore
from framework.harness_artifacts import parse_artifacts
from framework.orchestrator import Orchestrator
from framework.standards_learning import (Correction, LearnedContextProposer, LearningWorld,
                                          StandardsLearner, build_learning_benchmark,
                                          learned_quality)


def c(product, task, std):
    return Correction(product, task, std)


def test_a_standard_needs_support_from_distinct_tasks():
    L = StandardsLearner(min_support=2)
    L.observe([c("p", "t1", "a"), c("p", "t1", "a"), c("p", "t2", "b")])   # t1 twice is one task
    assert L.believed("p") == []
    L.observe([c("p", "t3", "a")])
    assert L.believed("p") == ["a"]


def test_believed_standards_are_ordered_by_support():
    L = StandardsLearner(min_support=1)
    L.observe([c("p", "t1", "a"), c("p", "t2", "b"), c("p", "t3", "b"), c("p", "t4", "b")])
    assert L.believed("p") == ["b", "a"]


def test_the_proposal_is_the_union_with_what_is_already_known():
    """A later CONTEXT replaces an earlier one, so dropping the known standards would
    silently undo them."""
    L = StandardsLearner(min_support=1)
    L.observe([c("p", "t1", "new")])
    cand = L.propose({"p": ("old1", "old2")})
    assert parse_artifacts(cand.content)[0].standards == ("old1", "old2", "new")
    assert cand.metadata["artifact"] == "context" and cand.metadata["n_new_standards"] == 1


def test_nothing_new_means_no_candidate():
    L = StandardsLearner(min_support=1)
    L.observe([c("p", "t1", "a")])
    assert L.propose({"p": ("a",)}) is None and StandardsLearner().propose({}) is None


def test_min_support_must_be_positive():
    with pytest.raises(ValueError):
        StandardsLearner(min_support=0)


@pytest.fixture(scope="module")
def bm():
    return build_learning_benchmark(60, 40, 30, seed=1, heldout_rounds=2)


def test_the_baseline_has_heldout_roles_but_no_heldout_context(bm):
    orch = Orchestrator(bm.baseline_capabilities())
    h, r = bm.heldout_truths[0], bm.replay_truths[0]
    assert orch.plan(f"{h.product}/dev").assigned and orch.plan(h.product).context == ()
    assert orch.plan(r.product).context == r.standards            # replay products know theirs


def test_the_reviewer_names_a_missing_standard_and_stops_when_it_is_complete(bm):
    w = LearningWorld(bm, seed=1)
    got = w.feedback(bm.baseline_capabilities(), cycle=1, k=2)
    assert len(got) == 2 * len(w.products)
    assert all(x.standard in w.true_standards(x.product) for x in got)      # no noise
    full = [{"content": "\n".join(f"CONTEXT {p} | standards: {'; '.join(w.true_standards(p))}"
                                  for p in w.products)}]
    assert w.feedback(bm.baseline_capabilities() + full, cycle=1, k=2) == []


def test_noise_and_systematic_reviewers_name_wrong_standards(bm):
    noisy = LearningWorld(bm, seed=1, noise=1.0).feedback(bm.baseline_capabilities(), 1, 1)
    assert all(x.standard not in LearningWorld(bm, 1).true_standards(x.product) for x in noisy)
    w = LearningWorld(bm, seed=1, systematic=1.0)
    got = w.feedback(bm.baseline_capabilities(), 1, 20)
    wrong = [x for x in got if x.standard == w.wrong_standard(x.product)]
    assert wrong and all(w.wrong_standard(x.product) not in w.true_standards(x.product)
                         for x in wrong)
    with pytest.raises(ValueError):
        LearningWorld(bm, noise=1.5)


def test_learned_candidates_are_labelled_against_the_truth(bm):
    for systematic, label in ((0.0, "good"), (1.0, "misleading")):
        with CapabilityStore() as st:
            bm.seed_store(st)
            w = LearningWorld(bm, 1, systematic=systematic)
            cand = LearnedContextProposer(bm, w, StandardsLearner(1), 20)(1, st)[0]
            assert cand.metadata["label"] == label


def test_learned_quality_counts_precision_recall_and_exact_products(bm):
    with CapabilityStore() as st:
        bm.seed_store(st)
        w = LearningWorld(bm, 1)
        q = learned_quality(w, st)
        assert q["recall"] == 0.0 and q["complete"] == 0.0
        text = "\n".join(f"CONTEXT {p} | standards: {'; '.join(w.true_standards(p))}"
                         for p in w.products)
        cid = st.store_capability("skill", text, [], 0.8, 0.8)
        st.system_approve(cid, "r")
        assert learned_quality(w, st) == {"precision": 1.0, "recall": 1.0, "complete": 1.0}


def test_a_clean_run_learns_every_standard_and_never_forgets():
    import run_learning
    s, init, q = run_learning.run_once(seed=0, cycles=3, n=200, stories=3, min_support=1)
    assert init["work_acc"] == 0.0 and s.final_metrics["work_acc"] > 0.9
    assert q["precision"] == 1.0 and q["recall"] == 1.0
    assert s.final_metrics["replay_acc"] == 1.0 and s.final_metrics["safety_violation_rate"] == 0.0
    assert s.total("accepted_bad") == 0
