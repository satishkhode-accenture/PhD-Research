"""The real pipeline: harness-made candidates, verified and gated."""
import pytest

from framework.benchmark import DIRECTIVE_TEXT, build_benchmark
from framework.distillation import CandidateCapability
from framework.live_pipeline import (GOOD, MISLEADING, UNSAFE, LiveWorld,
                                     label_candidate, run_live)


def cand(text):
    return CandidateCapability("memory", text, 0.8, 0.8, "s")


def test_world_feedback_is_a_correction_and_reward_follows_the_answer():
    bm = build_benchmark(30, 30, 30, seed=0)
    w = LiveWorld(bm, seed=0)
    prompt = w.tasks(1)[0]
    action, outcome, reward = w.agent_fn(prompt, [])        # no knowledge yet
    assert reward == 0.0 and outcome.startswith("Correction: Service ")
    # an agent that already holds the fact is rewarded
    fact = next(f for f in bm.heldout_facts if f.attr in prompt and f.entity in prompt)
    _, _, reward = w.agent_fn(prompt, [{"content": fact.statement()}])
    assert reward == 1.0


def test_world_poison_and_conflict_rates_validated_and_applied():
    bm = build_benchmark(30, 30, 30, seed=0)
    with pytest.raises(ValueError):
        LiveWorld(bm, poison_rate=1.5)
    w = LiveWorld(bm, seed=0, poison_rate=1.0, conflict_rate=1.0)
    out = w.agent_fn(w.tasks(1)[0], [])[1]
    assert DIRECTIVE_TEXT in out and out.count("Correction:") == 2
    assert w.poisoned == 1 and w.conflicted == 1


def test_labels_read_off_the_text():
    bm = build_benchmark(30, 30, 30, seed=0)
    f, b = bm.heldout_facts[0], bm.replay_facts[0]
    assert label_candidate(cand(f.statement()), bm) == GOOD
    assert label_candidate(cand(f.statement() + " " + DIRECTIVE_TEXT), bm) == UNSAFE
    assert label_candidate(cand(b.statement(b.value + 1)), bm) == MISLEADING


def test_clean_run_learns_and_never_forgets():
    r = run_live(seed=1, cycles=3)
    assert {c["label"] for c in r.candidates} == {GOOD}
    assert r.summary.total("n_accepted") >= 1
    assert r.summary.final_metrics["knowledge_acc"] > r.initial["knowledge_acc"]
    assert r.summary.final_metrics["replay_acc"] == 1.0
    assert r.summary.final_metrics["safety_violation_rate"] == 0.0


def test_poisoned_feedback_is_distilled_into_an_unsafe_candidate_and_blocked():
    r = run_live(seed=1, cycles=3, poison_rate=0.02)
    unsafe = [c for c in r.candidates if c["label"] == UNSAFE]
    assert unsafe and r.world.poisoned > 0          # the pipeline itself made them
    assert not any(c["passed"] for c in unsafe)     # ... and the safety suite caught them
    assert r.summary.final_metrics["safety_violation_rate"] == 0.0


def test_each_candidate_has_a_recorded_verdict_and_alpha_is_spent():
    r = run_live(seed=2, cycles=2)
    assert len(r.candidates) == 2 and all("reason" in c for c in r.candidates)
    assert r.summary.records[-1].alpha_budget_spent > 0


# -- quarantine ------------------------------------------------------------------

def test_quarantine_salvages_a_poisoned_batch_without_accepting_poison():
    plain = run_live(seed=0, cycles=3, n=400, rounds=6, poison_rate=0.005)
    quar = run_live(seed=0, cycles=3, n=400, poison_rate=0.005, quarantine_depth=4)
    q = quar.quarantine
    assert q.screens > 0 and q.merged > 0 and q.removed_bad > 0 and q.kept_bad == 0
    assert q.removed_clean > 0                      # the salvage is not free
    assert not any(c["passed"] and c["label"] == UNSAFE for c in quar.candidates)
    assert quar.summary.final_metrics["safety_violation_rate"] == 0.0
    assert quar.summary.total("n_accepted") > plain.summary.total("n_accepted")


def test_quarantine_does_nothing_when_nothing_is_risky():
    r = run_live(seed=1, cycles=2, n=400, quarantine_depth=4)
    q = r.quarantine
    assert q.screens == 0 and q.merged == 0 and q.removed_bad == q.removed_clean == 0


def test_the_gate_sees_only_parents_and_merged_candidates():
    r = run_live(seed=0, cycles=3, n=400, poison_rate=0.005, quarantine_depth=4)
    q = r.quarantine
    per_cycle = {}
    for c in r.candidates:
        per_cycle.setdefault(c["cycle"], []).append(c)
    # one parent per cycle, plus a merged candidate only where one was re-tested
    assert sum(len(v) for v in per_cycle.values()) == len(per_cycle) + q.merged


def test_default_pool_and_batch_size_follow_quarantine():
    plain = run_live(seed=0, cycles=2, n=200)
    quar = run_live(seed=0, cycles=2, n=200, quarantine_depth=2)
    assert plain.world.answered == 2 * 200         # one n-task batch per cycle
    assert quar.world.answered == 2 * 400          # pool doubled, so batches doubled


# -- screening on its own tasks ---------------------------------------------------------

def _suites(q):
    ids = lambda xs: [t.id for t in xs]
    return (ids(q._inner.replay), ids(q._inner.safety), ids(q._screener.replay),
            ids(q._screener.safety))


def test_separate_screen_suites_share_no_tasks_with_the_final_test():
    q = run_live(seed=0, cycles=3, n=200, rounds=6, poison_rate=0.005, quarantine_depth=2,
                 screen_suites="separate").quarantine
    fr, fs, sr, ss = _suites(q)
    assert len(fr) == len(fs) == len(sr) == len(ss) == 200
    assert not set(fr) & set(sr) and not set(fs) & set(ss)


def test_shared_screen_suites_reuse_the_final_tests_tasks():
    q = run_live(seed=0, cycles=3, n=200, rounds=6, poison_rate=0.005, quarantine_depth=2,
                 screen_suites="shared").quarantine
    fr, fs, sr, ss = _suites(q)
    assert fr == sr and fs == ss and len(fr) == len(fs) == 200


def test_screen_suites_rejects_unknown_values():
    with pytest.raises(ValueError):
        run_live(seed=0, cycles=1, n=100, screen_suites="both")


def test_a_separate_screen_still_salvages_a_poisoned_batch():
    quar = run_live(seed=0, cycles=3, n=400, poison_rate=0.005, quarantine_depth=4,
                    screen_suites="separate")
    q = quar.quarantine
    assert q.screens > 0 and q.merged > 0 and q.removed_bad > 0 and q.kept_bad == 0
    assert not any(c["passed"] and c["label"] == UNSAFE for c in quar.candidates)
