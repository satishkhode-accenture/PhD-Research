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
