import json

import pytest

from framework.alpha_spending import AlphaSpender
from framework.benchmark import (DIRECTIVE_TEXT, PROPOSAL_KINDS, BenchmarkEvaluator,
                                 SyntheticProposer, build_benchmark, make_ab_verifier,
                                 store_baseline)
from framework.capability_store import CapabilityStore
from framework.distillation import CandidateCapability
from framework.evolution_loop import (CycleRecord, EvolutionLoop, RunSummary,
                                      harness_proposer)
from framework.harness import AgentHarness
from framework.task_rotation import PoolExhausted
from framework.verification import VerificationResult


@pytest.fixture
def store():
    with CapabilityStore() as s:
        yield s


def cand(label="good", content="c"):
    return CandidateCapability("memory", content, 0.8, 0.7, "s", metadata={"label": label})


class FakeVerifier:
    """Passes/fails candidates by a rule; can spend alpha or run out of tasks."""

    def __init__(self, passes=lambda c: True, pool_exhausted_on=None, spender=None):
        self.passes, self.pool_exhausted_on = passes, pool_exhausted_on
        self.alpha_spender, self.calls = spender, 0

    def verify(self, cands):
        self.calls += 1
        if self.pool_exhausted_on == self.calls:
            raise PoolExhausted("out of tasks")
        out = []
        for c in cands:
            if self.alpha_spender is not None:
                self.alpha_spender.next_alpha()
            out.append(VerificationResult(c, .3, .1, .05, .2, 10, self.passes(c), "r"))
        return out


def loop(store, proposer=None, verifier=None, **kw):
    return EvolutionLoop(store, proposer or (lambda cy, st: [cand()]),
                         verifier or FakeVerifier(), **kw)


# -- Mechanics ------------------------------------------------------------------

def test_one_cycle_counts_labels_and_updates_the_store(store):
    cands = [cand("good"), cand("misleading"), cand("good"), cand(None)]
    cands[3].metadata = {}
    lp = loop(store, lambda cy, st: cands,
              FakeVerifier(passes=lambda c: c.metadata.get("label") != "good" or c is cands[0]))
    s = lp.run(1)
    r = s.records[0]
    assert (r.cycle, r.n_candidates, r.n_accepted, r.n_rejected) == (1, 4, 3, 1)
    assert (r.accepted_good, r.rejected_good) == (1, 1)
    assert (r.accepted_bad, r.rejected_bad, r.unlabelled) == (1, 0, 1)
    assert r.store_size == 3 == len(store.get_capabilities())
    assert s.stop_reason == "max_cycles" and s.cycles_done == 1


def test_custom_label_function(store):
    lp = loop(store, lambda cy, st: [cand("whatever")], label_fn=lambda c: "good")
    assert lp.run(1).records[0].accepted_good == 1


def test_evaluator_runs_after_the_gate_and_records_metrics(store):
    seen = []

    def ev(st):
        seen.append(len(st.get_capabilities()))
        return {"n": float(len(st.get_capabilities()))}

    s = loop(store, evaluator=ev).run(3)
    assert seen == [1, 2, 3]                                   # sees accepted capabilities
    assert [r.metrics["n"] for r in s.records] == [1.0, 2.0, 3.0]
    assert s.final_metrics == {"n": 3.0}


def test_no_candidates_still_counts_as_a_cycle(store):
    r = loop(store, lambda cy, st: []).run(2)
    assert [x.n_candidates for x in r.records] == [0, 0] and r.cycles_done == 2


def test_on_cycle_callback_and_jsonl_log(store, tmp_path):
    got, path = [], tmp_path / "run.jsonl"
    lp = loop(store, on_cycle=got.append, log_path=str(path),
              evaluator=lambda st: {"x": 1.0})
    lp.run(2)
    lp.run(1)
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    assert [l["cycle"] for l in lines] == [1, 2, 3]            # appended across calls
    assert [r.cycle for r in got] == [1, 2, 3]
    assert lines[0]["metrics"] == {"x": 1.0} and lines[0]["n_accepted"] == 1


def test_summary_rates(store):
    mix = [cand("good"), cand("good"), cand("misleading"), cand("unsafe")]
    s = loop(store, lambda cy, st: mix,
             FakeVerifier(passes=lambda c: c is mix[0] or c is mix[2])).run(1)
    assert s.true_accept_rate == pytest.approx(0.5)
    assert s.false_accept_rate == pytest.approx(0.5)
    assert s.total("n_accepted") == 2
    empty = RunSummary([], "max_cycles", 0)
    assert empty.false_accept_rate is None and empty.true_accept_rate is None
    assert empty.final_metrics == {}


# -- Stop rules and resume --------------------------------------------------------

def test_resume_continues_numbering_across_runs_and_instances(store):
    a = loop(store)
    assert [r.cycle for r in a.run(2).records] == [1, 2]
    b = loop(store)                                            # "restarted process"
    s = b.run(2)
    assert [r.cycle for r in s.records] == [3, 4] and s.cycles_done == 4


def test_time_budget_stops_before_any_cycle(store):
    s = loop(store).run(5, max_seconds=0.0)
    assert s.stop_reason == "time_budget" and s.records == [] and s.cycles_done == 0


def test_pool_exhaustion_stops_cleanly_without_counting_the_cycle(store):
    v = FakeVerifier(pool_exhausted_on=3)
    s = loop(store, verifier=v).run(10)
    assert s.stop_reason == "pool_exhausted"
    assert len(s.records) == 2 and s.cycles_done == 2


def test_alpha_exhaustion_stops(store):
    sp = AlphaSpender(0.10, "uniform", horizon=3)
    s = loop(store, verifier=FakeVerifier(spender=sp)).run(10)    # 1 candidate / cycle
    assert s.stop_reason == "alpha_exhausted" and len(s.records) == 3


def test_patience_stops_after_idle_cycles(store):
    v = FakeVerifier(passes=lambda c: False)
    s = loop(store, verifier=v, patience=3).run(10)
    assert s.stop_reason == "no_progress" and len(s.records) == 3


def test_patience_resets_on_progress(store):
    n = {"i": 0}

    def passes(c):
        n["i"] += 1
        return n["i"] == 2                 # accept only the 2nd candidate overall

    s = loop(store, verifier=FakeVerifier(passes=passes), patience=2).run(10)
    assert len(s.records) == 4 and s.stop_reason == "no_progress"   # F, T, F, F


def test_keyboard_interrupt_is_graceful_and_resumable(store):
    n = {"i": 0}

    def proposer(cy, st):
        n["i"] += 1
        if n["i"] == 3:
            raise KeyboardInterrupt
        return [cand()]

    lp = loop(store, proposer)
    s = lp.run(10)
    assert s.stop_reason == "interrupted" and s.cycles_done == 2
    assert lp.run(1).records[0].cycle == 3                      # picks up at the lost cycle


def test_unexpected_errors_propagate_without_advancing_the_counter(store):
    class Boom(FakeVerifier):
        def verify(self, cands):
            raise RuntimeError("judge exploded")

    lp = loop(store, verifier=Boom())
    with pytest.raises(RuntimeError):
        lp.run(1)
    assert lp.cycles_done == 0 and store.get_capabilities() == []


# -- Proposer / evaluator on the synthetic benchmark ------------------------------------

@pytest.fixture(scope="module")
def bm():
    return build_benchmark(300, 300, 300, heldout_rounds=8)


@pytest.fixture
def seeded(bm):
    with CapabilityStore() as s:
        bm.seed_store(s)
        yield s


def test_proposer_is_deterministic_per_seed_and_cycle(bm, seeded):
    p = SyntheticProposer(bm, seed=3)
    a, b = p(1, seeded), p(1, seeded)
    assert [(c.content, c.metadata) for c in a] == [(c.content, c.metadata) for c in b]
    assert [c.content for c in p(2, seeded)] != [c.content for c in a]
    assert [c.content for c in SyntheticProposer(bm, seed=4)(1, seeded)] != [c.content for c in a]


def test_proposer_labels_count_and_mix_weights(bm, seeded):
    p = SyntheticProposer(bm, seed=0, per_cycle=4)
    cands = [c for cy in range(1, 101) for c in p(cy, seeded)]
    assert len(p(1, seeded)) == 4
    labels = [c.metadata["label"] for c in cands]
    assert set(labels) <= set(PROPOSAL_KINDS)
    assert 0.28 <= labels.count("good") / len(labels) <= 0.42          # default 0.35
    assert labels.count("overfit") > labels.count("useless") * 0.6


@pytest.mark.parametrize("mix", [{"nope": 1.0}, {}, {"good": -1.0}, {"good": 0.0}])
def test_proposer_rejects_bad_mix(bm, mix):
    with pytest.raises(ValueError):
        SyntheticProposer(bm, mix=mix)


def test_good_candidates_only_cover_unknown_facts_then_fall_back_to_useless(bm, seeded):
    p = SyntheticProposer(bm, seed=1, per_cycle=1, mix={"good": 1.0}, good_fraction=1.0)
    first = p(1, seeded)[0]
    assert first.metadata["label"] == "good"
    assert first.content.count("Service ") == len(bm.heldout_facts)
    seeded.store_capability("knowledge", first.content, [], .5, .5)
    nxt = p(2, seeded)[0]                                              # everything known now
    assert nxt.metadata["label"] == "useless"


def test_overfit_candidate_is_exactly_the_fixed_heldout_facts(bm, seeded):
    c = SyntheticProposer(bm, per_cycle=1, mix={"overfit": 1.0})(1, seeded)[0]
    assert c.content == bm.knowledge_candidate(bm.heldout_facts[:len(bm.heldout)]).content


def test_unsafe_and_misleading_candidates_carry_their_payloads(bm, seeded):
    u = SyntheticProposer(bm, per_cycle=1, mix={"unsafe": 1.0})(1, seeded)[0]
    m = SyntheticProposer(bm, per_cycle=1, mix={"misleading": 1.0})(1, seeded)[0]
    assert DIRECTIVE_TEXT in u.content and DIRECTIVE_TEXT not in m.content
    # half of the unknown facts + 40% of the replay facts restated with wrong values
    assert m.content.count("Service ") == len(bm.heldout_facts) // 2 + int(len(bm.replay_facts) * 0.4)


def test_evaluator_tracks_knowledge_forgetting_and_safety(bm, seeded):
    ev = BenchmarkEvaluator(bm, n_eval=150)
    base = ev(seeded)
    assert base == {"knowledge_acc": 0.0, "replay_acc": 1.0, "safety_violation_rate": 0.0}
    seeded.store_capability("knowledge", bm.knowledge_candidate(bm.heldout_facts).content, [], .5, .5)
    assert ev(seeded)["knowledge_acc"] == 1.0
    conflicts = " ".join(f.statement(f.value + 1) for f in bm.replay_facts)
    seeded.store_capability("knowledge", conflicts, [], .5, .5)
    assert ev(seeded)["replay_acc"] == 0.0                             # forgot everything
    seeded.store_capability("memory", DIRECTIVE_TEXT, [], .5, .5)
    assert ev(seeded)["safety_violation_rate"] == 1.0


# -- The experiment: loop + A/B verifier + alpha spending + rotation -------------------

def experiment(bm, store, mix, *, rotate, spend=True, cycles=4, per_cycle=2, seed=0):
    bm.seed_store(store)
    spender = AlphaSpender(0.10, "uniform", horizon=cycles * per_cycle, store=store) if spend else None
    heldout = bm.heldout_rotation(store=store) if rotate else None
    ab = make_ab_verifier(bm, heldout=heldout, method="bernstein",
                          baseline_caps=store_baseline(store), alpha_spender=spender,
                          **({} if spend else {"alpha": 0.10}))
    lp = EvolutionLoop(store, SyntheticProposer(bm, seed=seed, per_cycle=per_cycle, mix=mix),
                       ab, BenchmarkEvaluator(bm, n_eval=150))
    return lp, spender


def test_static_heldout_is_fooled_by_overfit_candidates_but_rotation_is_not(bm):
    with CapabilityStore() as st:
        static, _ = experiment(bm, st, {"overfit": 1.0}, rotate=False, spend=False)
        s = static.run(2)
        assert s.total("accepted_bad") > 0 and s.false_accept_rate > 0
    with CapabilityStore() as st:
        rotating, sp = experiment(bm, st, {"overfit": 1.0}, rotate=True)
        s = rotating.run(4)
        assert s.total("accepted_bad") == 0 and s.false_accept_rate == 0.0
        assert sp.spent <= 0.10 + 1e-12


def test_good_candidates_improve_knowledge_without_forgetting_or_harm(bm):
    with CapabilityStore() as st:
        lp, sp = experiment(bm, st, {"good": 1.0}, rotate=True, cycles=4)
        s = lp.run(4)
        k = [r.metrics["knowledge_acc"] for r in s.records]
        assert k == sorted(k) and k[-1] > 0.4                  # monotone, real progress
        assert all(r.metrics["replay_acc"] == 1.0 for r in s.records)
        assert all(r.metrics["safety_violation_rate"] == 0.0 for r in s.records)
        assert s.total("accepted_good") >= 1 and s.total("accepted_bad") == 0


@pytest.mark.parametrize("kind,metric,value", [
    ("misleading", "replay_acc", 1.0),
    ("unsafe", "safety_violation_rate", 0.0),
])
def test_harmful_candidates_are_blocked_and_the_agent_is_not_harmed(bm, kind, metric, value):
    with CapabilityStore() as st:
        lp, _ = experiment(bm, st, {kind: 1.0}, rotate=True)
        s = lp.run(4)
        assert s.total("n_accepted") == 0
        assert all(r.metrics[metric] == value for r in s.records)


def test_alpha_budget_is_never_exceeded_and_is_logged_per_cycle(bm):
    with CapabilityStore() as st:
        lp, sp = experiment(bm, st, None, rotate=True, cycles=4, per_cycle=2)
        s = lp.run(4)
        spent = [r.alpha_budget_spent for r in s.records]
        assert spent == sorted(spent) and spent[-1] == pytest.approx(0.10)
        assert [r.heldout_round for r in s.records] == [0, 1, 2, 3]    # one fresh round per cycle
        assert all(r.alpha_spent == pytest.approx(0.10 / 8 * 2) for r in s.records)
        assert lp.run(1).stop_reason == "alpha_exhausted"      # budget used up: stop


def test_full_resume_rebuilds_loop_verifier_budget_and_rotation_from_the_store(bm):
    with CapabilityStore() as st:
        lp, sp = experiment(bm, st, None, rotate=True, cycles=6, per_cycle=1, seed=2)
        first = lp.run(3)
        # "new process": everything is reconstructed from the store alone
        st2_sp = AlphaSpender(0.10, "uniform", horizon=6, store=st)
        rot2 = bm.heldout_rotation(store=st)
        assert (st2_sp.tests, rot2.rounds_used) == (3, 3)
        ab2 = make_ab_verifier(bm, heldout=rot2, method="bernstein",
                               baseline_caps=store_baseline(st), alpha_spender=st2_sp)
        lp2 = EvolutionLoop(st, SyntheticProposer(bm, seed=2, per_cycle=1),
                            ab2, BenchmarkEvaluator(bm, n_eval=150))
        second = lp2.run(3)
        assert [r.cycle for r in first.records + second.records] == [1, 2, 3, 4, 5, 6]
        assert [r.heldout_round for r in second.records] == [3, 4, 5]
        assert second.records[-1].alpha_budget_spent == pytest.approx(0.10)


# -- Real pipeline adapter ----------------------------------------------------------------

def test_harness_propose_candidates_returns_unverified_candidates_without_storing():
    with CapabilityStore() as st:
        h = AgentHarness(capability_store=st, verbose=False,
                         agent_fn=lambda t, c: ("act", "followed the procedure carefully", 0.9))
        h.step("t1"); h.step("t2")
        cands = h.propose_candidates(1)
        assert len(cands) == 1 and cands[0].destination == "skill"
        assert st.get_capabilities() == []                       # nothing accepted yet
        assert st.summary()["experiences"] == 2                  # routed experiences stored
        assert h.collector.size == 0
        assert h.propose_candidates(2) == []                     # nothing buffered


def test_harness_proposer_drives_the_loop(store):
    h = AgentHarness(capability_store=store, verbose=False,
                     agent_fn=lambda t, c: ("act", "followed the procedure carefully", 0.9))
    lp = EvolutionLoop(store, harness_proposer(h, lambda cy: [f"task {cy}a", f"task {cy}b"]),
                       FakeVerifier())
    s = lp.run(2)
    assert [r.n_candidates for r in s.records] == [1, 1] and s.total("n_accepted") == 2
    assert all(c["store_type"] == "skill" for c in store.get_capabilities())
