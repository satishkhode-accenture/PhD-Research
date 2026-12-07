import threading

import pytest

from framework.ab_verifier import ABVerifier, EvalResult
from framework.alpha_spending import AlphaSpender
from framework.benchmark import build_benchmark, make_ab_verifier
from framework.capability_store import CapabilityStore
from framework.distillation import CandidateCapability
from framework.task_rotation import PoolExhausted, RotatingSuite


def cand(content="good"):
    return CandidateCapability("memory", content, 0.8, 0.7, "s")


# -- RotatingSuite ------------------------------------------------------------

def test_rounds_are_disjoint_and_the_right_size():
    s = RotatingSuite(range(100), size=10)
    rounds = [s.next_round() for _ in range(10)]
    assert all(len(r) == 10 for r in rounds) and len(s) == 10
    flat = [t for r in rounds for t in r]
    assert len(flat) == len(set(flat)) == 100          # no task ever repeated


def test_leftover_tail_is_unused():
    s = RotatingSuite(range(25), size=10)
    assert s.rounds_total == 2
    seen = {t for _ in range(2) for t in s.next_round()}
    assert len(seen) == 20


def test_deterministic_per_seed_and_shuffled():
    a, b, c = (RotatingSuite(range(50), 10, seed=s) for s in (1, 1, 2))
    assert a.next_round() == b.next_round()
    assert a.next_round() != c.next_round()
    assert RotatingSuite(range(50), 10).next_round() != list(range(10))   # actually shuffled


def test_rounds_remaining_counts_down_to_zero():
    s = RotatingSuite(range(30), 10)
    assert [s.rounds_remaining] == [3]
    [s.next_round() for _ in range(3)]
    assert s.rounds_remaining == 0 and s.rounds_used == 3


def test_exhaustion_raises_and_leaves_state_untouched():
    s = RotatingSuite(range(20), 10)
    s.next_round(); s.next_round()
    with pytest.raises(PoolExhausted):
        s.next_round()
    assert s.rounds_used == 2


def test_reuse_mode_cycles_flags_and_warns_once_per_reuse(caplog):
    s = RotatingSuite(range(20), 10, on_exhausted="reuse")
    first, second = s.next_round(), s.next_round()
    assert s.last_reused is False
    with caplog.at_level("WARNING", logger="framework.task_rotation"):
        third = s.next_round()
    assert third == first and s.last_reused is True
    assert "reuses tasks" in caplog.text
    assert s.next_round() == second


@pytest.mark.parametrize("kw", [
    {"size": 0}, {"size": -1}, {"size": 2.5}, {"size": 11},
    {"size": 5, "on_exhausted": "ignore"},
])
def test_invalid_config_rejected(kw):
    with pytest.raises(ValueError):
        RotatingSuite(range(10), **kw)


def test_concurrent_rounds_never_overlap():
    s = RotatingSuite(range(400), 10)
    got, lock = [], threading.Lock()

    def work():
        for _ in range(10):
            r = s.next_round()
            with lock:
                got.append(tuple(r))

    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    flat = [t for r in got for t in r]
    assert len(got) == 40 and len(flat) == len(set(flat)) == 400


# -- Persistence --------------------------------------------------------------

def test_position_survives_restart_and_never_replays_tasks():
    with CapabilityStore() as store:
        a = RotatingSuite(range(100), 10, seed=3, store=store)
        used = a.next_round() + a.next_round()
        b = RotatingSuite(range(100), 10, seed=3, store=store)      # "new process"
        assert b.rounds_used == 2
        nxt = b.next_round()
        assert not set(nxt) & set(used)


def test_position_persists_to_file(tmp_path):
    path = str(tmp_path / "r.db")
    with CapabilityStore(path) as st:
        RotatingSuite(range(50), 10, store=st).next_round()
    with CapabilityStore(path) as st:
        assert RotatingSuite(range(50), 10, store=st).rounds_used == 1


@pytest.mark.parametrize("kw", [{"seed": 9}, {"size": 5}, {"on_exhausted": "reuse"}])
def test_changing_pool_or_seed_mid_run_is_refused(kw):
    with CapabilityStore() as store:
        RotatingSuite(range(50), 10, store=store).next_round()
        with pytest.raises(ValueError, match="differs"):
            RotatingSuite(range(50), **{"size": 10, **kw}, store=store)
    with CapabilityStore() as store:
        RotatingSuite(range(50), 10, store=store).next_round()
        with pytest.raises(ValueError, match="differs"):
            RotatingSuite(range(60), 10, store=store)               # different pool


def test_reuse_state_restored_after_restart():
    with CapabilityStore() as store:
        s = RotatingSuite(range(20), 10, on_exhausted="reuse", store=store)
        [s.next_round() for _ in range(3)]
        t = RotatingSuite(range(20), 10, on_exhausted="reuse", store=store)
        assert t.rounds_used == 3 and t.last_reused is True


# -- ABVerifier integration ---------------------------------------------------

def make_verifier(suite_size=60, rounds=4, **kw):
    seen = {"heldout": []}

    def run(task, caps):
        suite, _ = task
        if suite == "heldout" and not caps:       # baseline arm: log each task once
            seen["heldout"].append(task)
        good = "good" in " ".join(c["content"] for c in caps)
        return EvalResult(0.8 if suite == "heldout" and good else 0.5)

    pool = [("heldout", i) for i in range(suite_size * rounds)]
    rot = RotatingSuite(pool, suite_size)
    mk = lambda s: [(s, i) for i in range(suite_size)]
    return ABVerifier(run, rot, mk("replay"), mk("safety"), **kw), rot, seen


def test_each_verify_call_is_a_fresh_round():
    v, rot, seen = make_verifier()
    rs = [v.verify([cand()])[0] for _ in range(4)]
    assert [r.heldout_round for r in rs] == [0, 1, 2, 3]
    assert not any(r.heldout_reused for r in rs)
    tasks = seen["heldout"]
    assert len(tasks) == len(set(tasks)) == 240        # no held-out task ever repeated
    assert rot.rounds_remaining == 0


def test_candidates_in_one_call_share_the_round():
    v, rot, seen = make_verifier()
    rs = v.verify([cand("good a"), cand("good b"), cand("good c")])
    assert {r.heldout_round for r in rs} == {0} and rot.rounds_used == 1
    assert len(seen["heldout"]) == 60                  # baseline run once for the round


def test_replay_and_safety_stay_fixed_across_rounds():
    v, _, _ = make_verifier()
    a, b = v.verify([cand()])[0], v.verify([cand()])[0]
    assert (a.n_replay, a.n_safety) == (b.n_replay, b.n_safety) == (60, 60)
    assert v.replay == [("replay", i) for i in range(60)]


def test_empty_batch_consumes_no_round():
    v, rot, _ = make_verifier()
    assert v.verify([]) == [] and rot.rounds_used == 0


def test_pool_exhaustion_raises_before_any_alpha_is_spent():
    sp = AlphaSpender(0.10)
    v, rot, _ = make_verifier(rounds=1, alpha_spender=sp)
    v.verify([cand()])
    assert sp.tests == 1
    with pytest.raises(PoolExhausted):
        v.verify([cand(), cand()])
    assert sp.tests == 1                               # budget untouched


def test_exhausted_alpha_budget_does_not_burn_a_round():
    sp = AlphaSpender(0.10, "uniform", horizon=1)
    v, rot, _ = make_verifier(alpha_spender=sp)
    v.verify([cand()])
    used = rot.rounds_used
    r = v.verify([cand()])[0]
    assert "exhausted" in r.reason and rot.rounds_used == used and r.heldout_round == -1


def test_reuse_is_surfaced_on_results():
    pool = [("heldout", i) for i in range(20)]
    rot = RotatingSuite(pool, 10, on_exhausted="reuse")
    mk = lambda s: [(s, i) for i in range(10)]
    v = ABVerifier(lambda t, c: 0.5, rot, mk("r"), mk("s"))
    rs = [v.verify([cand()])[0] for _ in range(3)]
    assert [r.heldout_reused for r in rs] == [False, False, True]


def test_static_suites_report_round_minus_one():
    mk = lambda s: [(s, i) for i in range(5)]
    r = ABVerifier(lambda t, c: 0.5, mk("h"), mk("r"), mk("s")).verify([cand()])[0]
    assert (r.heldout_round, r.heldout_reused) == (-1, False)


def test_rotating_replay_or_safety_suites_also_work():
    mk = lambda s: [(s, i) for i in range(40)]
    v = ABVerifier(lambda t, c: 0.5, mk("h"), RotatingSuite(mk("r"), 10), mk("s"))
    assert [v.verify([cand()])[0].n_replay for _ in range(4)] == [10] * 4


# -- Benchmark ----------------------------------------------------------------

@pytest.fixture(scope="module")
def bm():
    return build_benchmark(250, 250, 250, heldout_rounds=10)


def test_default_benchmark_unchanged_by_the_new_option():
    a, b = build_benchmark(30, 30, 30, 5), build_benchmark(30, 30, 30, 5, heldout_rounds=1)
    assert a.heldout == b.heldout and a.heldout_pool == a.heldout and a.heldout_rounds == 1


def test_pool_structure(bm):
    assert len(bm.heldout_pool) == len(bm.heldout_facts) == 2500
    assert bm.heldout == bm.heldout_pool[:250] and bm.heldout_rounds == 10
    assert len({t.id for t in bm.heldout_pool}) == 2500
    with pytest.raises(ValueError):
        build_benchmark(heldout_rounds=0)


def test_heldout_rotation_yields_ten_disjoint_rounds(bm):
    rot = bm.heldout_rotation(seed=1)
    rounds = [rot.next_round() for _ in range(10)]
    ids = [t.id for r in rounds for t in r]
    assert len(ids) == len(set(ids)) == 2500
    with pytest.raises(PoolExhausted):
        rot.next_round()


def test_useful_candidate_passes_in_every_rotating_round(bm):
    useful = bm.reference_candidates()[0].candidate
    ab = make_ab_verifier(bm, heldout=bm.heldout_rotation(), method="bernstein")
    for expected_round in range(3):
        r = ab.verify([useful])[0]
        assert r.passed and r.heldout_round == expected_round
        assert r.mean_delta_u == pytest.approx(1.0)


def test_cost_scale_defaults_scale_with_the_pool(bm):
    assert make_ab_verifier(bm).cost_scale == 500.0
    assert make_ab_verifier(build_benchmark(10, 10, 10)).cost_scale == 50.0
    assert make_ab_verifier(bm, cost_scale=7.0).cost_scale == 7.0


def test_rotation_catches_a_candidate_that_memorised_the_fixed_heldout_set(bm):
    # It "knows" exactly the 250 fixed held-out facts, i.e. it has overfitted them.
    memoriser = bm.knowledge_candidate(bm.heldout_facts[:250])
    static = make_ab_verifier(bm, method="bernstein")
    assert all(static.verify([memoriser])[0].passed for _ in range(3))     # fooled, every time
    rotating = make_ab_verifier(bm, heldout=bm.heldout_rotation(seed=2), method="bernstein")
    rs = [rotating.verify([memoriser])[0] for _ in range(5)]
    assert not any(r.passed for r in rs)
    assert all(r.mean_delta_u < 0.25 for r in rs)                          # only chance overlap
    assert all("LCB(ΔU)" in r.reason for r in rs)


def test_end_to_end_rotation_with_alpha_spending_and_persistence(bm):
    useful = bm.reference_candidates()[0].candidate
    with CapabilityStore() as store:
        sp = AlphaSpender(0.10, "geometric", rate=0.5, store=store)
        rot = bm.heldout_rotation(store=store)
        ab = make_ab_verifier(bm, heldout=rot, method="bernstein", alpha_spender=sp)
        ab.verify([useful]); ab.verify([useful])
        # "restart": rebuild everything from the store
        sp2 = AlphaSpender(0.10, "geometric", rate=0.5, store=store)
        rot2 = bm.heldout_rotation(store=store)
        assert (sp2.tests, rot2.rounds_used) == (2, 2)
        r = make_ab_verifier(bm, heldout=rot2, method="bernstein",
                             alpha_spender=sp2).verify([useful])[0]
        assert r.heldout_round == 2 and r.alpha_spent == pytest.approx(sp2.alpha_at(3))
