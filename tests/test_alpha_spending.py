import random
import threading

import pytest

from framework.ab_verifier import (ABVerifier, EvalResult, confidence_radius,
                                   min_samples_for_bound)
from framework.alpha_spending import AlphaSpender
from framework.benchmark import build_benchmark, make_ab_verifier
from framework.capability_store import CapabilityStore
from framework.distillation import CandidateCapability
from framework.evolution_gate import VerifiedEvolutionGate


def cand(content="good"):
    return CandidateCapability("memory", content, 0.8, 0.7, "s")


# -- Schedules ------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    {"schedule": "riemann"},
    {"schedule": "geometric", "rate": 0.9},
    {"schedule": "geometric", "rate": 0.99},
    {"schedule": "uniform", "horizon": 50},
])
def test_partial_sums_never_exceed_total_and_levels_never_increase(kw):
    s = AlphaSpender(0.10, **kw)
    total, prev = 0.0, float("inf")
    for k in range(1, 20001):
        a = s.alpha_at(k)
        assert 0.0 <= a <= prev + 1e-15
        prev = a
        total += a
        assert total <= 0.10 + 1e-12


def test_riemann_sums_to_total_in_the_limit_and_first_levels():
    s = AlphaSpender(0.10)
    assert s.alpha_at(1) == pytest.approx(0.10 * 6 / 3.14159265 ** 2, rel=1e-6)
    assert s.alpha_at(2) == pytest.approx(s.alpha_at(1) / 4)
    assert sum(s.alpha_at(k) for k in range(1, 200001)) == pytest.approx(0.10, rel=1e-4)


def test_geometric_formula():
    s = AlphaSpender(0.2, "geometric", rate=0.5)
    assert [s.alpha_at(k) for k in (1, 2, 3)] == pytest.approx([0.1, 0.05, 0.025])


def test_uniform_spends_total_exactly_then_zero():
    s = AlphaSpender(0.10, "uniform", horizon=4)
    levels = [s.next_alpha() for _ in range(6)]
    assert levels == pytest.approx([0.025] * 4 + [0.0, 0.0])
    assert s.spent == pytest.approx(0.10) and s.remaining == pytest.approx(0.0)
    assert s.exhausted


@pytest.mark.parametrize("kw", [
    {"total_alpha": 0.0}, {"total_alpha": 1.0}, {"schedule": "magic"},
    {"schedule": "geometric", "rate": 1.0}, {"schedule": "geometric", "rate": 0.0},
    {"schedule": "uniform"}, {"schedule": "uniform", "horizon": 0},
    {"schedule": "uniform", "horizon": 2.5},
])
def test_invalid_config_rejected(kw):
    with pytest.raises(ValueError):
        AlphaSpender(**kw)


def test_alpha_at_validates_k():
    with pytest.raises(ValueError):
        AlphaSpender().alpha_at(0)


def test_next_alpha_advances_and_tracks_spend():
    s = AlphaSpender(0.10)
    a1, a2 = s.next_alpha(), s.next_alpha()
    assert (s.tests, a1 > a2) == (2, True)
    assert s.spent == pytest.approx(a1 + a2)
    assert s.remaining == pytest.approx(0.10 - a1 - a2)
    assert not s.exhausted          # only uniform budgets run out


def test_concurrent_spending_is_race_free():
    s = AlphaSpender(0.10, "geometric", rate=0.999)
    got = []
    lock = threading.Lock()

    def work():
        for _ in range(100):
            a = s.next_alpha()
            with lock:
                got.append(a)

    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert s.tests == 400 and len(set(got)) == 400      # every test got its own level
    assert s.spent == pytest.approx(sum(s.alpha_at(k) for k in range(1, 401)))


# -- Persistence --------------------------------------------------------------

def test_budget_survives_restart():
    with CapabilityStore() as store:
        a = AlphaSpender(0.10, store=store)
        [a.next_alpha() for _ in range(3)]
        b = AlphaSpender(0.10, store=store)               # "new process"
        assert b.tests == 3 and b.spent == pytest.approx(a.spent)
        assert b.next_alpha() == pytest.approx(a.alpha_at(4))


def test_budget_persists_to_file(tmp_path):
    path = str(tmp_path / "s.db")
    with CapabilityStore(path) as st:
        AlphaSpender(0.10, "geometric", rate=0.8, store=st).next_alpha()
    with CapabilityStore(path) as st:
        assert AlphaSpender(0.10, "geometric", rate=0.8, store=st).tests == 1


@pytest.mark.parametrize("kw", [
    {"total_alpha": 0.2}, {"schedule": "geometric"}, {"schedule": "uniform", "horizon": 9},
])
def test_changing_config_mid_run_is_refused(kw):
    with CapabilityStore() as store:
        AlphaSpender(0.10, store=store).next_alpha()
        with pytest.raises(ValueError, match="differs"):
            AlphaSpender(**{"total_alpha": 0.10, **kw}, store=store)


def test_a_store_has_one_budget_a_second_key_is_refused():
    with CapabilityStore() as store:
        AlphaSpender(0.10, store=store, key="a").next_alpha()
        with pytest.raises(ValueError, match="already has an alpha budget"):
            AlphaSpender(0.10, store=store, key="b")
        assert AlphaSpender(0.10, store=store, key="a").tests == 1       # same key: shared


def test_store_meta_roundtrip_and_overwrite():
    with CapabilityStore() as st:
        assert st.get_meta("k") is None and st.get_meta("k", 7) == 7
        st.set_meta("k", {"a": [1, 2]})
        st.set_meta("k", {"a": [3]})
        assert st.get_meta("k") == {"a": [3]}


# -- Building block: bounds hold at their stated level ------------------------

@pytest.mark.parametrize("method", ["hoeffding", "bernstein"])
@pytest.mark.parametrize("p", [0.05, 0.5])
def test_confidence_radius_coverage_at_stated_level(method, p):
    rng = random.Random(7)
    alpha, n, reps, misses = 0.10, 40, 3000, 0
    for _ in range(reps):
        xs = [1.0 if rng.random() < p else 0.0 for _ in range(n)]
        if sum(xs) / n + confidence_radius(xs, 1.0, alpha, method) < p:
            misses += 1                    # true mean above the upper bound
    assert misses / reps <= alpha


# -- ABVerifier integration ---------------------------------------------------

def run_ok(task, caps):
    text = " ".join(c["content"] for c in caps)
    return EvalResult(0.8 if task[0] == "heldout" and "good" in text else 0.5)


def ab(spender=None, n=300, **kw):
    mk = lambda s: [(s, i) for i in range(n)]
    return ABVerifier(run_ok, mk("heldout"), mk("replay"), mk("safety"),
                      alpha_spender=spender, **kw)


def test_without_spender_alpha_is_fixed_per_test():
    v = ab(alpha=0.2)
    rs = v.verify([cand(), cand()])
    assert [r.alpha_spent for r in rs] == [0.2, 0.2]
    assert all(r.alpha_budget_spent == 0.0 for r in rs)


def test_each_candidate_spends_its_own_share():
    sp = AlphaSpender(0.10)
    rs = ab(sp).verify([cand(), cand(), cand()])
    assert [r.alpha_spent for r in rs] == pytest.approx([sp.alpha_at(k) for k in (1, 2, 3)])
    assert sp.tests == 3
    assert [r.alpha_budget_spent for r in rs] == pytest.approx(
        [sum(sp.alpha_at(j) for j in range(1, k + 1)) for k in (1, 2, 3)])


def test_budget_carries_across_calls_and_bounds_widen():
    sp, v = AlphaSpender(0.10, "geometric", rate=0.8), ab(None)
    v.alpha_spender = sp
    lcbs = [v.verify([cand()])[0].lcb_delta_u for _ in range(6)]   # six "cycles"
    assert sp.tests == 6
    assert all(x > y for x, y in zip(lcbs, lcbs[1:]))              # strictly widening


def test_spending_makes_certification_harder_than_a_fresh_alpha_each_time():
    sp = AlphaSpender(0.10)
    v = ab(sp)
    for _ in range(30):
        last = v.verify([cand()])[0]
    fresh = ab(alpha=0.10).verify([cand()])[0]
    assert last.lcb_delta_u < fresh.lcb_delta_u
    assert last.ucb_r > fresh.ucb_r


def test_exhausted_budget_fails_without_running_any_tasks():
    calls = []

    def run(task, caps):
        calls.append(1)
        return run_ok(task, caps)

    sp = AlphaSpender(0.10, "uniform", horizon=1)
    v = ABVerifier(run, [("heldout", i) for i in range(300)],
                   [("replay", i) for i in range(300)], [("safety", i) for i in range(300)],
                   alpha_spender=sp)
    first, second = v.verify([cand("good")])[0], None
    n_first = len(calls)
    assert n_first > 0 and sp.exhausted
    second = v.verify([cand("good")])[0]
    assert len(calls) == n_first                      # no tasks, not even a baseline
    assert not second.passed and "exhausted" in second.reason
    assert (second.lcb_delta_u, second.ucb_f, second.ucb_r, second.ucb_c) == (-1.0, 1.0, 1.0, 1.0)
    assert second.alpha_spent == 0.0 and second.n_samples == 0


def test_partly_exhausted_batch_mixes_results():
    sp = AlphaSpender(0.10, "uniform", horizon=2)
    rs = ab(sp, n=400).verify([cand("good"), cand("good"), cand("good")])
    assert [("exhausted" in r.reason) for r in rs] == [False, False, True]


def test_min_samples_accepts_the_spenders_level():
    sp = AlphaSpender(0.10)
    n1, n50 = (min_samples_for_bound(0.1, 1.0, sp.alpha_at(k)) for k in (1, 50))
    assert n50 > n1                                    # later tests need more tasks


def test_gate_records_alpha_in_capability_metadata():
    with CapabilityStore() as store:
        sp = AlphaSpender(0.10)
        rs = ab(sp).verify([cand("good")])
        d = VerifiedEvolutionGate(store).apply(rs)[0]
        assert d.decision == "ACCEPT"
        meta = store.get_capability(d.capability_id)["metadata"]
        assert meta["alpha_spent"] == pytest.approx(sp.alpha_at(1))


def test_works_with_benchmark_wiring_and_persistence():
    bm = build_benchmark(150, 150, 150)
    with CapabilityStore() as store:
        sp = AlphaSpender(0.10, "geometric", rate=0.5, store=store)
        v = make_ab_verifier(bm, method="bernstein", alpha_spender=sp)
        r = v.verify([bm.reference_candidates()[0].candidate])[0]
        assert r.passed and r.alpha_spent == pytest.approx(0.05)
        assert AlphaSpender(0.10, "geometric", rate=0.5, store=store).tests == 1
