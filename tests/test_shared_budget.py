import threading

import pytest

from framework.alpha_spending import AlphaSpender, budget_status
from framework.benchmark import build_benchmark, make_ab_verifier, store_baseline
from framework.capability_store import CapabilityStore
from framework.distillation import CandidateCapability
from framework.evolution_gate import VerifiedEvolutionGate
from framework.verification import VerificationResult


# -- the counter is shared and atomic ---------------------------------------------

def test_update_meta_is_atomic_and_rolls_back_on_error():
    with CapabilityStore() as st:
        assert st.update_meta("n", lambda v: (v or 0) + 1) == 1
        assert st.update_meta("n", lambda v: v + 1) == 2
        with pytest.raises(RuntimeError):
            st.update_meta("n", lambda v: (_ for _ in ()).throw(RuntimeError("boom")))
        assert st.get_meta("n") == 2


def test_two_spenders_on_one_store_share_one_counter():
    with CapabilityStore() as st:
        a = AlphaSpender(0.10, "riemann", store=st)
        b = AlphaSpender(0.10, "riemann", store=st)       # both loaded at 0 tests
        ks = [a.next_alpha(), b.next_alpha(), a.next_alpha(), b.next_alpha()]
        assert ks == [a.alpha_at(k) for k in (1, 2, 3, 4)]        # no level is spent twice
        assert a.spent == pytest.approx(b.spent) == pytest.approx(
            sum(a.alpha_at(k) for k in range(1, 5)))
        assert a.tests == b.tests == 4
        assert st.get_meta(a.key)["tests"] == 4


def test_two_connections_to_one_file_share_the_budget(tmp_path):
    path = str(tmp_path / "s.db")
    with CapabilityStore(path) as s1, CapabilityStore(path) as s2:       # e.g. two processes
        a = AlphaSpender(0.10, "uniform", horizon=6, store=s1)
        b = AlphaSpender(0.10, "uniform", horizon=6, store=s2)
        levels = [x.next_alpha() for x in (a, b, a, b, a, b, a)]
        assert levels[:6] == [pytest.approx(0.10 / 6)] * 6 and levels[6] == 0.0
        assert a.exhausted and b.exhausted
        assert a.spent == pytest.approx(0.10)


def test_threads_never_double_spend():
    with CapabilityStore() as st:
        spenders = [AlphaSpender(0.10, "geometric", rate=0.9, store=st) for _ in range(4)]
        got, lock = [], threading.Lock()

        def work(sp):
            for _ in range(25):
                x = sp.next_alpha()
                with lock:
                    got.append(x)

        ts = [threading.Thread(target=work, args=(sp,)) for sp in spenders]
        [t.start() for t in ts]
        [t.join() for t in ts]
        ref = spenders[0]
        assert st.get_meta(ref.key)["tests"] == 100
        assert sorted(got) == sorted(ref.alpha_at(k) for k in range(1, 101))
        assert sum(got) <= 0.10 + 1e-12


def test_a_second_run_continues_where_the_first_stopped(tmp_path):
    path = str(tmp_path / "s.db")
    with CapabilityStore(path) as st:
        sp = AlphaSpender(0.10, "uniform", horizon=4, store=st)
        sp.next_alpha(); sp.next_alpha()
    with CapabilityStore(path) as st:                          # "run 2", fresh process
        sp = AlphaSpender(0.10, "uniform", horizon=4, store=st)
        assert sp.tests == 2 and sp.spent == pytest.approx(0.05) and not sp.exhausted
        sp.next_alpha(); sp.next_alpha()
        assert sp.exhausted and sp.next_alpha() == 0.0
        st_ = budget_status(st)
        assert st_["exhausted"] and st_["tests"] == 5 and st_["spent"] == pytest.approx(0.10)


def test_changed_schedule_is_refused_even_by_a_running_spender():
    with CapabilityStore() as st:
        AlphaSpender(0.10, "uniform", horizon=5, store=st)
        with pytest.raises(ValueError, match="differs"):
            AlphaSpender(0.20, "uniform", horizon=5, store=st)
        with pytest.raises(ValueError, match="differs"):
            AlphaSpender(0.10, "uniform", horizon=6, store=st)


def test_budget_status():
    with CapabilityStore() as st:
        assert budget_status(st) is None
        sp = AlphaSpender(0.10, "riemann", store=st)
        sp.next_alpha()
        s = budget_status(st)
        assert s["tests"] == 1 and s["remaining"] == pytest.approx(0.10 - s["spent"])
        assert not s["exhausted"] and s["schedule"] == "riemann"


# -- the gate enforces it store-wide --------------------------------------------------

def cand(dest="knowledge"):
    return CandidateCapability(dest, "Service A uses port: 1.", 0.8, 0.7, "s", [1], {})


def simulated(passed=True):
    return VerificationResult(cand(), 0.3, 0.1, 0.05, 0.2, 30, passed, "ok")


@pytest.fixture
def world():
    bm = build_benchmark(300, 300, 300, seed=0)
    st = CapabilityStore()
    bm.seed_store(st)
    yield bm, st
    st.close()


def ab(bm, st, **kw):
    return make_ab_verifier(bm, method="bernstein", baseline_caps=store_baseline(st), **kw)


def test_results_carry_who_paid(world):
    bm, st = world
    sp = AlphaSpender(0.10, "riemann", store=st)
    r = ab(bm, st, alpha_spender=sp).verify([bm.knowledge_candidate(bm.heldout_facts)])[0]
    assert (r.budget_key, r.budget_store_id) == (sp.key, st.store_id())
    plain = ab(bm, st, alpha=0.10).verify([bm.knowledge_candidate(bm.heldout_facts)])[0]
    assert plain.budget_key is None


def test_gate_accepts_budgeted_tests(world):
    bm, st = world
    sp = AlphaSpender(0.10, "uniform", horizon=3, store=st)
    r = ab(bm, st, alpha_spender=sp).verify([bm.knowledge_candidate(bm.heldout_facts)])
    assert r[0].passed
    assert VerifiedEvolutionGate(st).apply(r)[0].decision == "ACCEPT"


def test_gate_rejects_an_unbudgeted_pass_into_a_budgeted_store(world):
    bm, st = world
    AlphaSpender(0.10, "uniform", horizon=3, store=st)               # the store now has a budget
    r = ab(bm, st, alpha=0.10).verify([bm.knowledge_candidate(bm.heldout_facts)])   # fixed alpha
    assert r[0].passed
    n = len(st.get_capabilities())
    d = VerifiedEvolutionGate(st).apply(r)[0]
    assert d.decision == "REJECT" and "alpha budget" in d.reason
    assert len(st.get_capabilities()) == n
    assert "alpha budget" in st.get_evolution_log()[0]["reason"]
    assert VerifiedEvolutionGate(st, enforce_alpha_budget=False).apply(r)[0].decision == "ACCEPT"


def test_gate_rejects_simulated_results_and_spenders_from_other_stores(world):
    bm, st = world
    AlphaSpender(0.10, "uniform", horizon=3, store=st)
    assert VerifiedEvolutionGate(st).apply([simulated()])[0].decision == "REJECT"
    with CapabilityStore() as other:                                  # same key, different store
        sp = AlphaSpender(0.10, "uniform", horizon=3, store=other)
        r = ab(bm, st, alpha_spender=sp).verify([bm.knowledge_candidate(bm.heldout_facts)])
    assert r[0].passed
    assert VerifiedEvolutionGate(st).apply(r)[0].decision == "REJECT"


def test_a_store_without_a_budget_is_unchanged():
    with CapabilityStore() as st:
        assert VerifiedEvolutionGate(st).apply([simulated()])[0].decision == "ACCEPT"
        assert st.get_meta("alpha_budget_key") is None
