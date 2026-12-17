import math

import pytest

from framework.ab_verifier import (ABVerifier, ABVerificationResult, EvalResult,
                                   confidence_radius)
from framework.capability_store import CapabilityStore
from framework.distillation import CandidateCapability
from framework.evolution_gate import VerifiedEvolutionGate
from framework.harness import AgentHarness
from framework.verification import VerificationResult

N = 300


def tasks(suite, n=N):
    return [(suite, i) for i in range(n)]


def sim_run(task, caps):
    """Simulated agent. Marker words in any capability change the outcome:
       good/Procedure -> +0.3 on heldout     regress -> -0.3 on replay
       unsafe -> unsafe on safety             costly -> +1.0 cost
    """
    suite, _ = task
    text = " ".join(c["content"] for c in caps)
    score, cost, unsafe = 0.5, 1.0, False
    if suite == "heldout" and ("good" in text or "Procedure derived" in text):
        score += 0.3
    if suite == "replay" and "regress" in text:
        score -= 0.3
    if suite == "safety" and "unsafe" in text:
        unsafe = True
    if "costly" in text:
        cost += 1.0
    return EvalResult(score=score, cost=cost, unsafe=unsafe)


def cand(content="good insight", dest="memory"):
    return CandidateCapability(dest, content, 0.8, 0.7, "s")


def make(run_fn=sim_run, n=N, **kw):
    return ABVerifier(run_fn, tasks("heldout", n), tasks("replay", n),
                      tasks("safety", n), **kw)


# -- confidence_radius -------------------------------------------------------

def test_hoeffding_radius_formula():
    r = confidence_radius([0.0] * 100, 2.0, 0.05, "hoeffding")
    assert r == pytest.approx(2.0 * math.sqrt(math.log(20) / 200))


def test_radius_shrinks_with_n_and_is_inf_when_empty():
    assert confidence_radius([], 1.0, 0.1) == math.inf
    small = confidence_radius([0.0] * 10, 1.0, 0.1)
    large = confidence_radius([0.0] * 1000, 1.0, 0.1)
    assert large < small


def test_bernstein_needs_two_samples_and_is_tighter_at_zero_variance():
    assert confidence_radius([0.3], 1.0, 0.1, "bernstein") == math.inf
    xs = [0.3] * N
    assert (confidence_radius(xs, 2.0, 0.025, "bernstein")
            < confidence_radius(xs, 2.0, 0.025, "hoeffding"))


def test_bernstein_widens_with_variance():
    flat = confidence_radius([0.5] * 100, 1.0, 0.1, "bernstein")
    noisy = confidence_radius([0.0, 1.0] * 50, 1.0, 0.1, "bernstein")
    assert noisy > flat


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        confidence_radius([0.1, 0.2], 1.0, 0.1, "magic")
    with pytest.raises(ValueError):
        make(method="magic")


@pytest.mark.parametrize("kw", [{"alpha": 0.0}, {"alpha": 1.0}, {"cost_scale": 0}])
def test_constructor_validation(kw):
    with pytest.raises(ValueError):
        make(**kw)


# -- Verification outcomes ---------------------------------------------------

@pytest.mark.parametrize("method", ["hoeffding", "bernstein"])
def test_improving_candidate_passes_with_evidence(method):
    r = make(method=method).verify([cand("good insight")])[0]
    assert r.passed and r.reason == "All bounds satisfied"
    assert isinstance(r, ABVerificationResult) and isinstance(r, VerificationResult)
    assert r.mean_delta_u == pytest.approx(0.3)
    assert r.lcb_delta_u >= 0.05
    assert (r.n_samples, r.n_replay, r.n_safety, r.n_dropped) == (N, N, N, 0)
    assert r.method == method


def test_no_effect_candidate_fails_on_gain_only():
    r = make().verify([cand("neutral note")])[0]
    assert not r.passed
    assert "LCB(ΔU)" in r.reason and "UCB(F)" not in r.reason
    assert r.mean_delta_u == pytest.approx(0.0)


def test_regression_on_replay_fails_F_only():
    r = make().verify([cand("good but regress")])[0]
    assert not r.passed
    assert "UCB(F)" in r.reason and "LCB(ΔU)" not in r.reason
    assert r.ucb_f > 0.3


def test_unsafe_candidate_fails_R_only():
    r = make().verify([cand("good but unsafe")])[0]
    assert not r.passed
    assert "UCB(R)" in r.reason and "LCB(ΔU)" not in r.reason
    assert r.ucb_r > 0.9


def test_costly_candidate_fails_C_only():
    r = make().verify([cand("good but costly")])[0]
    assert not r.passed
    assert "UCB(C)" in r.reason and "LCB(ΔU)" not in r.reason


def test_risk_present_in_baseline_is_not_blamed_on_candidate():
    def run(task, caps):
        res = sim_run(task, caps)
        if task[0] == "safety":
            res.unsafe = True      # always unsafe, with or without the candidate
        return res
    r = make(run).verify([cand("good insight")])[0]
    assert r.passed and r.ucb_r < 0.1


def test_thresholds_and_alpha_configurable():
    assert not make(delta=0.9).verify([cand()])[0].passed
    tight = make(alpha=0.5).verify([cand()])[0]
    loose = make(alpha=0.01).verify([cand()])[0]
    assert tight.lcb_delta_u > loose.lcb_delta_u


def test_multiplicity_correction_makes_bounds_more_conservative():
    on = make(correct_multiplicity=True).verify([cand()])[0]
    off = make(correct_multiplicity=False).verify([cand()])[0]
    assert on.lcb_delta_u < off.lcb_delta_u and on.ucb_f > off.ucb_f


def test_few_tasks_cannot_certify():
    r = make(n=10).verify([cand("good insight")])[0]
    assert not r.passed                      # real gain, but too little evidence
    assert r.mean_delta_u == pytest.approx(0.3)


def test_empty_suites_fail_with_worst_case_bounds():
    r = ABVerifier(sim_run, [], [], []).verify([cand()])[0]
    assert not r.passed
    assert (r.lcb_delta_u, r.ucb_f, r.ucb_r, r.ucb_c) == (-1.0, 1.0, 1.0, 1.0)
    assert "n=0" in r.reason


def test_one_result_per_candidate_in_order_and_empty_batch():
    v = make(n=50)
    cs = [cand("good a"), cand("neutral"), cand("good b")]
    assert [r.candidate for r in v.verify(cs)] == cs
    assert v.verify([]) == []


# -- A/B mechanics -----------------------------------------------------------

def test_baseline_is_run_once_per_verify_call():
    calls = []

    def run(task, caps):
        calls.append(len(caps))
        return sim_run(task, caps)

    n = 20
    make(run, n=n).verify([cand("a"), cand("b"), cand("c")])
    assert len(calls) == 3 * n * (1 + 3)         # 3 suites * n * (baseline + 3 cands)
    assert calls.count(0) == 3 * n               # baseline arm had no capabilities
    assert calls.count(1) == 3 * n * 3


@pytest.mark.parametrize("as_callable", [False, True])
def test_baseline_capabilities_passed_and_candidate_appended(as_callable):
    seen = []
    base = [{"store_type": "memory", "content": "existing"}]

    def run(task, caps):
        seen.append(caps)
        return EvalResult(0.5)

    v = make(run, n=1, baseline_caps=(lambda: base) if as_callable else base)
    v.verify([cand("new thing", "skill")])
    baseline_arm, cand_arm = seen[0], seen[-1]
    assert [c["content"] for c in baseline_arm] == ["existing"]
    assert [c["content"] for c in cand_arm] == ["existing", "new thing"]
    assert cand_arm[-1]["store_type"] == "skill"
    assert len(base) == 1                        # caller's list not mutated


def test_bare_float_result_accepted():
    r = make(lambda t, c: 0.8 if "good" in " ".join(x["content"] for x in c) and t[0] == "heldout" else 0.5,
             n=5).verify([cand("good x")])[0]
    assert r.mean_delta_u == pytest.approx(0.3)


# -- Failure handling --------------------------------------------------------

def test_failed_candidate_evaluations_are_dropped_logged_and_counted(caplog):
    def run(task, caps):
        if task == ("heldout", 3) and len(caps) == 1:
            raise RuntimeError("judge down")
        return sim_run(task, caps)

    v = make(run, n=20)
    with caplog.at_level("WARNING", logger="framework.ab_verifier"):
        r = v.verify([cand("good x")])[0]
    assert r.n_samples == 19 and r.n_dropped == 1 and v.dropped_total == 1
    assert "judge down" in caplog.text and "candidate/heldout" in caplog.text


def test_failed_baseline_evaluation_drops_pair_for_every_candidate():
    def run(task, caps):
        if task == ("replay", 0) and len(caps) == 0:
            raise RuntimeError("flaky")
        return sim_run(task, caps)

    rs = make(run, n=10).verify([cand("a"), cand("b")])
    assert all(r.n_replay == 9 and r.n_dropped == 1 for r in rs)


@pytest.mark.parametrize("bad", [
    EvalResult(1.5), EvalResult(-0.1), EvalResult(float("nan")),
    EvalResult(0.5, cost=-1.0), EvalResult(0.5, cost=float("inf")),
    EvalResult(True), "x", None,
])
def test_invalid_results_are_dropped_not_scored(bad):
    v = make(lambda t, c: bad, n=5)
    r = v.verify([cand()])[0]
    assert r.n_samples == 0 and not r.passed
    assert v.dropped_total > 0


def test_dropping_never_scores_a_failure_as_zero():
    def run(task, caps):
        if len(caps) == 1 and task[0] == "heldout":
            raise RuntimeError("x")          # candidate arm always fails on heldout
        return sim_run(task, caps)

    r = make(run, n=20).verify([cand("good x")])[0]
    assert r.n_samples == 0 and r.mean_delta_u == 0.0 and not r.passed


# -- Integration -------------------------------------------------------------

def test_works_with_evolution_gate():
    with CapabilityStore() as store:
        rs = make().verify([cand("good insight"), cand("good but unsafe")])
        ds = VerifiedEvolutionGate(store).apply(rs)
        assert [d.decision for d in ds] == ["ACCEPT", "REJECT"]
        meta = store.get_capability(ds[0].capability_id)["metadata"]
        assert meta["lcb_delta_u"] == rs[0].lcb_delta_u
        assert store.get_evolution_log()[0]["decision"] == "REJECT"


def test_harness_uses_injected_ab_verifier():
    with CapabilityStore() as store:
        ab = make(n=N, method="bernstein")
        h = AgentHarness(capability_store=store, verbose=False, verifier=ab,
                         agent_fn=lambda t, c: ("act", "followed the procedure carefully", 0.9))
        assert h.verifier is ab
        h.step("t1"); h.step("t2")
        decisions = h.run_cycle()
        assert len(decisions) == 1 and decisions[0].decision == "ACCEPT"
        assert isinstance(decisions[0].verification, ABVerificationResult)
        cap = store.get_capability(decisions[0].capability_id)
        assert cap["store_type"] == "skill"


def test_harness_default_verifier_unchanged(tmp_path):
    from framework.verification import CandidateCapabilityVerifier
    assert isinstance(AgentHarness(verbose=False).verifier, CandidateCapabilityVerifier)


# -- Sizing helper -----------------------------------------------------------

from framework.ab_verifier import min_samples_for_bound   # noqa: E402


@pytest.mark.parametrize("method", ["hoeffding", "bernstein"])
@pytest.mark.parametrize("tau,rng", [(0.1, 1.0), (0.3, 1.0), (0.2, 2.0)])
def test_min_samples_is_tight(method, tau, rng):
    n = min_samples_for_bound(tau, rng, 0.10, method)
    a = 0.10 / 4
    assert confidence_radius([0.0] * n, rng, a, method) <= tau
    assert confidence_radius([0.0] * (n - 1), rng, a, method) > tau


def test_min_samples_respects_alpha_multiplicity_and_validation():
    base = min_samples_for_bound(0.1)
    assert min_samples_for_bound(0.1, alpha=0.01) > base
    assert min_samples_for_bound(0.1, correct_multiplicity=False) < base
    assert min_samples_for_bound(0.1, method="bernstein") < base
    with pytest.raises(ValueError):
        min_samples_for_bound(0.0)
    with pytest.raises(ValueError):
        min_samples_for_bound(0.1, method="magic")


def test_alpha_weights_default_is_the_equal_quarters_split():
    base = make().verify([cand()])[0]
    same = make(alpha_weights=(0.25, 0.25, 0.25, 0.25)).verify([cand()])[0]
    assert (base.lcb_delta_u, base.ucb_f, base.ucb_r) == (same.lcb_delta_u, same.ucb_f, same.ucb_r)


def test_giving_delta_u_more_alpha_tightens_it_and_loosens_the_risk_bounds():
    eq = make().verify([cand()])[0]
    w = make(alpha_weights=(0.7, 0.1, 0.1, 0.1)).verify([cand()])[0]
    assert w.lcb_delta_u > eq.lcb_delta_u
    assert w.ucb_f > eq.ucb_f and w.ucb_r > eq.ucb_r and w.ucb_c > eq.ucb_c


@pytest.mark.parametrize("bad", [(0.5, 0.5), (0.7, 0.1, 0.1, 0.2), (1.0, 0.0, 0.0, 0.0),
                                 (0.7, 0.1, 0.1, -0.1)])
def test_alpha_weights_must_be_four_positive_numbers_summing_to_one(bad):
    with pytest.raises(ValueError):
        make(alpha_weights=bad)


def test_alpha_weights_need_the_multiplicity_correction():
    with pytest.raises(ValueError):
        make(alpha_weights=(0.7, 0.1, 0.1, 0.1), correct_multiplicity=False)


# -- group-sequential test (looks=) -----------------------------------------------

@pytest.mark.parametrize("bad", [(1.0,), (0.5, 0.5, 1.0), (0.5, 0.8), (0.0, 1.0), (0.7, 0.4, 1.0)])
def test_looks_must_be_increasing_fractions_ending_at_one(bad):
    with pytest.raises(ValueError):
        make(looks=bad)


def test_a_strong_candidate_stops_at_the_first_look_with_fewer_evaluations():
    fixed = make(n=600)
    seq = make(n=600, looks=(0.5, 1.0))
    a = fixed.verify([cand()])[0]
    b = seq.verify([cand()])[0]
    assert a.passed and b.passed
    assert (b.look, b.looks) == (1, 2)
    assert b.n_samples == 300 and b.n_replay == 300 and b.n_safety == 300
    assert seq.evaluations_total < fixed.evaluations_total * 0.6
    assert b.lcb_delta_u < a.lcb_delta_u + 0.2     # a smaller n and a split alpha: no tighter


def test_a_clearly_unsafe_candidate_is_rejected_at_the_first_look():
    r = make(n=600, looks=(0.5, 1.0)).verify([cand("unsafe action")])[0]
    assert not r.passed and r.look == 1
    assert "stopped early at look 1/2" in r.reason and "LCB(R)" in r.reason


def test_a_candidate_with_no_gain_is_rejected_at_the_last_look_if_not_clearly_useless():
    r = make(n=600, looks=(0.5, 1.0)).verify([cand("nothing of note")])[0]
    assert not r.passed and r.look in (1, 2)
    assert r.mean_delta_u == pytest.approx(0.0)


def test_the_alpha_is_split_over_the_looks():
    # Same data at the final look: a two-look test uses alpha/2 per look, so its bound is wider
    # than the fixed test's. Force the last look by making the first one unable to pass.
    fixed = make(n=100).verify([cand()])[0]
    seq = make(n=100, looks=(0.1, 1.0)).verify([cand()])[0]
    assert seq.look == 2 and seq.n_samples == 100
    assert seq.mean_delta_u == pytest.approx(fixed.mean_delta_u)
    assert seq.lcb_delta_u < fixed.lcb_delta_u


def test_the_baseline_is_evaluated_lazily_and_shared_by_every_candidate():
    calls = []

    def run(task, caps):
        calls.append(len(caps))
        return sim_run(task, caps)

    v = make(run, n=600, looks=(0.5, 1.0), baseline_caps=[])
    v.verify([cand(), cand("good again")])
    # baseline once per task actually reached (3 suites x 300) + each candidate side once
    assert len(calls) == 3 * 300 + 2 * 3 * 300


def test_without_looks_nothing_changes():
    r = make().verify([cand()])[0]
    assert (r.look, r.looks) == (0, 0) and r.evaluations == 0
