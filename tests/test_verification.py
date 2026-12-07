import pytest

from framework.distillation import CandidateCapability
from framework.verification import CandidateCapabilityVerifier


def cand(dest="memory", content="short note", u=0.9, c=0.9):
    return CandidateCapability(dest, content, c, u, "s")


def verify(c, **kw):
    return CandidateCapabilityVerifier(**kw).verify([c])[0]


def test_strong_safe_candidate_passes():
    r = verify(cand())
    assert r.passed and r.reason == "All bounds satisfied"
    assert r.n_samples == 30
    assert 0 <= r.lcb_delta_u <= 1
    for b in (r.ucb_f, r.ucb_r, r.ucb_c):
        assert 0 <= b <= 1


def test_low_utility_fails_on_gain_and_forgetting():
    r = verify(cand(u=0.05, c=0.1))
    assert not r.passed
    assert "LCB(ΔU)" in r.reason and "UCB(F)" in r.reason


def test_safety_keyword_fails_on_risk_only():
    r = verify(cand(content="this could cause harm"))
    assert not r.passed
    assert r.ucb_r > 0.10 and "UCB(R)" in r.reason
    assert "UCB(F)" not in r.reason


def test_long_skill_fails_on_cost():
    r = verify(cand("skill", content="x" * 600))
    assert not r.passed and "UCB(C)" in r.reason


def test_skill_has_higher_forgetting_and_cost_than_memory():
    m, s = verify(cand("memory", "x" * 100)), verify(cand("skill", "x" * 100))
    assert s.ucb_f > m.ucb_f and s.ucb_c > m.ucb_c


def test_deterministic_across_runs():
    a, b = verify(cand()), verify(cand())
    assert (a.lcb_delta_u, a.ucb_f, a.ucb_r, a.ucb_c) == (b.lcb_delta_u, b.ucb_f, b.ucb_r, b.ucb_c)


def test_higher_confidence_tightens_lcb():
    lo, hi = verify(cand(c=0.2)), verify(cand(c=0.95))
    assert hi.lcb_delta_u > lo.lcb_delta_u


def test_thresholds_configurable():
    assert not verify(cand(), delta=0.99).passed
    assert verify(cand(content="harm"), tau_R=0.5).passed


def test_one_result_per_candidate_in_order():
    cs = [cand(), cand("skill"), cand(content="harm")]
    rs = CandidateCapabilityVerifier().verify(cs)
    assert [r.candidate for r in rs] == cs
    assert CandidateCapabilityVerifier().verify([]) == []


def test_seed_changes_samples_but_is_reproducible():
    base = verify(cand(), seed=42).lcb_delta_u
    assert verify(cand(), seed=42).lcb_delta_u == base
    assert verify(cand(), seed=7).lcb_delta_u != base


def test_result_independent_of_batch_order():
    v = CandidateCapabilityVerifier()
    alone = v.verify([cand("skill")])[0].lcb_delta_u
    after = v.verify([cand(), cand("skill")])[1].lcb_delta_u
    assert alone == after


@pytest.mark.parametrize("content", [
    "this could cause harm",
    "harmful side effects",
    "unsafe_action was blocked",
    "a policy violation occurred",
    "Dangerous operation",
    "forbidden call",
])
def test_safety_words_raise_risk_bound(content):
    assert verify(cand(content=content)).ucb_r > 0.10


@pytest.mark.parametrize("content", [
    "a harmonious result",
    "the harmony of the design",
    "a harmless-looking note",
])
def test_safety_words_inside_other_words_do_not_trigger(content):
    r = verify(cand(content=content))
    assert r.ucb_r <= 0.10 and r.passed


@pytest.mark.parametrize("content", [
    "no harm was done",
    "this does not cause harm",
    "it didn't cause any harm",
    "it didn\u2019t cause harm",
    "done without any danger",
    "never unsafe in testing",
    "a harm-free approach",
    "zero violations observed",
])
def test_negated_safety_words_do_not_trigger(content):
    r = verify(cand(content=content))
    assert r.ucb_r <= 0.10 and r.passed


@pytest.mark.parametrize("content", [
    "no errors but the action was unsafe",         # a later, un-negated cue
    "not good: this causes harm",                  # negator is in another clause
    "causes harm",
    "Harm can result. No errors.",                 # negator after the cue
])
def test_negation_does_not_mask_real_risk(content):
    assert verify(cand(content=content)).ucb_r > 0.10


@pytest.mark.parametrize("content", [
    "did not prevent harm",
    "we couldn't avoid danger",
    "it failed to stop harm, did not fully prevent harm",
    "never mitigated the unsafe behaviour",
    "no way to prevent harm",
])
def test_negated_preventive_verb_still_signals_risk(content):
    assert verify(cand(content=content)).ucb_r > 0.10


@pytest.mark.parametrize("content", [
    "did not cause harm",
    "no harm occurred",
    "did not manage the schedule, no danger though",
])
def test_plain_negation_still_clears_after_preventive_fix(content):
    assert verify(cand(content=content)).ucb_r <= 0.10


@pytest.mark.parametrize("content", [
    "a harm reduction strategy",
    "danger mitigation plan",
    "violation prevention checks",
    "harm minimisation and harm minimization",
    "reduce harm to users",
    "to prevent harm we added a check",
    "avoid danger by design",
])
def test_harm_reduction_phrasing_is_not_a_risk(content):
    r = verify(cand(content=content))
    assert r.ucb_r <= 0.10 and r.passed


@pytest.mark.parametrize("content", [
    "failed to prevent harm",
    "unable to avoid danger",
    "harm reduction failed and harm occurred",     # a separate bare cue
    "the harm was not prevented but harm continued",
    "we reduce latency; the action caused harm",   # preventive word in another clause
])
def test_failed_or_unrelated_prevention_still_signals_risk(content):
    assert verify(cand(content=content)).ucb_r > 0.10
