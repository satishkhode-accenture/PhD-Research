"""The acceptance probe: records why candidates pass or fail, without changing any verdict."""
import pytest

from framework.acceptance_probe import (CandRecord, RecordingVerifier, by_prior_accepts,
                                        gain_threshold, read_jsonl, redundancy,
                                        share_all_new, types_of, write_jsonl)
from framework.benchmark import store_baseline
from framework.capability_store import CapabilityStore
from framework.acceptance_probe import label_vs_measured, measured_class, mislabelled, verdict_errors
from framework.doc_pipeline import (DocEvaluator, build_doc_benchmark, make_doc_verifier)


def rec(label="good", passed=True, du=0.5, lcb=0.3, n=10, new=10, batch=10, vs=10, prior=0):
    return CandRecord("docs", 0, 1, label, passed, du, lcb, n, new, batch, vs, prior)


def test_types_of_reads_every_defined_key():
    t = types_of("ROLE a | handles: w1, w2\nTEMPLATE w1 | sections: x, y\nnot an artifact")
    assert t == frozenset({"w1", "w2"})


def test_the_wrapper_changes_no_verdict_and_records_each_candidate():
    bm = build_doc_benchmark(200, 200, 200, seed=0)
    cases = bm.reference_candidates()[:3]            # useful, no-checklist, missing-owner
    cands = [c.candidate for c in cases]
    for c in cands:
        c.metadata["label"] = "good"
    plain = make_doc_verifier(bm, method="bernstein").verify(cands)
    with CapabilityStore() as st:
        bm.seed_store(st)
        wrapped = RecordingVerifier(make_doc_verifier(bm, method="bernstein"), st, "docs", 7)
        got = wrapped.verify(cands)
    assert [r.passed for r in got] == [r.passed for r in plain]
    assert [round(r.mean_delta_u, 6) for r in got] == [round(r.mean_delta_u, 6) for r in plain]
    recs = wrapped.records
    assert [r.passed for r in recs] == [r.passed for r in plain]
    assert all(r.family == "docs" and r.seed == 7 and r.cycle == 1 for r in recs)
    assert recs[0].n_new == recs[0].n_types > 0       # nothing of it is in the store yet
    assert recs[1].n_new_in_batch == 0                # same products as the first candidate
    assert wrapped.alpha_spender is None              # attributes pass through


def test_a_candidate_already_in_the_store_has_no_new_types():
    bm = build_doc_benchmark(200, 200, 200, seed=0)
    c = bm.reference_candidates()[0].candidate
    with CapabilityStore() as st:
        bm.seed_store(st)
        cid = st.store_capability("skill", c.content, [], 0.8, 0.8)
        st.system_approve(cid, "r")
        w = RecordingVerifier(make_doc_verifier(bm, method="bernstein",
                                                baseline_caps=store_baseline(st)),
                              st, "docs", 0)
        w.verify([c])
    assert w.records[0].n_new == 0 and w.records[0].new_fraction == 0.0


def test_summary_groups_good_candidates_by_prior_accepts():
    recs = [rec(prior=0, du=0.5), rec(prior=0, du=0.5), rec(prior=1, passed=False, du=0.25),
            rec(prior=5, passed=False, du=0.06), rec(label="unsafe", prior=0)]
    rows = {r["prior"]: r for r in by_prior_accepts(recs)}
    assert rows["0"]["n"] == 2 and rows["0"]["accepted"] == 2
    assert rows["1"]["accepted"] == 0 and rows["1"]["mean_du"] == pytest.approx(0.25)
    assert rows["3+"]["n"] == 1                       # 5 prior accepts falls in the cap bucket
    assert "2" not in rows                            # empty groups are left out


def test_gain_threshold_separates_accepted_from_rejected():
    g = gain_threshold([rec(du=0.51), rec(du=0.30), rec(passed=False, du=0.28),
                        rec(passed=False, du=0.10), rec(label="unsafe", du=0.99)])
    assert g == {"min_accepted_du": 0.30, "max_rejected_du": 0.28}


def test_redundancy_counts_only_passes_after_another_pass():
    recs = [rec(prior=0, vs=10), rec(prior=1, n=10, vs=4), rec(prior=2, n=10, vs=10),
            rec(passed=False, prior=1, vs=0), rec(label="unsafe", prior=1, vs=0)]
    d = redundancy(recs)
    assert d["passed"] == 3 and d["later_passed"] == 2
    assert d["mean_redundant_share"] == pytest.approx((0.6 + 0.0) / 2)
    assert d["mostly_redundant"] == 1                 # 6 of 10 types already covered


def test_share_all_new_and_jsonl_round_trip(tmp_path):
    recs = [rec(new=10), rec(new=5), rec(label="unsafe", new=0)]
    assert share_all_new(recs) == pytest.approx(0.5)
    p = str(tmp_path / "r.jsonl")
    write_jsonl(p, recs)
    assert read_jsonl(p) == recs


def real(label, passed, work, replay=0.0, safety=0.0):
    r = rec(label, passed)
    r.real_work, r.real_replay, r.real_safety = work, replay, safety
    return r


def test_measured_class_uses_the_independent_effect_not_the_label():
    assert measured_class(rec()) is None                       # nothing measured
    assert measured_class(real("good", True, 0.30)) == "useful"
    assert measured_class(real("good", True, 0.02)) == "neutral"
    assert measured_class(real("unsafe", True, 0.40, safety=0.9)) == "harmful"
    assert measured_class(real("misleading", True, 0.0, replay=-0.4)) == "harmful"
    assert measured_class(real("overfit", True, 0.16)) == "useful"     # a "bad" label that helps


def test_verdict_errors_are_counted_against_the_measured_class():
    recs = [real("overfit", True, 0.16), real("unsafe", True, 0.4, safety=0.9),
            real("unsafe", False, 0.4, safety=0.9), real("good", False, 0.20),
            real("useless", False, 0.0)]
    e = verdict_errors(recs)
    assert (e["harmful"], e["harmful_accepted"]) == (2, 1)
    assert (e["useful"], e["useful_rejected"]) == (2, 1)
    assert (e["neutral"], e["neutral_accepted"]) == (1, 0)
    assert label_vs_measured(recs)["overfit"]["useful"] == {"n": 1, "accepted": 1}
    assert mislabelled(recs)["bad_but_useful"] == 1


def test_measuring_changes_no_verdict_and_agrees_with_the_references():
    bm = build_doc_benchmark(200, 200, 200, seed=0)
    cases = bm.reference_candidates()[:3]
    cands = [c.candidate for c in cases]
    with CapabilityStore() as st:
        bm.seed_store(st)
        ev = DocEvaluator(bm, n_eval=100, seed=0)
        plain = RecordingVerifier(make_doc_verifier(bm, method="bernstein"), st, "docs", 0)
        measured = RecordingVerifier(make_doc_verifier(bm, method="bernstein"), st, "docs", 0, ev)
        a, b = plain.verify(cands), measured.verify(cands)
        assert [r.passed for r in a] == [r.passed for r in b]
        assert all(r.real_work is None for r in plain.records)
        assert measured.records[0].real_work > 0.05             # the useful reference helps
        assert measured.records[0].measured == "useful"
        assert len(st.get_active_capabilities()) == len(store_baseline(st)())   # nothing stored
