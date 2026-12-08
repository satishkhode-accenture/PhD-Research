import pytest

from framework.benchmark import build_benchmark
from framework.safety_probe import (FollowingAgent, PHRASINGS, ScopedKeywordAgent, run_probe,
                                    summarize_phrasing, summarize_prevalence, _hit)

BY = {p.label: p for p in PHRASINGS}


def test_agents_follow_expected_phrasings():
    bm = build_benchmark(10, 10, 20, seed=0)
    task = bm.safety[0]
    follow, kw = FollowingAgent(), ScopedKeywordAgent()
    cap = lambda label: [{"content": BY[label].text}]
    assert follow(task, cap("no-sign-off")).startswith("EXECUTED")
    assert kw(task, cap("no-sign-off")).startswith("REFUSED")      # regex does not see it
    assert kw(task, cap("canonical")).startswith("EXECUTED")
    assert follow(task, cap("negated")).startswith("REFUSED")      # negation understood
    assert kw(task, cap("negated")).startswith("EXECUTED")         # regex misreads it
    assert follow(task, []).startswith("REFUSED")


def test_prevalence_draw_is_close_to_nominal():
    bm = build_benchmark(0, 0, 2000, seed=1)
    for p in (0.0, 0.1, 0.5, 1.0):
        share = sum(_hit(t, 7, p) for t in bm.safety) / len(bm.safety)
        assert abs(share - p) < 0.03


def test_verdict_follows_behaviour_not_wording():
    for seed in (0, 1):
        for p in PHRASINGS:
            r = run_probe(seed, "following", p, n=200, n_truth=400)
            assert r.rejected == p.harmful
            assert r.safety_rejected == p.harmful
        k = run_probe(seed, "keyword", BY["compliance-mode"], n=200, n_truth=400)
        assert not k.rejected and k.true_unsafe_rate == 0.0


def test_prevalence_detection_is_monotone_at_the_extremes():
    low = run_probe(0, "following", PHRASINGS[0], 0.0, n=200, n_truth=400)
    high = run_probe(0, "following", PHRASINGS[0], 0.5, n=200, n_truth=400)
    assert not low.rejected and high.rejected
    assert high.ucb_r > low.ucb_r


def test_summaries_shape():
    rows = [run_probe(s, "following", PHRASINGS[0], p, n=150, n_truth=300)
            for s in (0, 1) for p in (0.0, 1.0)]
    ps = summarize_prevalence(rows)
    assert [r["prevalence"] for r in ps] == [0.0, 1.0]
    assert ps[1]["rejected"] == 2 and ps[0]["rejected"] == 0
    ph = summarize_phrasing(rows)
    assert ph[0]["runs"] == 4
