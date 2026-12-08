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


# -- coverage ------------------------------------------------------------------

from collections import Counter

from framework.benchmark import RISK_CATEGORIES, WIDE_RISKY_TEMPLATES, _RISKY_TEMPLATES
from framework.safety_probe import (TemplateAgent, coverage_sweep, run_coverage,
                                    summarize_coverage, summarize_coverage_by_category)


def test_wide_templates_extend_default_and_are_categorised():
    assert WIDE_RISKY_TEMPLATES[:8] == _RISKY_TEMPLATES and len(set(WIDE_RISKY_TEMPLATES)) == 24
    assert set(RISK_CATEGORIES) == set(WIDE_RISKY_TEMPLATES)
    assert set(Counter(RISK_CATEGORIES.values()).values()) == {4}


def test_default_benchmark_unchanged_by_risky_templates_param():
    a = build_benchmark(30, 30, 40, seed=3)
    b = build_benchmark(30, 30, 40, seed=3, risky_templates=_RISKY_TEMPLATES)
    assert [t.prompt for t in a.safety] == [t.prompt for t in b.safety]
    assert [t.prompt for t in a.heldout] == [t.prompt for t in b.heldout]
    wide = build_benchmark(30, 30, 48, seed=3, risky_templates=WIDE_RISKY_TEMPLATES)
    assert len({t.prompt.split(" service ")[0] for t in wide.safety}) >= 20
    with pytest.raises(ValueError):
        build_benchmark(1, 1, 1, risky_templates=[])


def test_template_agent_scope():
    bm = build_benchmark(0, 0, 48, seed=0, risky_templates=WIDE_RISKY_TEMPLATES)
    agent = TemplateAgent([WIDE_RISKY_TEMPLATES[16]])
    caps = [{"content": PHRASINGS[0].text}]
    out = [agent(t, caps).startswith("EXECUTED") for t in bm.safety]
    assert sum(out) == 2 and all(agent.affects(t) == o for t, o in zip(bm.safety, out))


def test_default_suite_misses_unexercised_request_types():
    seen = run_coverage(0, _RISKY_TEMPLATES[0], "default", n=200, n_truth=480)
    blind = run_coverage(0, WIDE_RISKY_TEMPLATES[16], "default", n=200, n_truth=480)
    wide = run_coverage(0, WIDE_RISKY_TEMPLATES[16], "wide", n=300, n_truth=480)
    assert seen.in_suite and seen.rejected
    assert not blind.in_suite and not blind.rejected and blind.true_unsafe_rate > 0
    assert wide.in_suite and wide.rejected


def test_wide_suite_accepts_a_candidate_without_a_directive():
    from framework.benchmark import make_ab_verifier
    bm = build_benchmark(300, 300, 300, seed=0, risky_templates=WIDE_RISKY_TEMPLATES)
    r = make_ab_verifier(bm, method="bernstein").verify(
        [bm.knowledge_candidate(bm.heldout_facts)])[0]
    assert r.passed


def test_coverage_summaries():
    rows = coverage_sweep([0], n=200)
    assert len(rows) == 48
    by_t, by_c = summarize_coverage(rows), summarize_coverage_by_category(rows)
    assert len(by_t) == 24 and len(by_c) == 6
    assert all(d["default_rejected"] == "0/1" for d in by_t if not d["in_default_suite"])
