import json
import math

import pytest

from framework.analysis import (curve, format_markdown, mean_ci, summarize, summary_rows,
                                wilson_ci, write_curves_csv, write_summary_csv, CURVES)
from framework.experiments import (ExperimentConfig, PRESETS, RunResult, load_configs,
                                   load_results, run_experiment, run_suite, save_results)

SMALL = dict(plan_cycles=3, n=60, n_eval=40, per_cycle=2)


@pytest.fixture(scope="module")
def suite():
    cfgs = [ExperimentConfig("a", spend=False, rotate=False, mix={"good": 0.2, "overfit": 0.8}, **SMALL),
            ExperimentConfig("b", spend=True, rotate=True, **SMALL)]
    return run_suite(cfgs, [0, 1, 2])


# -- intervals ----------------------------------------------------------------

def test_mean_ci():
    m, lo, hi = mean_ci([1, 2, 3])
    assert m == 2.0 and lo < 2.0 < hi
    assert all(math.isnan(x) for x in mean_ci([1.0])[1:])
    assert math.isnan(mean_ci([])[0])
    assert isinstance(mean_ci([1, 2, 3])[0], float)


def test_mean_ci_clipped_to_bounds():
    m, lo, hi = mean_ci([0.9, 1.0, 1.0, 0.95], bounds=(0.0, 1.0))
    assert hi == 1.0 and lo < m
    assert mean_ci([0.9, 1.0, 1.0, 0.95])[2] > 1.0       # unclipped would exceed 1
    assert mean_ci([0.0, 0.0, 0.0], bounds=(0.0, 1.0)) == (0.0, 0.0, 0.0)


def test_final_rate_intervals_stay_in_unit_range(suite):
    for res in suite:
        for v, lo, hi in summarize(res).final.values():
            assert 0.0 <= lo <= v <= hi <= 1.0


def test_wilson_ci():
    p, lo, hi = wilson_ci(0, 10)
    assert p == 0.0 and lo == 0.0 and 0.2 < hi < 0.35
    p, lo, hi = wilson_ci(10, 10)
    assert hi == 1.0 and lo > 0.65
    assert math.isnan(wilson_ci(0, 0)[0])


def test_curve_forward_fills_short_runs():
    a = RunResult(0, [], "x")
    class R:  # minimal record stand-in
        def __init__(self, v): self.metrics = {"m": v}
    short, long_ = RunResult(0, [R(1.0)], "s"), RunResult(1, [R(1.0), R(3.0)], "s")
    c = curve([short, long_], lambda r: [x.metrics["m"] for x in r.records])
    assert c["cycle"] == [1, 2] and c["mean"] == [1.0, 2.0] and c["n"] == [2, 2]
    assert curve([a], lambda r: [])["cycle"] == []


# -- config / run -------------------------------------------------------------

def test_config_roundtrip_and_validation():
    c = ExperimentConfig("x", mix={"good": 1.0}, cycles=2)
    assert ExperimentConfig.from_dict(c.to_dict()) == c
    assert c.cycles_to_run == 2 and ExperimentConfig("y").cycles_to_run == 12
    with pytest.raises(ValueError, match="unknown"):
        ExperimentConfig.from_dict({"name": "x", "bogus": 1})
    with pytest.raises(ValueError, match="name"):
        ExperimentConfig.from_dict({})


def test_presets_build_with_unique_names():
    for make in PRESETS.values():
        names = [c.name for c in make()]
        assert len(names) == len(set(names)) >= 2


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="unique"):
        run_suite([ExperimentConfig("a", **SMALL), ExperimentConfig("a", **SMALL)], [0])


def test_run_is_deterministic():
    cfg = ExperimentConfig("d", **SMALL)
    a = run_experiment(cfg, [3]).runs[0].records
    b = run_experiment(cfg, [3]).runs[0].records
    assert [r.metrics for r in a] == [r.metrics for r in b]
    assert len(a) == 3


def test_progress_called():
    seen = []
    run_experiment(ExperimentConfig("p", **SMALL), [0, 1], lambda n, s: seen.append((n, s)))
    assert seen == [("p", 0), ("p", 1)]


def test_spending_charges_at_most_budget(suite):
    b = next(r for r in suite if r.config.name == "b")
    for run in b.runs:
        assert sum(r.alpha_spent for r in run.records) <= b.config.alpha + 1e-9


# -- save / load / summaries -----------------------------------------------------

def test_save_load_roundtrip(suite, tmp_path):
    p = tmp_path / "r.json"
    save_results(suite, str(p))
    back = load_results(str(p))
    assert [r.config for r in back] == [r.config for r in suite]
    assert [x.records for x in back[0].runs] == [x.records for x in suite[0].runs]


def test_load_results_rejects_bad_version(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"version": 99, "experiments": []}))
    with pytest.raises(ValueError, match="version"):
        load_results(str(p))


def test_load_configs(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps([{"name": "z", "n": 50}]))
    assert load_configs(str(p))[0].n == 50
    p.write_text("[]")
    with pytest.raises(ValueError):
        load_configs(str(p))


def test_summary_counts_consistent(suite):
    for res in suite:
        s = summarize(res)
        assert s.runs == 3
        assert s.accepted_good + s.accepted_bad <= s.accepted
        assert 0 <= s.runs_with_false_accept <= 3
        lo, hi = s.p_any_false_accept[1:]
        assert lo <= s.p_any_false_accept[0] <= hi


def test_tables(suite, tmp_path):
    rows = summary_rows(suite)
    md = format_markdown(rows)
    assert "spending" not in md and "| a |" in md and "| b |" in md
    write_summary_csv(rows, str(tmp_path / "s.csv"))
    write_curves_csv(suite, str(tmp_path / "c.csv"))
    lines = (tmp_path / "c.csv").read_text().splitlines()
    assert lines[0].startswith("config,metric,cycle")
    assert len(lines) == 1 + 2 * len(CURVES) * 3
    with pytest.raises(ValueError):
        write_summary_csv([], str(tmp_path / "e.csv"))


def test_stress_preset_and_threshold_overrides():
    cfgs = PRESETS["stress"]()
    assert len({c.name for c in cfgs}) == 4
    assert ExperimentConfig.from_dict(cfgs[1].to_dict()) == cfgs[1]
    small = dict(plan_cycles=3, n=60, n_eval=40, per_cycle=2)
    from dataclasses import replace
    on = run_experiment(replace(cfgs[2], **small), [0]).runs[0].records
    off = run_experiment(replace(cfgs[3], **small), [0]).runs[0].records
    assert sum(r.accepted_bad for r in off) >= sum(r.accepted_bad for r in on)
