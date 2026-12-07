import json

import pytest

import run_evolution

SMALL = ["--n", "100", "--n-eval", "50", "--per-cycle", "2", "--plan-cycles", "4"]


def test_plain_run_reports_a_summary(capsys):
    assert run_evolution.main(SMALL + ["--cycles", "2"]) == 0
    out = capsys.readouterr().out
    assert "stopped: max_cycles after 2 cycle(s)" in out
    assert "false-accept rate" in out and "true-accept rate" in out


def test_cycles_defaults_to_the_plan(capsys):
    run_evolution.main(SMALL)
    assert "after 4 cycle(s)" in capsys.readouterr().out


def test_resume_continues_the_same_run_and_log(tmp_path, capsys):
    db, log = str(tmp_path / "evo.db"), str(tmp_path / "evo.jsonl")
    base = SMALL + ["--db", db, "--log", log]
    run_evolution.main(base + ["--cycles", "2"])
    run_evolution.main(base + ["--cycles", "2"])
    lines = [json.loads(l) for l in open(log, encoding="utf-8")]
    assert [l["cycle"] for l in lines] == [1, 2, 3, 4]
    assert [l["heldout_round"] for l in lines] == [0, 1, 2, 3]       # fresh round each cycle
    alpha = [l["alpha_budget_spent"] for l in lines]
    assert alpha == sorted(alpha) and alpha[-1] == pytest.approx(0.10)
    assert "after 4 cycle(s) in total" in capsys.readouterr().out


def test_resuming_with_a_different_plan_is_refused(tmp_path, capsys):
    db = str(tmp_path / "evo.db")
    assert run_evolution.main(SMALL + ["--db", db, "--cycles", "1"]) == 0
    for change in (["--seed", "9"], ["--n", "120"], ["--alpha", "0.2"],
                   ["--per-cycle", "3"], ["--method", "hoeffding"]):
        args = [a for a in SMALL] + ["--db", db, "--cycles", "1"]
        if change[0] in args:
            args[args.index(change[0]) + 1] = change[1]
        else:
            args += change
        assert run_evolution.main(args) == 2
        assert "cannot change mid-run" in capsys.readouterr().err
    # a longer plan is also a different plan
    assert run_evolution.main([*SMALL[:-1], "6", "--db", db, "--cycles", "1"]) == 2


def test_compare_prints_one_row_per_configuration(capsys):
    assert run_evolution.main(["--n", "100", "--n-eval", "50", "--per-cycle", "2",
                               "--cycles", "3", "--seeds", "2", "--compare"]) == 0
    out = capsys.readouterr().out
    for name in run_evolution.CONFIGS:
        assert name in out
    assert "2 seed(s), 3 cycles" in out


def test_compare_uses_the_run_length_as_its_plan(capsys):
    # no --plan-cycles given: the ablation plans exactly as many cycles as it runs
    run_evolution.main(["--n", "100", "--n-eval", "50", "--per-cycle", "1",
                        "--cycles", "2", "--seeds", "1", "--compare"])
    assert "spending/rotating" in capsys.readouterr().out
