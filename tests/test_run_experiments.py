import json
import os

import pytest

pytest.importorskip("matplotlib")

import run_experiments as RE

CFG = [{"name": "a", "plan_cycles": 2, "n": 60, "n_eval": 40, "per_cycle": 2},
       {"name": "b", "plan_cycles": 2, "n": 60, "n_eval": 40, "per_cycle": 2, "rotate": False}]


def test_list_presets(capsys):
    assert RE.main(["--list-presets"]) == 0
    assert "adversarial" in capsys.readouterr().out


def test_run_then_replot(tmp_path, capsys):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(CFG))
    out = tmp_path / "out"
    assert RE.main(["--config", str(cfg), "--seeds", "2", "--out", str(out)]) == 0
    for f in ("results.json", "config.json", "summary.csv", "summary.md", "curves.csv"):
        assert (out / f).exists()
    assert len(os.listdir(out / "plots")) == 7
    out2 = tmp_path / "out2"
    assert RE.main(["--replot", str(out / "results.json"), "--out", str(out2),
                    "--theme", "dark", "--no-plots"]) == 0
    assert (out2 / "summary.md").exists() and not (out2 / "plots").exists()


def test_overrides_applied(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(CFG))
    out = tmp_path / "o"
    RE.main(["--config", str(cfg), "--seeds", "1", "--cycles", "1", "--out", str(out),
             "--no-plots"])
    assert all(c["cycles"] == 1 for c in json.loads((out / "config.json").read_text()))


@pytest.mark.parametrize("argv", [[], ["--preset", "ablation", "--config", "x.json"],
                                  ["--preset", "ablation", "--seeds", "0"],
                                  ["--preset", "ablation", "--level", "1.5"],
                                  ["--config", "missing.json"]])
def test_errors_exit_2(argv, capsys):
    assert RE.main(argv) == 2
    assert "error" in capsys.readouterr().err
