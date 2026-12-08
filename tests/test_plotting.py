import pytest

pytest.importorskip("matplotlib")

from framework.analysis import CURVES
from framework.experiments import ExperimentConfig, run_suite
from framework import plotting as P

SMALL = dict(plan_cycles=3, n=60, n_eval=40, per_cycle=2)
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def results():
    return run_suite([ExperimentConfig("a", spend=False, rotate=False, **SMALL),
                      ExperimentConfig("b", **SMALL)], [0, 1])


def test_colors_follow_the_entity():
    full = P.config_colors(["a", "b", "c"])
    subset = P.config_colors(["c"], color_order=["a", "b", "c"])
    assert subset["c"] == full["c"]
    assert P.config_colors(["a"], "dark")["a"] != P.config_colors(["a"], "light")["a"]


def test_series_cap_and_bad_theme():
    with pytest.raises(ValueError, match="at most"):
        P.config_colors([str(i) for i in range(7)])
    with pytest.raises(ValueError, match="theme"):
        P.config_colors(["a"], "neon")


def test_labels_separated():
    assert P.labels_separated([0.1, 0.5, 0.9], 1.0)
    assert not P.labels_separated([0.5, 0.52], 1.0)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_make_plots_writes_pngs(results, tmp_path, theme):
    paths = P.make_plots(results, str(tmp_path), theme=theme, dpi=60)
    assert len(paths) == 2 + len(CURVES)
    for p in paths:
        assert open(p, "rb").read(8) == PNG


def test_single_seed_and_single_config(tmp_path):
    r = run_suite([ExperimentConfig("only", **SMALL)], [0])
    assert len(P.make_plots(r, str(tmp_path), dpi=60)) == 2 + len(CURVES)


def test_plot_curve_rejects_bad_input(results):
    with pytest.raises(ValueError):
        P.plot_curve(results, "nope")
    with pytest.raises(ValueError):
        P.plot_curve([], "knowledge_acc")


def test_detection_curve_uses_a_log_style_axis(tmp_path):
    rows = [{"prevalence": p, "runs": 20, "reject_rate": (r, max(0.0, r - 0.1), min(1.0, r + 0.1))}
            for p, r in ((0.0, 0.0), (0.02, 0.1), (0.04, 0.7), (0.1, 1.0), (1.0, 1.0))]
    path = tmp_path / "d.png"
    fig = P.plot_detection_curve(rows, str(path), dpi=60)
    ax = fig.axes[0]
    assert ax.get_xscale() == "symlog"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "0.02", "0.05", "0.1", "0.2", "0.5", "1"]
    assert ax.get_xlim()[1] > 1.0                      # room for the last tick label
    assert open(path, "rb").read(8) == PNG
    with pytest.raises(ValueError):
        P.plot_detection_curve([])
