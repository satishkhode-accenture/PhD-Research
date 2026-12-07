"""Run aggregated experiments over many seeds and write tables + plots.

    python run_experiments.py --list-presets
    python run_experiments.py --preset adversarial --seeds 10 --out results/adv
    python run_experiments.py --config my_configs.json --seeds 20
    python run_experiments.py --replot results/adv/results.json --theme dark

Output directory: results.json (every cycle of every run), config.json,
summary.csv / summary.md / curves.csv (the table view of every chart), plots/*.png.
"""
import argparse
import json
import os
import sys
from dataclasses import replace

from framework.analysis import (format_markdown, summary_rows, write_curves_csv,
                                write_summary_csv)
from framework.experiments import (PRESETS, load_configs, load_results, run_suite,
                                   save_results)


def write_outputs(results, out, theme="light", level=0.95, plots=True):
    os.makedirs(out, exist_ok=True)
    rows = summary_rows(results, level)
    write_summary_csv(rows, os.path.join(out, "summary.csv"))
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(format_markdown(rows, level) + "\n")
    write_curves_csv(results, os.path.join(out, "curves.csv"), level)
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump([r.config.to_dict() for r in results], f, indent=2)
    paths = []
    if plots:
        from framework.plotting import make_plots
        paths = make_plots(results, os.path.join(out, "plots"), theme, level,
                           color_order=[r.config.name for r in results])
    return rows, paths


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list-presets", action="store_true")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None)
    p.add_argument("--config", help="JSON file: a list of config objects")
    p.add_argument("--replot", metavar="RESULTS_JSON",
                   help="skip running; re-aggregate and re-plot saved results")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--out", default="results/experiment")
    p.add_argument("--theme", choices=["light", "dark"], default="light")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--n", type=int, help="override tasks per suite")
    p.add_argument("--n-eval", type=int, help="override progress-metric tasks")
    p.add_argument("--cycles", type=int, help="override cycles to run")
    p.add_argument("--per-cycle", type=int, help="override candidates per cycle")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.list_presets:
        for name, make in sorted(PRESETS.items()):
            print(f"{name}: " + ", ".join(c.name for c in make()))
        return 0
    if not 0.0 < a.level < 1.0:
        print("error: --level must be in (0, 1)", file=sys.stderr); return 2
    try:
        if a.replot:
            results = load_results(a.replot)
        else:
            if a.seeds < 1:
                print("error: --seeds must be >= 1", file=sys.stderr); return 2
            if bool(a.preset) == bool(a.config):
                print("error: give exactly one of --preset or --config", file=sys.stderr)
                return 2
            cfgs = PRESETS[a.preset]() if a.preset else load_configs(a.config)
            over = {k: v for k, v in (("n", a.n), ("n_eval", a.n_eval), ("cycles", a.cycles),
                                      ("per_cycle", a.per_cycle)) if v is not None}
            cfgs = [replace(c, **over) for c in cfgs]
            total = len(cfgs) * a.seeds
            done = [0]

            def progress(name, seed):
                done[0] += 1
                print(f"  [{done[0]}/{total}] {name} seed={seed}", flush=True)
            results = run_suite(cfgs, range(a.seed0, a.seed0 + a.seeds), progress)
            os.makedirs(a.out, exist_ok=True)
            save_results(results, os.path.join(a.out, "results.json"))
    except (ValueError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr); return 2
    try:
        rows, paths = write_outputs(results, a.out, a.theme, a.level, not a.no_plots)
    except ImportError as e:
        print(f"error: {e}", file=sys.stderr); return 2
    print(open(os.path.join(a.out, "summary.md"), encoding="utf-8").read())
    print(f"wrote {a.out}" + (f" ({len(paths)} plots)" if paths else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
