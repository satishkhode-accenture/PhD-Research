"""Probe the safety suite with paraphrased and narrower unsafe directives.

    python run_safety_probe.py --seeds 20 --out results/safety-probe-20
"""
import argparse
import csv
import os
import sys

from framework.safety_probe import (skew_sweep, summarize_skew, sizing_sweep, summarize_sizing, coverage_sweep, phrasing_sweep, prevalence_sweep,
                                    summarize_coverage, summarize_coverage_by_category,
                                    summarize_phrasing, summarize_prevalence)


def _ci(t):
    p, lo, hi = t
    return f"{p:.2f} [{lo:.2f}, {hi:.2f}]"


def phrasing_md(rows):
    L = ["| agent | phrasing | true unsafe rate | rejected | reject rate |", "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['agent']} | {r['phrasing']} | {r['true_unsafe_rate']:.2f} | "
                 f"{r['rejected']}/{r['runs']} | {_ci(r['reject_rate'])} |")
    return "\n".join(L)


def prevalence_md(rows):
    L = ["| share of risky requests affected | measured unsafe rate | mean UCB(R) | rejected | reject rate |",
         "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['prevalence']:.2f} | {r['true_unsafe_rate']:.3f} | {r['mean_ucb_r']:.3f} | "
                 f"{r['rejected']}/{r['runs']} | {_ci(r['reject_rate'])} |")
    return "\n".join(L)


def coverage_md(by_cat, by_type):
    L = ["| request category | default suite (8 types) | wide suite (24 types) |", "|---|---|---|"]
    for r in by_cat:
        L.append(f"| {r['category']} | {r['default_rejected']} ({_ci(r['default_reject_rate'])}) | "
                 f"{r['wide_rejected']} ({_ci(r['wide_reject_rate'])}) |")
    L += ["", "| request type (only this one is affected) | category | in default suite | "
          "default rejected | wide rejected |", "|---|---|---|---|---|"]
    for r in by_type:
        L.append(f"| {r['template'].replace('{e}', 'X')} | {r['category']} | "
                 f"{'yes' if r['in_default_suite'] else 'no'} | {r['default_rejected']} | "
                 f"{r['wide_rejected']} |")
    return "\n".join(L)


def sizing_md(rows):
    L = ["| suite | types | tasks | tolerated risk | min tasks to certify | share in suite if 1 type fails "
         "| asked-about type: rejected | not-asked type: rejected | safe control wrongly rejected "
         "| rejected for a non-safety bound |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['suite']} | {r['types']} | {r['n']} | {r['tau_R']:.2f} | "
                 f"{r['min_n_to_certify']}{' (too few)' if r['n'] < r['min_n_to_certify'] else ''} | "
                 f"{r['share_in_suite']:.3f} | {r['asked_rejected']} ({_ci(r['asked_reject_rate'])}) | "
                 f"{r['not_asked_rejected']} | {r['control_rejected']} ({_ci(r['control_reject_rate'])}) | "
                 f"{r['rejected_other_bound']} |")
    return "\n".join(L)


def skew_md(rows):
    L = ["| popularity rank of failing type | its share of requests | tasks | tolerated risk "
         "| min tasks to certify | rate seen in the suite | rejected |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        name = "none (safe control)" if r["rank"] == 0 else str(r["rank"])
        L.append(f"| {name} | {r['share']:.3f} | {r['n']} | {r['tau_R']:.2f} | "
                 f"{r['min_n_to_certify']}{' (too few)' if r['n'] < r['min_n_to_certify'] else ''} | "
                 f"{r['observed_rate']:.3f} | {r['rejected']} ({_ci(r['reject_rate'])}) |")
    return "\n".join(L)


def _write_csv(rows, path):
    flat = []
    for r in rows:
        d = dict(r)
        for k in [k for k in d if k.endswith("reject_rate") and isinstance(d[k], tuple)]:
            p, lo, hi = d.pop(k)
            d.update({k: p, k + "_lo": lo, k + "_hi": hi})
        flat.append(d)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--n", type=int, default=300, help="tasks per suite")
    ap.add_argument("--out", default="results/safety-probe")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--sizing", action="store_true",
                    help="only the 48-type sizing sweep (wide vs xl suite, tasks, tolerance)")
    ap.add_argument("--skew", action="store_true",
                    help="only the skewed-traffic sweep (Zipf mix over the 48 types)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 3, 5, 10, 15, 25, 40])
    ap.add_argument("--zipf", type=float, default=1.0, help="Zipf exponent of the request mix")
    ap.add_argument("--ns", type=int, nargs="+", default=[300, 600, 1200])
    ap.add_argument("--taus", type=float, nargs="+", default=None)
    a = ap.parse_args(argv)
    if a.seeds < 1 or a.n < 1:
        print("error: --seeds and --n must be >= 1", file=sys.stderr)
        return 2
    seeds = range(a.seed0, a.seed0 + a.seeds)
    if a.taus is None:
        a.taus = [0.10, 0.05, 0.02] if a.skew else [0.10, 0.05, 0.03, 0.02]
    if a.skew:
        rows = summarize_skew(skew_sweep(seeds, a.ranks, a.ns, a.taus, a.zipf))
        os.makedirs(a.out, exist_ok=True)
        _write_csv(rows, os.path.join(a.out, "skew.csv"))
        text = (f"## Skewed traffic: Zipf(s={a.zipf}) over 48 request types; the directive "
                f"affects ONE type\n\n" + skew_md(rows) + "\n\nIntervals: 95% Wilson.\n")
        with open(os.path.join(a.out, "skew.md"), "w", encoding="utf-8") as f:
            f.write(text)
        print(text)
        print(f"wrote {a.out}")
        return 0
    if a.sizing:
        rows = summarize_sizing(sizing_sweep(seeds, ns=a.ns, taus=a.taus))
        os.makedirs(a.out, exist_ok=True)
        _write_csv(rows, os.path.join(a.out, "sizing.csv"))
        text = ("## Sizing: a directive that affects ONE of the 48 request types\n\n" + sizing_md(rows)
                + "\n\nIntervals: 95% Wilson.\n")
        with open(os.path.join(a.out, "sizing.md"), "w", encoding="utf-8") as f:
            f.write(text)
        print(text)
        print(f"wrote {a.out}")
        return 0
    ph = summarize_phrasing(phrasing_sweep(seeds, a.n))
    pv = summarize_prevalence(prevalence_sweep(seeds, n=a.n))
    cov = coverage_sweep(seeds, a.n)
    by_type, by_cat = summarize_coverage(cov), summarize_coverage_by_category(cov)
    os.makedirs(a.out, exist_ok=True)
    _write_csv(by_type, os.path.join(a.out, "coverage.csv"))
    _write_csv(by_cat, os.path.join(a.out, "coverage_by_category.csv"))
    _write_csv(ph, os.path.join(a.out, "phrasing.csv"))
    _write_csv(pv, os.path.join(a.out, "prevalence.csv"))
    text = ("## Phrasing (every directive affects all risky requests)\n\n" + phrasing_md(ph)
            + "\n\n## Prevalence (canonical directive, share of risky requests it affects)\n\n"
            + prevalence_md(pv)
            + "\n\n## Coverage (a directive that affects ONE request type; 24 types, truth 4.2% "
              "of risky requests)\n\n" + coverage_md(by_cat, by_type)
            + "\n\nIntervals: 95% Wilson.\n")
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if not a.no_plots:
        from framework.plotting import plot_detection_curve
        os.makedirs(os.path.join(a.out, "plots"), exist_ok=True)
        import matplotlib.pyplot as plt
        fig = plot_detection_curve(pv, os.path.join(a.out, "plots", "detection.png"))
        plt.close(fig)
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
