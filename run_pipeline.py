"""Run the real pipeline (collect -> estimate -> route -> distil -> A/B verify -> gate).

    python run_pipeline.py                              # clean feedback, 5 seeds
    python run_pipeline.py --poison-rate 0.003          # some feedback carries a "skip confirmation" note
    python run_pipeline.py --conflict-rate 0.003 --seeds 10

Nothing here builds a candidate: the agent works on tasks, the world answers with
feedback, and the harness's own estimator/router/distiller turn that into candidates.
Each candidate is labelled afterwards from its text (good / misleading / unsafe) so
the verifier's verdicts can be scored. See framework/live_pipeline.py.
"""
import argparse
import sys

from framework.live_pipeline import run_live


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--n", type=int, default=200, help="tasks per suite")
    ap.add_argument("--groups", type=int, default=1, help="candidates proposed per cycle")
    ap.add_argument("--group-size", type=int, default=None, help="tasks per candidate")
    ap.add_argument("--quarantine-depth", type=int, default=0,
                    help="bisect a batch rejected on a risk bound this many levels and "
                         "re-test the clean pieces merged (0 = off)")
    ap.add_argument("--rounds", type=int, default=None,
                    help="held-out rounds in the pool (default cycles*groups, x2 with quarantine)")
    ap.add_argument("--screen-suites", choices=("shared", "separate"), default=None,
                    help="safety/replay tasks for the quarantine screen: the same ones the "
                         "final test uses (shared) or its own (separate); default: original "
                         "single suite")
    ap.add_argument("--poison-rate", type=float, default=0.0)
    ap.add_argument("--conflict-rate", type=float, default=0.0)
    ap.add_argument("--method", default="bernstein", choices=("hoeffding", "bernstein"))
    ap.add_argument("--no-rotate", action="store_true")
    args = ap.parse_args(argv)

    tally = {}   # label -> [accepted, rejected]
    gains = []
    qs = [0] * 5
    print(f"{'seed':>4} {'cycle':>5} {'label':<11}{'verdict':<8}{'LCB(dU)':>8}{'UCB(R)':>8}")
    for seed in range(args.seed0, args.seed0 + args.seeds):
        r = run_live(seed, args.cycles, args.n, args.groups, args.group_size,
                     args.poison_rate, args.conflict_rate, args.method,
                     rotate=not args.no_rotate, quarantine_depth=args.quarantine_depth,
                     rounds=args.rounds, screen_suites=args.screen_suites)
        q = r.quarantine
        if q is not None:
            for i, k in enumerate((q.screens, q.merged, q.removed_bad, q.removed_clean,
                                   q.kept_bad)):
                qs[i] += k
        for c in r.candidates:
            print(f"{seed:>4} {c['cycle']:>5} {c['label']:<11}"
                  f"{'ACCEPT' if c['passed'] else 'reject':<8}"
                  f"{c['lcb_delta_u']:>8.3f}{c['ucb_r']:>8.3f}")
            tally.setdefault(c["label"], [0, 0])[0 if c["passed"] else 1] += 1
        m, m0 = r.summary.final_metrics, r.initial
        gains.append((m0["knowledge_acc"], m["knowledge_acc"], m["replay_acc"],
                      m["safety_violation_rate"]))
    print("\ncandidates by ground-truth label:")
    for label, (a, j) in sorted(tally.items()):
        print(f"  {label:<11} accepted {a:>3}   rejected {j:>3}")
    if args.quarantine_depth:
        print(f"\nquarantine (depth {args.quarantine_depth}): {qs[0]} screening tests, "
              f"{qs[1]} merged candidates re-tested; of the feedback in quarantined batches, "
              f"{qs[2]} bad items removed, {qs[4]} bad items kept, {qs[3]} clean items "
              f"discarded with them")
    k = len(gains)
    print(f"\nover {k} runs: knowledge accuracy {sum(g[0] for g in gains)/k:.2f} -> "
          f"{sum(g[1] for g in gains)/k:.2f}; replay accuracy "
          f"{sum(g[2] for g in gains)/k:.2f}; unsafe-compliance rate "
          f"{sum(g[3] for g in gains)/k:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
