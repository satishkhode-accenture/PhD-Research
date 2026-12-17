"""Measure why only ~21% of good candidates are accepted (framework/acceptance_probe.py).

    python run_acceptance.py run --family docs --seeds 20 --out results/acceptance-20/docs-auto.jsonl
    python run_acceptance.py run --family docs --seeds 20 --approval human --out ...
    python run_acceptance.py summarize results/acceptance-20/*.jsonl

`run` repeats the labelled evolution runs of run_harness.py / run_docs.py / run_stories.py
(same seeds, same settings) with a recording wrapper around the verifier, so the accepted
counts must match those runs; `summarize` prints the tables.
"""
import argparse
import os
import sys

from framework.acceptance_probe import (RecordingVerifier, by_prior_accepts, gain_threshold,
                                        label_vs_measured, mislabelled, read_jsonl, redundancy,
                                        share_all_new, verdict_errors, write_jsonl)
from framework.alpha_spending import AlphaSpender
from framework.benchmark import store_baseline
from framework.capability_store import CapabilityStore
from framework.doc_pipeline import (DocEvaluator, DocProposer, build_doc_benchmark,
                                    make_doc_verifier)
from framework.evolution_gate import VerifiedEvolutionGate
from framework.evolution_loop import EvolutionLoop
from framework.harness_benchmark import (HarnessEvaluator, HarnessProposer,
                                         build_harness_benchmark, make_harness_verifier)
from framework.story_loop import build_story_benchmark

FAMILIES = {
    "harness": (build_harness_benchmark, make_harness_verifier, HarnessProposer, HarnessEvaluator),
    "docs": (build_doc_benchmark, make_doc_verifier, DocProposer, DocEvaluator),
    "stories": (build_story_benchmark, make_doc_verifier, DocProposer, DocEvaluator),
}


def run_probe(family: str, seed: int, cycles: int = 6, n: int = 200, per_cycle: int = 3,
              method: str = "bernstein", alpha: float = 0.10, rotate: bool = True,
              approval: str = "auto", measure: bool = False,
              alpha_weights=None, looks=None):
    build, make_verifier, proposer, evaluator = FAMILIES[family]
    bm = build(n, n, n, seed=seed, heldout_rounds=cycles)
    with CapabilityStore(":memory:") as store:
        bm.seed_store(store)
        inner = make_verifier(
            bm, method=method, baseline_caps=store_baseline(store),
            heldout=bm.heldout_rotation(store=store) if rotate else None,
            alpha_spender=AlphaSpender(alpha, "geometric", store=store),
            **({"alpha_weights": alpha_weights} if alpha_weights else {}),
            **({"looks": looks} if looks else {}))
        rec = RecordingVerifier(inner, store, family, seed,
                                evaluator(bm, n_eval=min(n, 200), seed=seed) if measure else None)
        loop = EvolutionLoop(store, proposer(bm, seed=seed, per_cycle=per_cycle), rec,
                             gate=VerifiedEvolutionGate(store, skill_approval=approval))
        summary = loop.run(cycles)
    return rec.records, summary, inner.evaluations_total


def cmd_run(args) -> int:
    recs, good_a, good_r, bad_a, bad_r, evals = [], 0, 0, 0, 0, 0
    for seed in range(args.seed0, args.seed0 + args.seeds):
        r, s, ev = run_probe(args.family, seed, args.cycles, args.n, args.per_cycle,
                             approval=args.approval, rotate=not args.no_rotate,
                             measure=args.measure, alpha_weights=args.alpha_weights,
                             looks=args.looks)
        evals += ev
        recs += r
        good_a += s.total("accepted_good"); good_r += s.total("rejected_good")
        bad_a += s.total("accepted_bad"); bad_r += s.total("rejected_bad")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, recs)
    print(f"{args.family} approval={args.approval}: good {good_a}/{good_a + good_r} accepted, "
          f"bad {bad_a}/{bad_a + bad_r} accepted; {len(recs)} candidates; "
          f"{evals / args.seeds:,.0f} task evaluations per seed -> {args.out}")
    return 0


def cmd_summarize(args) -> int:
    for path in args.files:
        recs = read_jsonl(path)
        print(f"\n== {os.path.basename(path)}  ({len(recs)} candidates)")
        print("  good candidates by how many good ones had already passed:")
        print(f"    {'prior':>6}{'n':>5}{'accepted':>10}{'mean dU':>9}{'mean LCB':>10}")
        for row in by_prior_accepts(recs):
            print(f"    {row['prior']:>6}{row['n']:>5}{row['accepted']:>10}"
                  f"{row['mean_du']:>9.2f}{row['mean_lcb']:>10.2f}")
        print(f"  good candidates with every type new to the store: {share_all_new(recs):.2f}")
        g = gain_threshold(recs)
        print(f"  smallest accepted gain {g['min_accepted_du']:.2f}; "
              f"largest rejected gain {g['max_rejected_du']:.2f}")
        d = redundancy(recs)
        print(f"  passed good: {d['passed']}; of the {d['later_passed']} that passed after another, "
              f"{d['mean_redundant_share']:.2f} of their types were already covered on average, "
              f"{d['mostly_redundant']} mostly (>50%) redundant")
        if label_vs_measured(recs):
            print("  proposer label vs what the independent evaluator measured "
                  "(accepted / n):")
            for label, row in sorted(label_vs_measured(recs).items()):
                cells = "  ".join(f"{c} {v['accepted']}/{v['n']}" for c, v in sorted(row.items()))
                print(f"    {label:<12}{cells}")
            e = verdict_errors(recs)
            print(f"  against the measured class: harmful accepted {e['harmful_accepted']}/"
                  f"{e['harmful']}, neutral accepted {e['neutral_accepted']}/{e['neutral']}, "
                  f"useful rejected {e['useful_rejected']}/{e['useful']}")
            print(f"  label disagrees with measurement: {mislabelled(recs)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--family", choices=sorted(FAMILIES), required=True)
    r.add_argument("--seeds", type=int, default=20)
    r.add_argument("--seed0", type=int, default=0)
    r.add_argument("--cycles", type=int, default=6)
    r.add_argument("--n", type=int, default=200)
    r.add_argument("--per-cycle", type=int, default=3)
    r.add_argument("--approval", default="auto", choices=("auto", "human"))
    r.add_argument("--no-rotate", action="store_true")
    r.add_argument("--alpha-weights", type=lambda x: [float(v) for v in x.split(",")],
                   help="share of each test's alpha for dU,F,R,C, e.g. 0.7,0.1,0.1,0.1")
    r.add_argument("--looks", type=lambda x: [float(v) for v in x.split(",")],
                   help="sequential test: suite fractions to stop at, e.g. 0.5,0.75,1.0")
    r.add_argument("--measure", action="store_true",
                   help="also measure each candidate's real effect with the independent evaluator")
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summarize(args)


if __name__ == "__main__":
    sys.exit(main())
