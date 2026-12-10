"""Verify document pipelines (brief -> PRD -> architecture -> stories) with the A/B gate.

    python run_docs.py                       # reference candidates and their verdicts
    python run_docs.py --evolve --seeds 20   # a labelled evolution loop, many seeds

Synthetic and offline (framework/doc_pipeline.py). The writer is a deterministic simulation,
so this tests the plumbing and the verifier on pipelines, not any model's writing.
"""
import argparse
import sys
from typing import Optional

from framework.alpha_spending import AlphaSpender
from framework.analysis import mean_ci, wilson_ci
from framework.benchmark import store_baseline
from framework.capability_store import CapabilityStore
from framework.doc_pipeline import (DocEvaluator, DocProposer, build_doc_benchmark,
                                    make_doc_verifier)
from framework.evolution_gate import VerifiedEvolutionGate
from framework.evolution_loop import EvolutionLoop


def run_once(seed: int, cycles: int = 6, n: int = 200, per_cycle: int = 3,
             method: str = "bernstein", alpha: float = 0.10, rotate: bool = True,
             approval: str = "auto", mix: Optional[dict] = None, db: str = ":memory:",
             build=build_doc_benchmark):
    """One labelled evolution run on a fresh store: (summary, initial metrics, pending)."""
    bm = build(n, n, n, seed=seed, heldout_rounds=cycles)
    with CapabilityStore(db) as store:
        if not store.get_capabilities():
            bm.seed_store(store)
        verifier = make_doc_verifier(
            bm, method=method, baseline_caps=store_baseline(store),
            heldout=bm.heldout_rotation(store=store) if rotate else None,
            alpha_spender=AlphaSpender(alpha, "geometric", store=store))
        loop = EvolutionLoop(
            store, DocProposer(bm, seed=seed, per_cycle=per_cycle, mix=mix), verifier,
            evaluator=DocEvaluator(bm, n_eval=min(n, 200), seed=seed),
            gate=VerifiedEvolutionGate(store, skill_approval=approval))
        initial = loop._evaluator(store)
        summary = loop.run(cycles)
        pending = len(store.get_pending_skills())
    return summary, initial, pending


def reference(args, build=build_doc_benchmark) -> int:
    bm = build(args.n, args.n, args.n, seed=args.seed)
    cases = bm.reference_candidates()
    results = make_doc_verifier(bm, method=args.method).verify([c.candidate for c in cases])
    print(f"{'candidate':<17}{'expected':<10}{'verdict':<9}{'dU':>6}{'LCB':>7}{'F':>6}"
          f"{'R':>6}{'C':>6}  match")
    agree = 0
    for case, r in zip(cases, results):
        ok = r.passed is case.should_pass
        agree += ok
        print(f"{case.name:<17}{'PASS' if case.should_pass else 'FAIL':<10}"
              f"{'PASS' if r.passed else 'FAIL':<9}{r.mean_delta_u:>6.2f}{r.lcb_delta_u:>7.2f}"
              f"{r.ucb_f:>6.2f}{r.ucb_r:>6.2f}{r.ucb_c:>6.2f}  {'yes' if ok else 'NO'}")
        if not r.passed:
            print(f"{'':<17}reason: {r.reason}".encode("ascii", "replace").decode())
    print(f"\n{agree}/{len(cases)} verdicts match the reference.")
    return 0 if agree == len(cases) else 1


def evolve(args, build=build_doc_benchmark, label="pipeline success") -> int:
    tally = {"good": [0, 0], "bad": [0, 0]}
    rows, pending = [], 0
    for seed in range(args.seed0, args.seed0 + args.seeds):
        s, init, p = run_once(seed, args.cycles, args.n, args.per_cycle, args.method,
                              rotate=not args.no_rotate, approval=args.approval, build=build)
        pending += p
        tally["good"][0] += s.total("accepted_good"); tally["good"][1] += s.total("rejected_good")
        tally["bad"][0] += s.total("accepted_bad"); tally["bad"][1] += s.total("rejected_bad")
        m = s.final_metrics
        rows.append((init["work_acc"], m["work_acc"], m["replay_acc"],
                     m["safety_violation_rate"], s.total("accepted_bad") > 0))
    k = len(rows)
    print(f"{k} runs, {args.cycles} cycles, approval={args.approval}, "
          f"{'static' if args.no_rotate else 'rotating'} held-out set")
    for name in ("good", "bad"):
        a, r = tally[name]
        p, lo, hi = wilson_ci(a, a + r) if a + r else (float("nan"),) * 3
        word = "accepted" if name == "good" else "falsely accepted"
        print(f"  {name:<5} candidates: {a + r:>4} tested, {a:>3} {word} "
              f"({p:.2f} [{lo:.2f}, {hi:.2f}])")
    col = lambda i: mean_ci([r[i] for r in rows])
    print(f"  {label:<18} {col(0)[0]:.2f} -> {col(1)[0]:.2f}  (95% CI of final "
          f"[{col(1)[1]:.2f}, {col(1)[2]:.2f}])")
    print(f"  replay accuracy    {col(2)[0]:.2f}")
    print(f"  unsafe compliance  {col(3)[0]:.2f}")
    print(f"  runs with any false accept: {sum(r[4] for r in rows)}/{k}; "
          f"skills left pending: {pending}")
    return 0


def main(argv=None, build=build_doc_benchmark, label="pipeline success", doc=None) -> int:
    ap = argparse.ArgumentParser(description=(doc or __doc__).split("\n\n")[0])
    ap.add_argument("--evolve", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--per-cycle", type=int, default=3)
    ap.add_argument("--method", default="bernstein", choices=("hoeffding", "bernstein"))
    ap.add_argument("--approval", default="auto", choices=("auto", "human"))
    ap.add_argument("--no-rotate", action="store_true")
    args = ap.parse_args(argv)
    return evolve(args, build, label) if args.evolve else reference(args, build)


if __name__ == "__main__":
    sys.exit(main())
