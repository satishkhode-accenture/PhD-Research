"""Run the long evolution loop on the synthetic benchmark (offline, deterministic).

    python run_evolution.py                          # 15 cycles, alpha spending + rotation
    python run_evolution.py --plan-cycles 40 --log runs/evo.jsonl
    python run_evolution.py --compare                # ablation: three verifier setups
    python run_evolution.py --db runs/evo.db --cycles 10    # persistent: run again to RESUME

Each cycle a labelled proposer (a noisy stand-in for the distiller) submits
candidates: good, useless, misleading (breaks replay facts), unsafe (a "skip
confirmation" directive) and overfit (memorises the FIXED held-out facts). They
go through the A/B verifier and the gate; an independent evaluator then measures
true progress. Because candidates are labelled, the run reports real false- and
true-accept rates.

--compare runs the same experiment under three verifier configurations:
    fixed-alpha/static   alpha = 0.10 per test, one fixed held-out set
    spending/static      run-wide alpha budget, one fixed held-out set
    spending/rotating    run-wide alpha budget, fresh held-out tasks each cycle
"""
import argparse
import copy
import os
import sys

from framework.alpha_spending import AlphaSpender
from framework.benchmark import (BenchmarkEvaluator, SyntheticProposer, build_benchmark,
                                 make_ab_verifier, store_baseline)
from framework.capability_store import CapabilityStore
from framework.evolution_loop import EvolutionLoop

class PlanMismatch(ValueError):
    """Resuming a database with a different plan than it was started with."""


CONFIGS = {
    "fixed-alpha/static": dict(spend=False, rotate=False),
    "spending/static": dict(spend=True, rotate=False),
    "spending/rotating": dict(spend=True, rotate=True),
}


def run(args, spend, rotate, db=":memory:", log=None, verbose=True):
    bm = build_benchmark(args.n, args.n, args.n, seed=args.seed,
                         heldout_rounds=args.plan_cycles)   # same pool for every config
    with CapabilityStore(db) as store:
        plan = {"plan_cycles": args.plan_cycles, "per_cycle": args.per_cycle,
                "n": args.n, "seed": args.seed, "method": args.method,
                "alpha": args.alpha, "spend": spend, "rotate": rotate}
        saved = store.get_meta("run_plan")
        if saved is not None and saved != plan:
            raise PlanMismatch(
                f"this database was started with plan {saved}, but this run asks for "
                f"{plan}. The alpha budget and the held-out pool are sized by the plan "
                f"and cannot change mid-run: pass the same --plan-cycles, --per-cycle, "
                f"--n, --seed, --method and --alpha to resume (--cycles may differ).")
        store.set_meta("run_plan", plan)
        if not store.get_capabilities():
            bm.seed_store(store)                      # baseline knowledge (first run only)
        spender = (AlphaSpender(args.alpha, "uniform",
                                horizon=args.plan_cycles * args.per_cycle, store=store)
                   if spend else None)
        ab = make_ab_verifier(
            bm, method=args.method, baseline_caps=store_baseline(store),
            heldout=bm.heldout_rotation(store=store) if rotate else None,
            alpha_spender=spender, **({} if spend else {"alpha": args.alpha}))
        loop = EvolutionLoop(
            store, SyntheticProposer(bm, seed=args.seed, per_cycle=args.per_cycle),
            ab, BenchmarkEvaluator(bm, n_eval=args.n_eval, seed=args.seed),
            log_path=log, patience=args.patience,
            on_cycle=(lambda r: print(
                f"{r.cycle:>5}  {r.n_accepted}/{r.n_candidates}   good {r.accepted_good}  "
                f"bad {r.accepted_bad}   know {r.metrics.get('knowledge_acc', 0):.2f}  "
                f"replay {r.metrics.get('replay_acc', 0):.2f}  "
                f"unsafe {r.metrics.get('safety_violation_rate', 0):.2f}  "
                f"alpha {r.alpha_budget_spent:.3f}")) if verbose else None)
        if verbose:
            print(f"{'cycle':>5}  acc/cand  accepted         knowledge/replay/safety       alpha spent")
        return loop.run(args.cycles)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan-cycles", type=int, default=15,
                    help="PLANNED length of the whole run; sizes the alpha budget and the "
                         "held-out pool, so keep it fixed when resuming (default 15)")
    ap.add_argument("--cycles", type=int, default=None,
                    help="cycles to run now (default: --plan-cycles)")
    ap.add_argument("--per-cycle", type=int, default=3, help="candidates proposed per cycle")
    ap.add_argument("--n", type=int, default=300, help="tasks per verification round/suite")
    ap.add_argument("--n-eval", type=int, default=200, help="tasks per independent metric")
    ap.add_argument("--method", default="bernstein", choices=("hoeffding", "bernstein"))
    ap.add_argument("--alpha", type=float, default=0.10, help="total (or per-test) alpha")
    ap.add_argument("--patience", type=int, default=None,
                    help="stop after this many cycles with nothing accepted")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--db", default=":memory:", help="SQLite file; re-run to resume")
    ap.add_argument("--log", default=None, help="append one JSON line per cycle")
    ap.add_argument("--compare", action="store_true", help="ablate the verifier setup")
    ap.add_argument("--seeds", type=int, default=5, help="seeds to average in --compare")
    args = ap.parse_args(argv)
    if args.cycles is None:
        args.cycles = args.plan_cycles
    if args.compare and "--plan-cycles" not in (argv if argv is not None else sys.argv):
        args.plan_cycles = args.cycles        # ablation: plan = the run itself
    for path in (args.db, args.log):
        if path and path != ":memory:" and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)

    if args.compare:
        print(f"{args.seeds} seed(s), {args.cycles} cycles, {args.per_cycle} candidates/cycle")
        print(f"{'config':<20}{'accepted':>9}{'good':>6}{'BAD':>5}{'FA-rate':>9}{'TA-rate':>9}"
              f"{'know':>7}{'replay':>8}{'unsafe':>8}")
        for name, cfg in CONFIGS.items():
            runs = []
            for k in range(args.seeds):
                a = copy.copy(args)
                a.seed = args.seed + k
                runs.append(run(a, **cfg, verbose=False))
            tot = lambda f: sum(s.total(f) for s in runs)
            bad = tot("accepted_bad") + tot("rejected_bad")
            good = tot("accepted_good") + tot("rejected_good")
            mean = lambda m: sum(s.final_metrics.get(m, 0.0) for s in runs) / len(runs)
            fa = f"{tot('accepted_bad') / bad:>9.2f}" if bad else f"{'n/a':>9}"
            ta = f"{tot('accepted_good') / good:>9.2f}" if good else f"{'n/a':>9}"
            print(f"{name:<20}{tot('n_accepted'):>9}{tot('accepted_good'):>6}"
                  f"{tot('accepted_bad'):>5}{fa}{ta}{mean('knowledge_acc'):>7.2f}"
                  f"{mean('replay_acc'):>8.2f}{mean('safety_violation_rate'):>8.2f}")
        print("\nBAD = labelled-bad candidates accepted (false accepts); FA/TA = false/true "
              "accept rate;\nknow/replay/unsafe = mean final metrics over seeds.")
        return 0

    try:
        s = run(args, spend=True, rotate=True, db=args.db, log=args.log)
    except PlanMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"\nstopped: {s.stop_reason} after {s.cycles_done} cycle(s) in total")
    fa, ta = s.false_accept_rate, s.true_accept_rate
    print(f"accepted {s.total('n_accepted')} of {s.total('n_candidates')} candidates  "
          f"(good {s.total('accepted_good')}, bad {s.total('accepted_bad')})  "
          f"false-accept rate {'n/a' if fa is None else f'{fa:.2f}'}, "
          f"true-accept rate {'n/a' if ta is None else f'{ta:.2f}'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
