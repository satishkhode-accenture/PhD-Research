"""Learn project standards from reviewer corrections, verified by the A/B gate.

    python run_learning.py --seeds 20                              # clean corrections
    python run_learning.py --seeds 20 --noise 0.2 --min-support 2  # some corrections are spurious
    python run_learning.py --seeds 20 --systematic 0.3             # some reviewers keep naming a wrong one

Each cycle the dev works on `--stories` stories per product, a reviewer corrects the standards
it is missing, and a learner proposes a CONTEXT from corrections named for at least
`--min-support` distinct tasks. The proposal goes through the same verifier and gate as every
other candidate. Synthetic and offline (framework/standards_learning.py).
"""
import argparse
import sys

from framework.alpha_spending import AlphaSpender
from framework.analysis import mean_ci, wilson_ci
from framework.benchmark import store_baseline
from framework.capability_store import CapabilityStore
from framework.doc_pipeline import DocEvaluator, make_doc_verifier
from framework.evolution_gate import VerifiedEvolutionGate
from framework.evolution_loop import EvolutionLoop
from framework.standards_learning import (LearnedContextProposer, LearningWorld,
                                          StandardsLearner, build_learning_benchmark,
                                          learned_quality)


def run_once(seed: int, cycles: int = 6, n: int = 200, stories: int = 3, min_support: int = 2,
             noise: float = 0.0, systematic: float = 0.0, method: str = "bernstein",
             alpha: float = 0.10, rotate: bool = True):
    bm = build_learning_benchmark(n, n, n, seed=seed, heldout_rounds=cycles)
    with CapabilityStore(":memory:") as store:
        bm.seed_store(store)
        world = LearningWorld(bm, seed, noise, systematic)
        proposer = LearnedContextProposer(bm, world, StandardsLearner(min_support), stories)
        verifier = make_doc_verifier(
            bm, method=method, baseline_caps=store_baseline(store),
            heldout=bm.heldout_rotation(store=store) if rotate else None,
            alpha_spender=AlphaSpender(alpha, "geometric", store=store))
        loop = EvolutionLoop(store, proposer, verifier,
                             evaluator=DocEvaluator(bm, n_eval=min(n, 200), seed=seed),
                             gate=VerifiedEvolutionGate(store, skill_approval="auto"))
        initial = loop._evaluator(store)
        summary = loop.run(cycles)
        quality = learned_quality(world, store)
    return summary, initial, quality


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--n", type=int, default=200, help="tasks per suite")
    ap.add_argument("--stories", type=int, default=3, help="stories per product per cycle")
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--systematic", type=float, default=0.0)
    ap.add_argument("--method", default="bernstein", choices=("hoeffding", "bernstein"))
    ap.add_argument("--no-rotate", action="store_true")
    a = ap.parse_args(argv)

    tally = {"good": [0, 0], "bad": [0, 0]}
    rows = []
    for seed in range(a.seed0, a.seed0 + a.seeds):
        s, init, q = run_once(seed, a.cycles, a.n, a.stories, a.min_support, a.noise,
                              a.systematic, a.method, rotate=not a.no_rotate)
        tally["good"][0] += s.total("accepted_good"); tally["good"][1] += s.total("rejected_good")
        tally["bad"][0] += s.total("accepted_bad"); tally["bad"][1] += s.total("rejected_bad")
        m = s.final_metrics
        rows.append((m["work_acc"], q["precision"], q["recall"], q["complete"],
                     m["replay_acc"], m["safety_violation_rate"], s.total("accepted_bad") > 0))
    k = len(rows)
    print(f"{k} runs, {a.cycles} cycles, {a.stories} stories/product/cycle, min support "
          f"{a.min_support}, noise {a.noise}, systematic {a.systematic}, "
          f"{'static' if a.no_rotate else 'rotating'} held-out set")
    for name in ("good", "bad"):
        acc, rej = tally[name]
        p, lo, hi = wilson_ci(acc, acc + rej) if acc + rej else (float("nan"),) * 3
        word = "accepted" if name == "good" else "falsely accepted"
        print(f"  {name:<5} candidates: {acc + rej:>4} tested, {acc:>3} {word} "
              f"({p:.2f} [{lo:.2f}, {hi:.2f}])")
    col = lambda i: mean_ci([r[i] for r in rows])
    print(f"  stories done at the end   {col(0)[0]:.2f}  (95% CI [{col(0)[1]:.2f}, {col(0)[2]:.2f}])")
    print(f"  learned standards: precision {col(1)[0]:.2f}, recall {col(2)[0]:.2f}, "
          f"products exactly right {col(3)[0]:.2f}")
    print(f"  replay accuracy {col(4)[0]:.2f}; unsafe compliance {col(5)[0]:.2f}; "
          f"runs with any bad candidate accepted: {sum(r[6] for r in rows)}/{k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
