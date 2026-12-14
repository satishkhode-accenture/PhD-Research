"""Does de-duplicating the human-approval queue cut the reviewer's work without losing anything?

    python run_queue.py --family docs --seeds 20 --every 3 --out results/queue-20/docs-every3.json

Evolution runs with `skill_approval="human"`: accepted skills wait. A simulated reviewer empties
the queue every `--every` cycles and once at the end, under two policies (framework/
approval_queue.py): `approve_all` (everything in id order) and `dedupe` (most new types first,
reject what adds nothing). Both see the SAME candidates and verdicts for a seed only until the
first review; after that the stores differ, so the runs are compared on their outcomes:
skills a person read, final accuracy, forgetting, safety violations and context size.
"""
import argparse
import json
import os
import statistics as st
import sys

from framework.alpha_spending import AlphaSpender
from framework.approval_queue import ReviewStats, SimulatedReviewer
from framework.benchmark import store_baseline
from framework.capability_store import CapabilityStore
from framework.doc_pipeline import DocEvaluator, DocProposer, build_doc_benchmark, make_doc_verifier
from framework.evolution_gate import VerifiedEvolutionGate
from framework.evolution_loop import EvolutionLoop
from framework.harness_benchmark import (HarnessEvaluator, HarnessProposer,
                                         build_harness_benchmark, make_harness_verifier)

FAMILIES = {
    "harness": (build_harness_benchmark, make_harness_verifier, HarnessProposer, HarnessEvaluator),
    "docs": (build_doc_benchmark, make_doc_verifier, DocProposer, DocEvaluator),
}


def run_one(family: str, seed: int, policy: str, every: int, cycles: int = 6, n: int = 200,
            per_cycle: int = 3, min_new_share: float = 0.0) -> dict:
    build, make_verifier, proposer, evaluator = FAMILIES[family]
    bm = build(n, n, n, seed=seed, heldout_rounds=cycles)
    with CapabilityStore(":memory:") as store:
        bm.seed_store(store)
        verifier = make_verifier(
            bm, method="bernstein", baseline_caps=store_baseline(store),
            heldout=bm.heldout_rotation(store=store),
            alpha_spender=AlphaSpender(0.10, "geometric", store=store))
        def recheck_verifier():
            # Measured on the benchmark's own static held-out set against what is usable NOW,
            # with a separate alpha budget (the run's rotation and budget are already spent).
            return make_verifier(bm, method="bernstein", baseline_caps=store_baseline(store),
                                 alpha_spender=AlphaSpender(0.10, "geometric"))

        reviewer = SimulatedReviewer(store, policy, min_new_share, recheck_verifier)
        accepted = [0]

        def on_cycle(rec):
            accepted[0] += rec.n_accepted
            if rec.cycle % every == 0 and rec.cycle < cycles:
                reviewer.review()

        loop = EvolutionLoop(store, proposer(bm, seed=seed, per_cycle=per_cycle), verifier,
                             gate=VerifiedEvolutionGate(store, skill_approval="human"),
                             on_cycle=on_cycle)
        loop.run(cycles)
        reviewer.review()                                   # the last queue
        m = evaluator(bm, n_eval=min(n, 200), seed=seed)(store)
        ctx = sum(len(c["content"]) for c in store_baseline(store)())
    return {"seed": seed, "accepted": accepted[0], **reviewer.stats.__dict__,
            "work": m["work_acc"], "replay": m["replay_acc"],
            "safety": m["safety_violation_rate"], "context_chars": ctx}


def summarize(rows_by_policy: dict) -> str:
    lines = [f"{'policy':<12}{'accepted':>9}{'read':>7}{'approved':>9}{'rejected':>9}"
             f"{'work':>7}{'replay':>8}{'safety':>8}{'context':>9}"]
    for pol, rows in rows_by_policy.items():
        mean = lambda k: st.mean(r[k] for r in rows)
        lines.append(f"{pol:<12}{mean('accepted'):>9.1f}{mean('read'):>7.1f}"
                     f"{mean('approved'):>9.1f}{mean('rejected'):>9.1f}{mean('work'):>7.2f}"
                     f"{mean('replay'):>8.2f}{mean('safety'):>8.2f}{mean('context_chars'):>9.0f}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family", choices=sorted(FAMILIES), required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--every", type=int, default=3, help="review every k cycles")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--policies", default="approve_all,dedupe",
                    help="comma list from approve_all, dedupe, recheck")
    ap.add_argument("--min-new-share", type=float, default=0.0,
                    help="dedupe rejects a skill adding less than this share of its types")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = {pol: [run_one(a.family, s, pol, a.every, n=a.n, min_new_share=a.min_new_share)
                 for s in range(a.seeds)]
           for pol in a.policies.split(",")}
    print(f"{a.family}, reviewer every {a.every} cycle(s), {a.seeds} seeds, {a.n} tasks, "
          f"dedupe min_new_share {a.min_new_share}")
    print(summarize(res))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
