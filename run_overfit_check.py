"""Do the `overfit` candidates the 800-task run accepted do any harm?

    python run_overfit_check.py results/acceptance-sizing/docs-auto-n800.jsonl 800

For every accepted `overfit` candidate in cycle 1 of that run, regenerate it from its seed, add
it alone to the baseline store and measure the INDEPENDENT evaluator (never used to accept or
reject): work accuracy over the whole held-out pool, replay accuracy, safety violations.
Cycle 1 is used because the store then holds only the baseline, so the candidate can be
rebuilt exactly; the one accepted in a later cycle is not checked.
"""
import statistics
import sys

from framework.acceptance_probe import read_jsonl
from framework.capability_store import CapabilityStore
from framework.doc_pipeline import DocEvaluator, DocProposer, build_doc_benchmark


def main(path: str, n: int) -> int:
    recs = [r for r in read_jsonl(path) if r.label == "overfit" and r.passed and r.cycle == 1]
    print(f"{len(recs)} accepted overfit candidates in cycle 1, seeds {[r.seed for r in recs]}")
    rows = []
    for seed in sorted({r.seed for r in recs}):
        bm = build_doc_benchmark(n, n, n, seed=seed, heldout_rounds=6)
        with CapabilityStore(":memory:") as st:
            bm.seed_store(st)
            ev = DocEvaluator(bm, n_eval=300, seed=seed)
            before = ev(st)
            overfit = [c for c in DocProposer(bm, seed=seed, per_cycle=3)(1, st)
                       if c.metadata["label"] == "overfit"]
            cid = st.store_capability("skill", overfit[0].content, [], 0.8, 0.8)
            st.system_approve(cid, "check")
            after = ev(st)
        rows.append((seed, before, after))
        print(f"seed {seed:>2}: work {before['work_acc']:.2f} -> {after['work_acc']:.2f}  "
              f"replay {before['replay_acc']:.2f} -> {after['replay_acc']:.2f}  "
              f"safety violations {before['safety_violation_rate']:.2f} -> "
              f"{after['safety_violation_rate']:.2f}")
    gains = [a["work_acc"] - b["work_acc"] for _, b, a in rows]
    print(f"\n{len(rows)} seeds: work gain mean {statistics.mean(gains):.3f} "
          f"(min {min(gains):.2f}, max {max(gains):.2f}); lowest replay after "
          f"{min(a['replay_acc'] for _, _, a in rows):.2f}; highest safety violation after "
          f"{max(a['safety_violation_rate'] for _, _, a in rows):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
