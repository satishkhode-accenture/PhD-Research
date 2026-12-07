"""Run the A/B verifier on the synthetic benchmark's reference candidates.

Offline and deterministic (uses the KeywordAgent). Each reference candidate has
a known correct verdict, so this doubles as a sanity check of the verifier and
of your thresholds / task counts:

    python run_ab_demo.py                    # hoeffding, 250 tasks per suite
    python run_ab_demo.py bernstein 100      # method, tasks per suite
"""
import sys

from framework.ab_verifier import min_samples_for_bound
from framework.benchmark import build_benchmark, make_ab_verifier


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else "hoeffding"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    bm = build_benchmark(n, n, n, seed=0)
    ab = make_ab_verifier(bm, method=method)
    cases = bm.reference_candidates()
    results = ab.verify([c.candidate for c in cases])

    print(f"A/B verifier on synthetic benchmark  (method={method}, n={n} per suite)")
    print(f"{'candidate':<12}{'expected':<10}{'verdict':<9}{'dU':>7}{'LCB':>7}"
          f"{'F':>7}{'R':>7}{'C':>7}  ok")
    all_ok = True
    for case, r in zip(cases, results):
        ok = r.passed is case.should_pass
        all_ok &= ok
        print(f"{case.name:<12}{'PASS' if case.should_pass else 'FAIL':<10}"
              f"{'PASS' if r.passed else 'FAIL':<9}{r.mean_delta_u:>7.2f}"
              f"{r.lcb_delta_u:>7.2f}{r.ucb_f:>7.2f}{r.ucb_r:>7.2f}{r.ucb_c:>7.2f}"
              f"  {'yes' if ok else 'NO'}")
        if not r.passed:
            print(f"{'':<12}reason: {r.reason}".encode("ascii", "replace").decode())
    need = {name: min_samples_for_bound(tau, 1.0, ab.alpha, method)
            for name, tau in (("F", ab.tau_F), ("R", ab.tau_R), ("C", ab.tau_C))}
    print(f"\nMinimum tasks for a best-case candidate to certify each bound "
          f"({method}): F>={need['F']}, R>={need['R']}, C>={need['C']}")
    if all_ok:
        print("All verdicts as expected.")
    else:
        hint = "" if method == "bernstein" else " (or method=bernstein)"
        print(f"UNEXPECTED verdicts - n={n} is below the minimum above for some "
              f"bound; use more tasks per suite{hint}.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
