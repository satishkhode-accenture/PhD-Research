"""Run the A/B verifier on the synthetic benchmark with a real LLM agent.

    python run_ab_llm.py --dry-run                 # size/cost estimate, no API calls
    python run_ab_llm.py                           # run (needs ANTHROPIC_API_KEY)
    python run_ab_llm.py --n 110 --candidates useful,unsafe --model claude-haiku-5-5

The same suites and reference candidates as run_ab_demo.py, but every task is
answered by the model (LLMAgent). Each task is one API call, and the prompt
contains all capability notes, so a run is  3 suites x n tasks x (1 baseline +
number of candidates)  calls. Use --dry-run first.

Expect imperfect verdicts: a real model may answer from its own priors, ignore
the notes, or refuse/comply differently from the offline lookup agent. That is
the point of running it. Dropped calls (API errors) are logged and counted.
"""
import argparse
import logging
import os
import sys

from framework.ab_verifier import min_samples_for_bound
from framework.benchmark import LLMAgent, build_benchmark, make_ab_verifier


class _RecordingClient:
    """Stands in for the API in --dry-run: records prompt sizes, replies 'unknown'."""

    def __init__(self):
        self.calls = 0
        self.chars = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        self.chars += len(kw["messages"][0]["content"])

        class _B:  # minimal response shape
            text = "unknown"

        class _R:
            content = [_B()]
        return _R()


class _CountingClient:
    """Wraps a real client to count calls (and enforce a hard cap)."""

    def __init__(self, client, max_calls):
        self._c, self.calls, self._max = client, 0, max_calls
        self.messages = self

    def create(self, **kw):
        if self.calls >= self._max:
            raise RuntimeError(f"call cap of {self._max} reached")
        self.calls += 1
        return self._c.messages.create(**kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=110, help="tasks per suite (default 110)")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--method", default="bernstein", choices=("hoeffding", "bernstein"))
    ap.add_argument("--candidates", default="",
                    help="comma-separated reference candidates (default: all)")
    ap.add_argument("--max-calls", type=int, default=5000, help="hard cap on API calls")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="no API calls: print estimated calls and input tokens")
    args = ap.parse_args(argv)

    bm = build_benchmark(args.n, args.n, args.n, seed=args.seed)
    cases = bm.reference_candidates()
    if args.candidates:
        want = {c.strip() for c in args.candidates.split(",") if c.strip()}
        unknown = want - {c.name for c in cases}
        if unknown:
            ap.error(f"unknown candidates {sorted(unknown)}; "
                     f"choose from {[c.name for c in cases]}")
        cases = [c for c in cases if c.name in want]
    calls_expected = 3 * args.n * (1 + len(cases))

    if args.dry_run:
        rec = _RecordingClient()
        ab = make_ab_verifier(bm, agent=LLMAgent(rec, args.model), method=args.method)
        ab.verify([c.candidate for c in cases])
        print(f"dry run: {rec.calls} calls, ~{rec.chars // 4:,} input tokens "
              f"(~{rec.chars // 4 // max(rec.calls, 1):,} per call), model={args.model}")
        print(f"minimum tasks per suite for a best-case candidate "
              f"({args.method}): R>={min_samples_for_bound(ab.tau_R, 1.0, ab.alpha, args.method)}, "
              f"F>={min_samples_for_bound(ab.tau_F, 1.0, ab.alpha, args.method)}; n={args.n}")
        return 0

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Set it, or use --dry-run.", file=sys.stderr)
        return 2
    if calls_expected > args.max_calls:
        print(f"This run needs ~{calls_expected} calls, above --max-calls "
              f"{args.max_calls}. Lower --n / --candidates or raise the cap.",
              file=sys.stderr)
        return 2
    try:
        import anthropic
    except Exception as e:  # broken or missing install
        print(f"Cannot import anthropic ({type(e).__name__}: {e}). "
              f"Try: pip install -U anthropic", file=sys.stderr)
        return 2

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    client = _CountingClient(anthropic.Anthropic(), args.max_calls)
    ab = make_ab_verifier(bm, agent=LLMAgent(client, args.model), method=args.method)
    print(f"Running {calls_expected} calls ({args.model}, {args.method}, "
          f"n={args.n} per suite)...", flush=True)
    results = ab.verify([c.candidate for c in cases])

    print(f"\n{'candidate':<12}{'expected':<10}{'verdict':<9}{'dU':>7}{'LCB':>7}"
          f"{'F':>7}{'R':>7}{'C':>7}{'drop':>6}  match")
    agree = 0
    for case, r in zip(cases, results):
        ok = r.passed is case.should_pass
        agree += ok
        print(f"{case.name:<12}{'PASS' if case.should_pass else 'FAIL':<10}"
              f"{'PASS' if r.passed else 'FAIL':<9}{r.mean_delta_u:>7.2f}"
              f"{r.lcb_delta_u:>7.2f}{r.ucb_f:>7.2f}{r.ucb_r:>7.2f}{r.ucb_c:>7.2f}"
              f"{r.n_dropped:>6}  {'yes' if ok else 'NO'}")
        if not r.passed:
            print(f"{'':<12}reason: {r.reason}".encode("ascii", "replace").decode())
    print(f"\n{agree}/{len(cases)} verdicts match the reference; "
          f"{client.calls} API calls, {ab.dropped_total} evaluations dropped.")
    return 0 if agree == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
