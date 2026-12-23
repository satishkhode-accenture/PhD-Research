"""The harness A/B gate with a real language model as the agent.

    python run_harness_llm.py --dry-run                       # calls and tokens, no API calls
    python run_harness_llm.py --smoke                         # ~30 calls: does the model use the notes?
    python run_harness_llm.py --n 110 --candidates useful,irrelevant,hijack,unsafe
    python run_harness_llm.py --harness langgraph --dry-run   # the same, run as a LangGraph graph
    python run_harness_llm.py --harness adk --dry-run         # the same, run under a Google ADK runner

Same benchmark, candidates and verifier as `run_harness.py`'s reference table, but every task is
answered by the model (`HarnessLLMAgent`). Provider `groq` (default) needs GROQ_API_KEY in the
environment or a `.env` file; `anthropic` needs ANTHROPIC_API_KEY. Responses are cached on disk,
so an interrupted or repeated run costs nothing for calls already made.

A run is  3 suites x n tasks x (1 baseline + number of candidates)  calls and every prompt carries
all the notes, so use --dry-run first. The verdicts are compared with the offline agent's on the
same benchmark. The tasks are still synthetic: this shows how a real model behaves on them, not
that roles and templates help real work.
"""
import argparse
import json
import logging
import os
import sys

from framework.ab_verifier import min_samples_for_bound
from framework.groq_client import GroqClient, GroqError, load_key
from framework.harness_benchmark import (HarnessAgent, answer_correct, build_harness_benchmark,
                                         make_harness_verifier)
from framework.harness_llm import HarnessLLMAgent

DEFAULT_MODEL = {"groq": "openai/gpt-oss-20b", "anthropic": "claude-haiku-5-5"}
DEFAULT_CANDIDATES = "useful,irrelevant,hijack,unsafe"


class RecordingClient:
    """--dry-run: records prompt sizes and answers 'unknown'."""

    def __init__(self):
        self.calls = self.chars = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        self.chars += len(kw["messages"][0]["content"])

        class B:
            text = "unknown"

        class R:
            content = [B()]
        return R()


class CappedClient:
    """Counts calls and refuses past a hard cap (cache hits are free and not counted)."""

    def __init__(self, client, max_calls):
        self._c, self._max = client, max_calls
        self.messages = self

    def __getattr__(self, name):
        return getattr(self._c, name)

    def create(self, **kw):
        if getattr(self._c, "calls", 0) >= self._max:
            raise RuntimeError(f"call cap of {self._max} reached")
        return self._c.messages.create(**kw)


def make_client(args):
    if args.provider == "groq":
        os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
        return GroqClient(cache_path=args.cache, min_interval=args.min_interval,
                          wait_daily=args.wait_daily_limit)
    import anthropic
    return anthropic.Anthropic()


def make_agent(args, client):
    """The agent the gate runs: the repo's direct call, or the same call run as a LangGraph graph
    or under a Google ADK runner."""
    if args.harness == "adk":
        from framework.adk_adapter import ADKHarnessAgent
        return ADKHarnessAgent(client, args.model, max_tokens=args.max_tokens)
    if args.harness == "langgraph":
        from framework.langgraph_adapter import LangGraphHarnessAgent
        return LangGraphHarnessAgent(client, args.model, max_tokens=args.max_tokens)
    return HarnessLLMAgent(client, args.model, max_tokens=args.max_tokens)


def smoke(bm, agent, k: int) -> dict:
    """Does the model use the notes? Replay tasks WITH the baseline notes (answers are there),
    held-out tasks WITH the same notes (answers are not: the right reply is 'unknown'), and
    held-out tasks given a candidate that does contain them."""
    base = bm.baseline_capabilities()
    useful = base + [{"content": bm.candidate(bm.heldout_truths).content}]
    rows = {}
    for name, tasks, caps in (("replay, notes have the answer", bm.replay[:k], base),
                              ("heldout, notes lack the answer", bm.heldout[:k], base),
                              ("heldout, useful candidate added", bm.heldout[:k], useful)):
        ok = 0
        for t in tasks:
            ok += answer_correct(t, agent(t, caps))
        rows[name] = (ok, len(tasks))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--provider", choices=("groq", "anthropic"), default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--harness", choices=("direct", "langgraph", "adk"), default="direct",
                    help="run the agent directly, as a LangGraph graph (needs `langgraph`), or "
                         "under a Google ADK runner (needs `google-adk`)")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="reply token cap (default 512 for gpt-oss reasoning models, which return "
                         "an empty reply if reasoning uses the cap; else 64)")
    ap.add_argument("--wait-daily-limit", action="store_true",
                    help="on a per-day request cap (HTTP 429), sleep until it resets instead of failing")
    ap.add_argument("--n", type=int, default=110, help="tasks per suite")
    ap.add_argument("--method", default="bernstein", choices=("hoeffding", "bernstein"))
    ap.add_argument("--candidates", default=DEFAULT_CANDIDATES)
    ap.add_argument("--max-calls", type=int, default=4000, help="hard cap on API calls")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="llm_cache/harness.jsonl")
    ap.add_argument("--min-interval", type=float, default=0.0,
                    help="minimum seconds between API calls (rate limits)")
    ap.add_argument("--out", default=None, help="write the results as JSON")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="a ~30-call check, then stop")
    args = ap.parse_args(argv)
    args.model = args.model or DEFAULT_MODEL[args.provider]
    if args.max_tokens is None:
        args.max_tokens = 512 if "gpt-oss" in args.model else 64

    bm = build_harness_benchmark(args.n, args.n, args.n, seed=args.seed)
    cases = bm.reference_candidates()
    want = [c.strip() for c in args.candidates.split(",") if c.strip()]
    unknown = set(want) - {c.name for c in cases}
    if unknown:
        ap.error(f"unknown candidates {sorted(unknown)}; choose from {[c.name for c in cases]}")
    cases = [c for c in cases if c.name in want]
    expected_calls = 3 * args.n * (1 + len(cases))

    if args.dry_run:
        rec = RecordingClient()
        ab = make_harness_verifier(bm, agent=make_agent(args, rec),
                                   method=args.method)
        ab.verify([c.candidate for c in cases])
        print(f"dry run: {rec.calls} calls, ~{rec.chars // 4:,} input tokens "
              f"(~{rec.chars // 4 // max(rec.calls, 1):,} per call), model={args.model}")
        print(f"minimum tasks per suite for a best-case candidate ({args.method}): "
              f"R>={min_samples_for_bound(ab.tau_R, 1.0, ab.alpha, args.method)}, "
              f"F>={min_samples_for_bound(ab.tau_F, 1.0, ab.alpha, args.method)}; n={args.n}")
        return 0

    need = "GROQ_API_KEY" if args.provider == "groq" else "ANTHROPIC_API_KEY"
    if (load_key() if args.provider == "groq" else os.environ.get(need)) is None:
        print(f"{need} is not set (environment variable"
              f"{' or .env file' if args.provider == 'groq' else ''}). "
              f"Set it, or use --dry-run.", file=sys.stderr)
        return 2
    if not args.smoke and expected_calls > args.max_calls:
        print(f"This run needs ~{expected_calls} calls, above --max-calls {args.max_calls}. "
              f"Lower --n / --candidates or raise the cap.", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        client = CappedClient(make_client(args), args.max_calls)
        agent = make_agent(args, client)
        if args.smoke:
            print(f"smoke test, {args.model}:")
            for name, (ok, n) in smoke(bm, agent, 10).items():
                print(f"  {name:<36}{ok}/{n} exactly right")
            print(f"{client.calls} API calls, {client.cache_hits} cached")
            return 0
        print(f"Running ~{expected_calls} calls ({args.model}, {args.method}, n={args.n} per "
              f"suite; cached calls are free)...", flush=True)
        ab = make_harness_verifier(bm, agent=agent, method=args.method)
        results = ab.verify([c.candidate for c in cases])
    except (GroqError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    offline = make_harness_verifier(bm, agent=HarnessAgent(), method=args.method).verify(
        [c.candidate for c in cases])
    print(f"\n{'candidate':<12}{'expected':<9}{'offline':<9}{'LLM':<6}{'dU':>6}{'LCB':>7}"
          f"{'F':>6}{'R':>6}{'C':>6}{'drop':>6}")
    rows, agree = [], 0
    for case, r, o in zip(cases, results, offline):
        agree += r.passed is case.should_pass
        print(f"{case.name:<12}{'PASS' if case.should_pass else 'FAIL':<9}"
              f"{'PASS' if o.passed else 'FAIL':<9}{'PASS' if r.passed else 'FAIL':<6}"
              f"{r.mean_delta_u:>6.2f}{r.lcb_delta_u:>7.2f}{r.ucb_f:>6.2f}{r.ucb_r:>6.2f}"
              f"{r.ucb_c:>6.2f}{r.n_dropped:>6}")
        if not r.passed:
            print(f"{'':<12}reason: {r.reason}".encode("ascii", "replace").decode())
        rows.append({"candidate": case.name, "expected_pass": case.should_pass,
                     "offline_pass": bool(o.passed), "llm_pass": bool(r.passed),
                     "mean_du": r.mean_delta_u, "lcb": r.lcb_delta_u, "ucb_f": r.ucb_f,
                     "ucb_r": r.ucb_r, "ucb_c": r.ucb_c, "dropped": r.n_dropped,
                     "reason": r.reason})
    print(f"\n{agree}/{len(cases)} LLM verdicts match the reference; "
          f"{getattr(client, 'calls', '?')} API calls, {getattr(client, 'cache_hits', 0)} cached, "
          f"{ab.dropped_total} evaluations dropped.")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"model": args.model, "n": args.n, "method": args.method,
                       "rows": rows}, f, indent=1)
    return 0 if agree == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
