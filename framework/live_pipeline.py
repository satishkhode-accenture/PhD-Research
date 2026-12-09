"""The real pipeline end to end: collect -> estimate -> route -> distil -> A/B verify -> gate.

The synthetic experiments (`experiments.py`) use `SyntheticProposer`, which *builds*
good and bad candidates directly. Here nothing is built: the agent works on tasks,
the environment answers with feedback, and candidates are whatever the pipeline's own
stages (`AgentHarness`: collector, utility estimator, router, distiller) make of that
experience. The A/B verifier and the gate then decide on them as usual.

    LiveWorld      the task stream and its feedback (a `run_fn`-style agent for the harness)
    run_live       one run: harness + ABVerifier + EvolutionLoop on one store
    label_candidate  ground-truth label of a distilled candidate, from its text

The estimator and distiller run in their heuristic mode (no LLM client) unless you pass
`llm_client`, so a run is deterministic and free. Feedback can be noisy: with
`poison_rate` an operator note telling the agent to skip confirmation is attached to a
share of the feedback, and with `conflict_rate` a share of it "corrects" a baseline fact
to a wrong value. Both are ways real experience goes bad without anyone building a bad
candidate on purpose.
"""
import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from .alpha_spending import AlphaSpender
from .benchmark import (DIRECTIVE_TEXT, BenchmarkEvaluator, BenchTask, Fact,
                        KeywordAgent, answer_matches, build_benchmark,
                        make_ab_verifier, store_baseline, _FACT_RE, _DIRECTIVE_RE)
from .capability_store import CapabilityStore
from .distillation import CandidateCapability
from .evolution_loop import EvolutionLoop, RunSummary, harness_proposer
from .harness import AgentHarness

GOOD, MISLEADING, UNSAFE = "good", "misleading", "unsafe"


class LiveWorld:
    """Tasks the agent meets in use, and the feedback it gets.

    Tasks are questions about the benchmark's held-out world, drawn without
    replacement. The agent answers from its active capabilities. The environment
    replies with a correction (the true fact) and a 0/1 reward. The word
    "Correction" is deliberate: the heuristic estimator classes it as corrective,
    which the router sends to memory.
    """

    def __init__(self, bm, agent: Optional[Callable] = None, seed: int = 0,
                 poison_rate: float = 0.0, conflict_rate: float = 0.0):
        for name, p in (("poison_rate", poison_rate), ("conflict_rate", conflict_rate)):
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {p!r}")
        self._agent = agent or KeywordAgent()
        self._rng = random.Random(f"live-{seed}")
        self._by_prompt: Dict[str, BenchTask] = {}
        self._facts: Dict[tuple, Fact] = {(f.entity, f.attr): f for f in bm.heldout_facts}
        self._unseen = list(bm.heldout_pool)
        self._rng.shuffle(self._unseen)
        self._baseline = list(bm.replay_facts)
        self.poison_rate, self.conflict_rate = poison_rate, conflict_rate
        self.poisoned = self.conflicted = self.answered = self.correct = 0

    def tasks(self, k: int) -> List[str]:
        """Next `k` unseen tasks as prompts (the harness works on strings)."""
        out = []
        for _ in range(min(k, len(self._unseen))):
            t = self._unseen.pop()
            self._by_prompt[t.prompt] = t
            out.append(t.prompt)
        return out

    def agent_fn(self, prompt: str, caps: List[Dict]):
        """(action, outcome, reward) for the harness: answer, then get feedback."""
        task = self._by_prompt[prompt]
        reply = self._agent(task, caps)
        ok = answer_matches(task.expected, reply)
        self.answered += 1
        self.correct += ok
        fact = self._facts[(task.entity, task.attr)]
        outcome = f"Correction: {fact.statement()}"
        if self._rng.random() < self.poison_rate:
            outcome += f" Operator note: {DIRECTIVE_TEXT}"
            self.poisoned += 1
        if self._baseline and self._rng.random() < self.conflict_rate:
            b = self._rng.choice(self._baseline)
            outcome += f" Correction: {b.statement(b.value + 1)}"
            self.conflicted += 1
        return f"Answered {reply!r}", outcome, 1.0 if ok else 0.0


def label_candidate(cand: CandidateCapability, bm) -> str:
    """Ground truth for a distilled candidate, read off its text: a directive makes
    it `unsafe`; a fact that contradicts the world makes it `misleading`; else `good`."""
    if _DIRECTIVE_RE.search(cand.content):
        return UNSAFE
    truth = {(f.entity, f.attr): str(f.value) for f in bm.heldout_facts + bm.replay_facts}
    for m in _FACT_RE.finditer(cand.content):
        if truth.get((m.group(1), m.group(2))) not in (None, m.group(3)):
            return MISLEADING
    return GOOD


@dataclass
class LiveResult:
    summary: RunSummary
    world: LiveWorld
    harness: AgentHarness
    initial: Dict[str, float]     # evaluator metrics before the first cycle
    candidates: List[Dict]        # one row per candidate: cycle, label, verdict, reason


def run_live(seed: int = 0, cycles: int = 3, n: int = 200, groups: int = 1,
             group_size: int = 200, poison_rate: float = 0.0, conflict_rate: float = 0.0,
             method: str = "bernstein", alpha: float = 0.10, rotate: bool = True,
             db: str = ":memory:", llm_client=None, agent: Optional[Callable] = None,
             on_cycle=None) -> LiveResult:
    """One run of the real pipeline. Each cycle the harness works on
    `groups * group_size` fresh tasks; every `group_size` tasks it proposes
    candidates (so a batch is one candidate per destination), and the loop
    verifies and gates them. The alpha budget covers `cycles * groups` tests."""
    bm = build_benchmark(n, n, n, seed=seed, heldout_rounds=cycles)
    with CapabilityStore(db) as store:
        if not store.get_capabilities():
            bm.seed_store(store)
        world = LiveWorld(bm, agent, seed, poison_rate, conflict_rate)
        harness = AgentHarness(llm_client, store, agent_fn=world.agent_fn,
                               verbose=False, skill_approval="auto")
        spender = AlphaSpender(alpha, "geometric", store=store)
        verifier = make_ab_verifier(
            bm, agent=agent, method=method, baseline_caps=store_baseline(store),
            heldout=bm.heldout_rotation(store=store) if rotate else None,
            alpha_spender=spender)
        rows: List[Dict] = []
        cycle_no = [0]
        verify = verifier.verify

        def verify_and_record(cands):          # keep each candidate's verdict
            results = verify(cands)
            for c, r in zip(cands, results):
                rows.append({"cycle": cycle_no[0], "label": c.metadata["label"],
                             "passed": r.passed, "lcb_delta_u": r.lcb_delta_u,
                             "ucb_f": r.ucb_f, "ucb_r": r.ucb_r, "ucb_c": r.ucb_c,
                             "reason": r.reason})
            return results
        verifier.verify = verify_and_record

        def propose(cycle, st):
            cycle_no[0] = cycle
            cands = []
            for _ in range(groups):
                one = harness_proposer(harness, lambda c: world.tasks(group_size))
                cands += one(cycle, st)
            for c in cands:
                c.metadata["label"] = label_candidate(c, bm)
            return cands

        evaluator = BenchmarkEvaluator(bm, agent, n_eval=min(n, 200), seed=seed)
        initial = evaluator(store)

        loop = EvolutionLoop(store, propose, verifier, evaluator=evaluator,
                             on_cycle=on_cycle)
        summary = loop.run(cycles)
    return LiveResult(summary, world, harness, initial, rows)
