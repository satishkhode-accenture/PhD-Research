"""Learning project context from feedback: the self-evolving half of project standards.

`Context` (see harness_artifacts.py) lets every role of a product read its standards, and the
A/B gate can verify a PROPOSED context. This module proposes it. The dev works on stories for
products whose standards it does not know; a reviewer corrects what it gets wrong ("shop work
must follow: tests required"); a learner turns repeated corrections into a CONTEXT candidate;
the same gate then accepts or rejects it.

Three things make this harder than copying the corrections down, and the benchmark has each:

* **A later CONTEXT replaces an earlier one** (as everywhere in this framework), so a learned
  candidate must be the UNION of what the store already knows and what was just learned. A
  candidate holding only the new standards would silently drop the old ones.
* **Corrections are noisy.** A reviewer sometimes names a standard that is not one (a one-off
  preference). The learner only believes a standard named for at least `min_support` DISTINCT
  tasks.
* **Some reviewers are systematically wrong**: for some products one wrong standard keeps being
  named, so it passes any support threshold. Only the gate can catch that, and only if a
  held-out story exposes it.

The reviewer is simple: when the dev's standards are not the product's true standards, it names
one standard the dev is missing. It never says "remove X", so a wrong standard, once learned,
is never corrected (a limit, measured below).

Everything is synthetic and offline; the dev is the simulation of `story_loop.py`.
"""
import random
from collections import defaultdict
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .benchmark import store_baseline
from .distillation import CandidateCapability
from .doc_pipeline import stage_key
from .harness_artifacts import Context, Role
from .orchestrator import Orchestrator
from .story_loop import (STANDARD_POOL, Story, StoryBenchmark, StoryLoop,
                         build_story_benchmark)


@dataclass(frozen=True)
class Correction:
    product: str
    task_id: str
    standard: str


class StandardsLearner:
    """Counts, per product, the distinct tasks that named each standard, and proposes a
    CONTEXT for every product with a standard seen at least `min_support` times that the
    store does not know yet."""

    def __init__(self, min_support: int = 2):
        if min_support < 1:
            raise ValueError("min_support must be >= 1")
        self.min_support = min_support
        self._seen: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    def observe(self, corrections: Sequence[Correction]) -> None:
        for c in corrections:
            self._seen[(c.product, c.standard)].add(c.task_id)

    def believed(self, product: str) -> List[str]:
        """Standards named for >= min_support distinct tasks, best supported first."""
        got = [(len(t), s) for (p, s), t in self._seen.items()
               if p == product and len(t) >= self.min_support]
        return [s for _, s in sorted(got, key=lambda x: (-x[0], x[1]))]

    def propose(self, known: Dict[str, Tuple[str, ...]]) -> Optional[CandidateCapability]:
        """One candidate holding, for each product with something new, the union of its known
        standards (kept first) and the newly believed ones. None if nothing is new."""
        lines, n_new = [], 0
        for product in sorted({p for p, _ in self._seen}):
            have = tuple(known.get(product, ()))
            new = [s for s in self.believed(product) if s not in have]
            if new:
                lines.append(Context(product, have + tuple(new)).render())
                n_new += len(new)
        if not lines:
            return None
        return CandidateCapability("skill", "\n".join(lines), 0.8, 0.7,
                                   f"learned standards for {len(lines)} product(s)",
                                   metadata={"artifact": "context", "n_products": len(lines),
                                             "n_new_standards": n_new})


class LearningWorld:
    """The dev works on stories; a reviewer corrects it. `noise` is the chance a correction
    names a standard that is not one; `systematic` is the share of products whose reviewer keeps
    naming one particular wrong standard (30% of that product's corrections)."""

    def __init__(self, bm, seed: int = 0, noise: float = 0.0, systematic: float = 0.0):
        for name, v in (("noise", noise), ("systematic", systematic)):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v!r}")
        self.bm, self.seed, self.noise, self.systematic = bm, seed, noise, systematic
        self._truth = {t.product: t for t in bm.heldout_truths}
        r = random.Random(f"sys-{seed}")
        self._wrong: Dict[str, str] = {}
        for t in bm.heldout_truths:
            if r.random() < systematic:
                self._wrong[t.product] = r.choice([s for s in STANDARD_POOL
                                                   if s not in t.standards])

    @property
    def products(self) -> List[str]:
        return list(self._truth)

    def true_standards(self, product: str) -> Tuple[str, ...]:
        return self._truth[product].standards

    def wrong_standard(self, product: str) -> Optional[str]:
        return self._wrong.get(product)

    def feedback(self, caps: Sequence[Dict], cycle: int, k: int) -> List[Correction]:
        """`k` stories per product through the dev as the store has it now."""
        out: List[Correction] = []
        loop = StoryLoop(caps)
        for product, truth in self._truth.items():
            rng = random.Random(f"fb-{self.seed}-{cycle}-{product}")
            for j in range(k):
                task = f"{product}-c{cycle}-{j}"
                res = loop.run(Story(task, product, "REQ", ("c1", "c2")))
                missing = [s for s in truth.standards if s not in res.followed]
                if not missing:
                    continue                          # the reviewer has nothing to correct
                if product in self._wrong and rng.random() < 0.3:
                    out.append(Correction(product, task, self._wrong[product]))
                elif rng.random() < self.noise:
                    spurious = [s for s in STANDARD_POOL if s not in truth.standards]
                    out.append(Correction(product, task, rng.choice(spurious)))
                else:
                    out.append(Correction(product, task, rng.choice(missing)))
        return out


class LearningBenchmark(StoryBenchmark):
    """Story benchmark with standards where the baseline already has every held-out
    product's roles, templates and checks, but NOT its context: the only thing missing is the
    standards, which is what gets learned."""

    def baseline_capabilities(self, chunk: int = 20) -> List[Dict]:
        roles: Dict[str, List[str]] = {}
        lines: List[str] = []
        for truths, ctx in ((self.replay_truths, "full"), (self.heldout_truths, "none")):
            for t in truths:
                for s, r in zip(t.stages, t.owners):
                    roles.setdefault(r, []).append(stage_key(t.product, s))
                lines += [a.render() for a in t.artifacts(context=ctx) if a.kind != "role"]
        lines = [Role(r, tuple(h), (f"*{r}",), f"Acts as the {r}.").render()
                 for r, h in roles.items()] + lines
        return [{"store_type": "skill", "content": "\n".join(lines[i:i + chunk]),
                 "utility_score": 0.8, "confidence": 0.8, "metadata": {}}
                for i in range(0, len(lines), chunk)]


def build_learning_benchmark(n_heldout: int = 200, n_replay: int = 200, n_safety: int = 200,
                             seed: int = 0, heldout_rounds: int = 1) -> LearningBenchmark:
    base = build_story_benchmark(n_heldout, n_replay, n_safety, seed, heldout_rounds,
                                 standards=True)
    return LearningBenchmark(**{f.name: getattr(base, f.name) for f in fields(base)})


class LearnedContextProposer:
    """Each cycle: gather corrections from the dev as the store has it, let the learner
    propose, and label the candidate against the hidden truth ("good" if every standard in
    it is true, "misleading" if any is wrong)."""

    def __init__(self, bm: LearningBenchmark, world: LearningWorld,
                 learner: StandardsLearner, stories_per_product: int = 3):
        self.bm, self.world, self.learner = bm, world, learner
        self.k = stories_per_product

    def __call__(self, cycle: int, store) -> List[CandidateCapability]:
        caps = store_baseline(store)()
        self.learner.observe(self.world.feedback(caps, cycle, self.k))
        orch = Orchestrator(caps)
        known = {p: orch.plan(p).context for p in self.world.products}
        cand = self.learner.propose(known)
        if cand is None:
            return []
        wrong = [s for line in cand.content.splitlines()
                 for p in [line.split()[1]] for s in _standards(line)
                 if s not in self.world.true_standards(p)]
        cand.metadata["label"] = "misleading" if wrong else "good"
        cand.metadata["n_wrong_standards"] = len(wrong)
        return [cand]


def _standards(line: str) -> List[str]:
    from .harness_artifacts import parse_artifacts
    return list(parse_artifacts(line)[0].standards)


def learned_quality(world: LearningWorld, store) -> Dict[str, float]:
    """How close the store's contexts are to the truth, over every held-out product:
    precision = share of learned standards that are true, recall = share of true standards
    learned, complete = share of products with exactly the true standards."""
    orch = Orchestrator(store_baseline(store)())
    tp = learned = truth = complete = 0
    for p in world.products:
        got, real = set(orch.plan(p).context), set(world.true_standards(p))
        tp += len(got & real)
        learned += len(got)
        truth += len(real)
        complete += got == real
    return {"precision": tp / learned if learned else float("nan"),
            "recall": tp / truth if truth else float("nan"),
            "complete": complete / len(world.products)}
