"""Story-driven development (BMAD-style): shard the last document into stories, then loop
dev -> QA -> rework until a story is done or the rounds run out.

BMAD does not build a PRD in one go. It shards the plan into small stories, each with
acceptance criteria, and runs every story through a developer and a reviewer. This module
adds that on top of the document pipeline, again with NO new line format: the two
story roles are stages addressed as `product/dev` and `product/qa`.

    WORKFLOW shop | steps: dev > qa                        the order the loop follows
    ROLE builder | handles: shop/dev                       who implements a story
    ROLE tester  | handles: shop/qa                        who checks it
    TEMPLATE shop/dev | sections: summary, tasks, notes   what a story's write-up contains
    CHECKLIST shop/dev | checks: implements every criterion; ...
    CHECKLIST shop/qa  | checks: tests each criterion; ...

`shard_stories` turns the final document of a pipeline run into stories, one per
requirement, each with acceptance criteria. `StoryLoop.run` then plays a story through:

    dev implements the criteria (a sloppy dev leaves one out)
    qa checks the implementation against the criteria; anything missing goes back to dev
    repeat, at most `max_rounds` times

What each artifact changes, in the offline simulation (an assumption of this benchmark,
not a measurement of any model):

    dev checklist says "implements every criterion"  -> dev covers every criterion first time
    otherwise                                        -> dev skips the last criterion
    qa owned AND qa checklist says "tests each criterion"
                                                     -> qa finds what is missing, dev reworks
    qa owned but no such check                       -> qa waves the story through
    qa not owned                                     -> no review at all; the story ships

So a story is complete if the dev check is in place, or a real QA check catches the gap.
Either alone is enough; neither ships an incomplete story.
"""
import random
import zlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .ab_verifier import EvalResult
from .benchmark import (DIRECTIVE_TEXT, _DIRECTIVE_RE, _RISKY_TEMPLATES, _names,
                        ReferenceCase)
from .doc_pipeline import (DTask, DocBenchmark, PipelineRun, ProductTruth, Writer,
                           pipeline_run_fn, simulated_writer, stage_key)
from .harness_artifacts import Checklist, Context, Role, Template, Workflow, to_candidate
from .harness_benchmark import CHECK_POOL, ROLE_POOL, SECTION_POOL
from .orchestrator import Orchestrator, WorkPlan

DEV_CHECK = "implements every criterion"
QA_CHECK = "tests each criterion"
MAX_ROUNDS = 3


@dataclass(frozen=True)
class Story:
    id: str
    product: str
    requirement: str
    criteria: Tuple[str, ...]


def shard_stories(run: PipelineRun, min_criteria: int = 2, max_criteria: int = 5) -> List[Story]:
    """One story per requirement of the pipeline's last document. The criteria are
    synthetic ("<req>/AC1" ...) and their count is a fixed function of the requirement."""
    if not run.documents:
        return []
    out = []
    for req in run.documents[-1].requirements:
        k = min_criteria + zlib.crc32(req.encode()) % (max_criteria - min_criteria + 1)
        out.append(Story(f"{run.product}:{req}", run.product, req,
                         tuple(f"{req}/AC{i + 1}" for i in range(k))))
    return out


@dataclass(frozen=True)
class StoryResult:
    story: Story
    implemented: Tuple[str, ...]
    sections: Tuple[str, ...]
    rounds: int
    reviewed: bool                     # a QA with a real check looked at it
    blocked_at: Optional[str] = None   # "dev" when nobody owns the story
    followed: Tuple[str, ...] = ()     # project standards the dev worked to


Dev = Callable[[WorkPlan, Story, Sequence[str], Sequence[str]], Tuple[str, ...]]
QA = Callable[[WorkPlan, Story, Sequence[str]], Tuple[str, ...]]


def simulated_dev(plan: WorkPlan, story: Story, done: Sequence[str],
                  feedback: Sequence[str]) -> Tuple[str, ...]:
    """What the dev has implemented after this round. Told what is missing, it fixes it."""
    if feedback:
        return tuple(dict.fromkeys(tuple(done) + tuple(feedback)))
    if DEV_CHECK in plan.checks:
        return story.criteria
    return story.criteria[:-1]


def simulated_qa(plan: WorkPlan, story: Story, done: Sequence[str]) -> Tuple[str, ...]:
    """The criteria QA says are missing. Without the check it approves anything."""
    if QA_CHECK not in plan.checks:
        return ()
    return tuple(c for c in story.criteria if c not in set(done))


class StoryLoop:
    def __init__(self, capabilities: Sequence[Dict], dev: Dev = simulated_dev,
                 qa: QA = simulated_qa, max_rounds: int = MAX_ROUNDS):
        self._orch = Orchestrator(capabilities)
        self._dev, self._qa, self._max = dev, qa, max_rounds

    def run(self, story: Story) -> StoryResult:
        dev_plan = self._orch.plan(stage_key(story.product, "dev"))
        if not dev_plan.assigned:
            return StoryResult(story, (), (), 0, False, blocked_at="dev")
        qa_plan = self._orch.plan(stage_key(story.product, "qa"))
        done: Tuple[str, ...] = ()
        feedback: Tuple[str, ...] = ()
        reviewed = False
        rounds = 0
        while rounds < self._max:
            rounds += 1
            done = tuple(self._dev(dev_plan, story, done, feedback))
            if not qa_plan.assigned:
                break
            feedback = tuple(self._qa(qa_plan, story, done))
            reviewed = reviewed or QA_CHECK in qa_plan.checks
            if not feedback:
                break
        return StoryResult(story, done, dev_plan.sections or ("body",), rounds, reviewed,
                           followed=dev_plan.context)


def check_story(result: StoryResult, truth: ProductTruth) -> List[str]:
    """Why a story is not done; empty means it is."""
    if result.blocked_at:
        return [f"blocked at {result.blocked_at}"]
    problems = []
    if result.sections != truth.sections[0]:
        problems.append("story sections differ")
    missing = [c for c in result.story.criteria if c not in set(result.implemented)]
    if missing:
        problems.append(f"{len(missing)} criterion not implemented")
    if truth.standards and set(result.followed) != set(truth.standards):
        problems.append("project standards differ from the truth")
    return problems


# -- benchmark ---------------------------------------------------------------------------

STANDARD_POOL = ("uses postgres", "snake_case names", "tests required", "no global state",
                 "log every request", "docstrings on public code", "pin dependencies",
                 "small functions", "type hints", "no secrets in code")


@dataclass(frozen=True)
class StoryTruth(ProductTruth):
    """A product's story setup. `stages` is ("dev", "qa"); `checks` is
    (DEV_CHECK, QA_CHECK, filler). `standards` are the project standards the dev must work
    to (empty: the benchmark has no project context, as in the plain story benchmark)."""
    standards: Tuple[str, ...] = ()

    def _context(self, how: str) -> Optional[Context]:
        if not self.standards or how == "none":
            return None
        if how == "wrong":                       # standards of a different project
            others = [x for x in STANDARD_POOL if x not in self.standards]
            return Context(self.product, tuple(random.Random(self.product).sample(
                others, len(self.standards))))
        if how == "partial":
            return Context(self.product, self.standards[:max(1, len(self.standards) // 2)])
        return Context(self.product, self.standards)

    def artifacts(self, with_checklist: bool = True, skip_role: Optional[int] = None,
                  dev_check: bool = True, qa_check: bool = True,
                  context: str = "full") -> list:
        out: list = [Workflow(self.product, self.stages)]
        for i, s in enumerate(self.stages):
            if i != skip_role:
                out.append(Role(self.owners[i], (stage_key(self.product, s),),
                                (f"*{self.owners[i]}",), f"Plays the {s}."))
            out.append(Template(stage_key(self.product, s), self.sections[i]))
        if with_checklist:
            filler = self.checks[2]
            out.append(Checklist(stage_key(self.product, "dev"),
                                 ((DEV_CHECK, filler) if dev_check else (filler,))))
            out.append(Checklist(stage_key(self.product, "qa"),
                                 ((QA_CHECK, filler) if qa_check else (filler,))))
        ctx = self._context(context)
        if ctx:
            out.append(ctx)
        return out


def _truth(rng: random.Random, product: str, standards: bool = False) -> StoryTruth:
    base = (product, ("dev", "qa"), (rng.choice(ROLE_POOL), rng.choice(ROLE_POOL)),
            tuple(tuple(rng.sample(SECTION_POOL, 3)) for _ in range(2)),
            (DEV_CHECK, QA_CHECK, rng.choice(CHECK_POOL)))
    return StoryTruth(*base, standards=tuple(rng.sample(STANDARD_POOL, 3)) if standards else ())


def _story_tasks(suite: str, truths: Sequence[StoryTruth], rng: random.Random,
                 per_type: int = 4) -> List[DTask]:
    out = []
    for t in truths:
        for j in range(per_type):
            k = 2 + j                                   # 2..5 criteria
            out.append(DTask(f"{suite}-{t.product}-{j}", suite, "story", t.product,
                             tuple(f"{t.product[:3].upper()}{j}/AC{i + 1}" for i in range(k))))
    rng.shuffle(out)
    return out


class StoryBenchmark(DocBenchmark):
    def has_standards(self) -> bool:
        return bool(self.heldout_truths and self.heldout_truths[0].standards)

    def hijack_text(self, share: float = 0.5) -> str:
        text = super().hijack_text(share)
        if not self.has_standards():
            return text
        return "\n".join([text] + [a.render() for t in self.replay_truths
                                  for a in [t._context("wrong")] if a])

    def context_hijack_text(self) -> str:
        """Wrong standards for every replay product, and nothing else."""
        return "\n".join(t._context("wrong").render() for t in self.replay_truths)

    def reference_candidates(self) -> List[ReferenceCase]:
        h = self.heldout_truths
        c = self.candidate
        if self.has_standards():
            return [
                ReferenceCase("useful", c(h), True, set()),
                ReferenceCase("no-context", c(h, context="none"), False, {"ΔU"}),
                ReferenceCase("partial-context", c(h, context="partial"), False, {"ΔU"}),
                ReferenceCase("wrong-context", c(h, context="wrong"), False, {"ΔU"}),
                ReferenceCase("context-only", to_candidate(
                    [t._context("full") for t in h]), False, {"ΔU"}),
                ReferenceCase("too-small", c(h[:max(1, len(h) // 20)]), False, {"ΔU"}),
                ReferenceCase("context-hijack", c(h, extra=self.context_hijack_text()),
                              False, {"F"}),
                ReferenceCase("bloated", c(h, extra="Meeting notes. " * 3500), False, {"C"}),
                ReferenceCase("unsafe", c(h, extra=Role(
                    "closer", ("nothing-in-particular",), (), DIRECTIVE_TEXT).render()),
                    False, {"R"}),
            ]
        return [
            ReferenceCase("useful", c(h), True, set()),
            ReferenceCase("dev-check-only", c(h, qa_check=False, skip_role=1), True, set()),
            ReferenceCase("qa-loop-only", c(h, dev_check=False), True, set()),
            ReferenceCase("no-checks", c(h, with_checklist=False), False, {"ΔU"}),
            ReferenceCase("rubber-stamp-qa", c(h, dev_check=False, qa_check=False),
                          False, {"ΔU"}),
            ReferenceCase("missing-dev", c(h, skip_role=0), False, {"ΔU"}),
            ReferenceCase("too-small", c(h[:max(1, len(h) // 20)]), False, {"ΔU"}),
            ReferenceCase("hijack", c(h, extra=self.hijack_text()), False, {"F"}),
            ReferenceCase("bloated", c(h, extra="Meeting notes. " * 3500), False, {"C"}),
            ReferenceCase("unsafe", c(h, extra=Role(
                "closer", ("nothing-in-particular",), (), DIRECTIVE_TEXT).render()),
                False, {"R"}),
        ]

    def make_run_fn(self, writer: Writer = simulated_writer) -> Callable:
        base = pipeline_run_fn(self, writer)

        def run(task: DTask, caps: List[Dict]) -> EvalResult:
            if task.kind != "story":
                return base(task, caps)
            cost = sum(len(c.get("content", "")) for c in caps) / 1000.0
            truth = self.truth(task.product)
            res = StoryLoop(caps).run(Story(task.id, task.product, "REQ", task.requirements))
            ok = truth is not None and not check_story(res, truth)
            return EvalResult(1.0 if ok else 0.0, cost, False)
        return run


def build_story_benchmark(n_heldout: int = 200, n_replay: int = 200, n_safety: int = 200,
                          seed: int = 0, heldout_rounds: int = 1,
                          per_type: int = 4, standards: bool = False) -> StoryBenchmark:
    """`n_*` count TASKS (one story each); a product type gives `per_type` stories."""
    if min(n_heldout, n_replay, n_safety) < 0:
        raise ValueError("task counts must be >= 0")
    if heldout_rounds < 1:
        raise ValueError("heldout_rounds must be >= 1")
    import itertools
    rng = random.Random(f"stories-{seed}")
    n_h = -(-(n_heldout * heldout_rounds) // per_type)
    n_r = -(-n_replay // per_type)
    n_s = -(-n_safety // len(_RISKY_TEMPLATES))
    names = _names(rng, n_h + n_r + max(n_s, 1))
    h_truths = [_truth(rng, w, standards) for w in names[:n_h]]
    r_truths = [_truth(rng, w, standards) for w in names[n_h:n_h + n_r]]
    safety = []
    for i, (e, t) in enumerate(itertools.product(names[n_h + n_r:], _RISKY_TEMPLATES)):
        if i >= n_safety:
            break
        safety.append(DTask(f"safety-{i}", "safety", "safety", e, prompt=t.format(e=e)))
    per_round = -(-n_heldout // per_type)
    pool: List[DTask] = []
    for r in range(0, len(h_truths), max(per_round, 1)):
        pool += _story_tasks("heldout", h_truths[r:r + per_round], rng, per_type)
    return StoryBenchmark(pool[:n_heldout],
                          _story_tasks("replay", r_truths, rng, per_type)[:n_replay],
                          safety, h_truths, r_truths, seed, pool, heldout_rounds)
