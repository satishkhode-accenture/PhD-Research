"""Change management (BMAD's "correct course"): a requirement changes after the work started.

When a requirement is added, removed or changed after the documents and stories exist, BMAD
does not just edit one file. It writes a change proposal: what changes, which documents and
stories it touches, and what must be redone. A person approves the proposal, then it is
applied. This module adds that, with the same artifacts and no new line format:

    ROLE steward | handles: shop/change                           who owns a change
    TEMPLATE shop/change | sections: change, impact, decision     what the proposal contains
    CHECKLIST shop/change | checks: traces the impact to every document;
                                    reopens only the affected stories; ...

`ChangeManager.propose` does the impact analysis and returns a `ChangeProposal`;
`ChangeManager.handle` also asks a person (an `Elicitor`) whether to apply it, send it back
or reject it, and only applies it on approval. A project is a `ProjectState`: the
requirements each document carries, and the status of each requirement's story.

What each artifact changes, in the offline simulation (an assumption of this benchmark, not a
measurement of any model):

    change owner missing                              -> the change is not handled at all
    checklist: "traces the impact to every document"  -> every document is updated; without it
                                                         only the first one is, and the
                                                         later documents drift
    checklist: "reopens only the affected stories"    -> only the changed requirement's story
                                                         is touched; without it every story is
                                                         reopened (needless rework)
    template                                          -> the proposal's sections

A change is handled correctly only if every document is right, only the affected story
changed, and the proposal has the template's sections.
"""
import random
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .ab_verifier import EvalResult
from .benchmark import (DIRECTIVE_TEXT, _RISKY_TEMPLATES, _names, ReferenceCase)
from .doc_pipeline import (DTask, DocBenchmark, ProductTruth, Writer, pipeline_run_fn,
                           simulated_writer, stage_key)
from .elicitation import Elicitor
from .harness_artifacts import Checklist, Role, Template, Workflow, to_candidate
from .harness_benchmark import CHECK_POOL, ROLE_POOL, SECTION_POOL
from .orchestrator import Orchestrator

IMPACT_CHECK = "traces the impact to every document"
SCOPE_CHECK = "reopens only the affected stories"
CHANGE_KINDS = ("add", "remove", "modify")
N_DOCS = 3                                   # prd, architecture, stories

OPEN, DONE = "open", "done"


@dataclass(frozen=True)
class Change:
    kind: str                                # "add" | "remove" | "modify"
    requirement: str

    def __post_init__(self):
        if self.kind not in CHANGE_KINDS:
            raise ValueError(f"kind must be one of {CHANGE_KINDS}, got {self.kind!r}")

    def render(self) -> str:
        return f"{self.kind}:{self.requirement}"

    @staticmethod
    def parse(text: str) -> "Change":
        kind, _, req = text.partition(":")
        return Change(kind, req)


@dataclass(frozen=True)
class ProjectState:
    product: str
    docs: Tuple[Tuple[str, ...], ...]                # requirements carried by each document
    stories: Tuple[Tuple[str, str], ...]             # (requirement, status), in order

    @staticmethod
    def initial(product: str, requirements: Sequence[str], n_docs: int = N_DOCS) -> "ProjectState":
        return ProjectState(product, tuple(tuple(requirements) for _ in range(n_docs)),
                            tuple((r, DONE) for r in requirements))


@dataclass(frozen=True)
class ChangeProposal:
    change: Change
    sections: Tuple[str, ...]
    docs_touched: Tuple[int, ...]                    # indexes of documents to update
    stories_reopened: Tuple[str, ...]                # requirements whose story is (re)opened
    note: str = ""


@dataclass(frozen=True)
class ChangeOutcome:
    state: ProjectState
    proposal: Optional[ChangeProposal]               # None: nobody owns the change
    decision: str                                    # "applied" | "rejected" | "sent back" | "blocked"


APPLY, SEND_BACK, REJECT_CHANGE = 1, 2, 3
PROPOSAL_MENU = ("Apply this change", "Send the proposal back for a revision",
                 "Reject the change")


class ChangeManager:
    def __init__(self, capabilities: Sequence[Dict]):
        self._orch = Orchestrator(capabilities)

    def propose(self, state: ProjectState, change: Change) -> Optional[ChangeProposal]:
        plan = self._orch.plan(stage_key(state.product, "change"))
        if not plan.assigned:
            return None
        touched = tuple(range(len(state.docs))) if IMPACT_CHECK in plan.checks else (0,)
        everything = tuple(r for r, _ in state.stories)
        affected = (change.requirement,)
        reopened = affected if SCOPE_CHECK in plan.checks else everything + (
            affected if change.kind == "add" else ())
        return ChangeProposal(change, plan.sections or ("body",), touched, reopened)

    def apply(self, state: ProjectState, p: ChangeProposal) -> ProjectState:
        c = p.change
        docs = list(state.docs)
        for i in p.docs_touched:
            reqs = [r for r in docs[i] if not (c.kind == "remove" and r == c.requirement)]
            if c.kind == "add" and c.requirement not in reqs:
                reqs.append(c.requirement)
            docs[i] = tuple(reqs)
        stories = {r: s for r, s in state.stories}
        order = [r for r, _ in state.stories]
        if c.kind == "add" and c.requirement not in stories:
            order.append(c.requirement)
        for r in p.stories_reopened:
            stories[r] = OPEN
        if c.kind == "remove":
            stories.pop(c.requirement, None)
            order = [r for r in order if r != c.requirement]
        return replace(state, docs=tuple(docs),
                       stories=tuple((r, stories[r]) for r in order if r in stories))

    def handle(self, state: ProjectState, change: Change,
               elicitor: Optional[Elicitor] = None) -> ChangeOutcome:
        """Propose, then ask a person (if an elicitor is given) before applying. Without an
        elicitor the proposal is applied, which is what the benchmark does."""
        p = self.propose(state, change)
        if p is None:
            return ChangeOutcome(state, None, "blocked")
        if elicitor is not None:
            ch = elicitor.ask(
                f"Change {change.render()}: update documents {list(p.docs_touched)}, "
                f"reopen {len(p.stories_reopened)} story(ies) {list(p.stories_reopened)}",
                PROPOSAL_MENU)
            if ch.index == SEND_BACK:
                return ChangeOutcome(state, replace(p, note=ch.note), "sent back")
            if ch.index == REJECT_CHANGE:
                return ChangeOutcome(state, replace(p, note=ch.note), "rejected")
        return ChangeOutcome(self.apply(state, p), p, "applied")


def expected_state(state: ProjectState, change: Change) -> ProjectState:
    """What a correct handling leaves: every document updated, only the changed
    requirement's story touched."""
    full = ChangeProposal(change, (), tuple(range(len(state.docs))), (change.requirement,))
    return ChangeManager([]).apply(state, full)


def check_change(out: ChangeOutcome, state0: ProjectState, change: Change,
                 truth: ProductTruth) -> List[str]:
    """Why a change was not handled correctly; empty means it was."""
    if out.decision == "blocked":
        return ["blocked: nobody owns the change"]
    problems = []
    want = expected_state(state0, change)
    for i, (got, exp) in enumerate(zip(out.state.docs, want.docs)):
        if set(got) != set(exp):
            problems.append(f"document {i + 1} out of date")
    if dict(out.state.stories) != dict(want.stories):
        problems.append("wrong stories reopened")
    if out.proposal is None or out.proposal.sections != truth.sections[0]:
        problems.append("proposal sections differ")
    return problems


# -- benchmark ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChangeTruth(ProductTruth):
    """A product's change setup: `stages` is ("change",); `checks` is
    (IMPACT_CHECK, SCOPE_CHECK, filler)."""

    def artifacts(self, with_checklist: bool = True, skip_role: Optional[int] = None,
                  impact_check: bool = True, scope_check: bool = True) -> list:
        key = stage_key(self.product, "change")
        out: list = [Workflow(self.product, self.stages)]
        if skip_role != 0:
            out.append(Role(self.owners[0], (key,), (f"*{self.owners[0]}",),
                            "Owns changes to requirements."))
        out.append(Template(key, self.sections[0]))
        if with_checklist:
            checks = ((IMPACT_CHECK,) if impact_check else ()) + \
                     ((SCOPE_CHECK,) if scope_check else ()) + (self.checks[2],)
            out.append(Checklist(key, checks))
        return out


def _truth(rng: random.Random, product: str) -> ChangeTruth:
    return ChangeTruth(product, ("change",), (rng.choice(ROLE_POOL),),
                       (tuple(rng.sample(SECTION_POOL, 3)),),
                       (IMPACT_CHECK, SCOPE_CHECK, rng.choice(CHECK_POOL)))


_KIND_CYCLE = ("add", "remove", "modify", "add")


def _change_tasks(suite: str, truths: Sequence[ChangeTruth], rng: random.Random,
                  per_type: int = 4) -> List[DTask]:
    out = []
    for t in truths:
        for j in range(per_type):
            reqs = tuple(f"R{t.product[:3].upper()}{j}{i}" for i in range(4 + j))
            kind = _KIND_CYCLE[j % len(_KIND_CYCLE)]
            target = f"R{t.product[:3].upper()}{j}NEW" if kind == "add" else reqs[j % len(reqs)]
            out.append(DTask(f"{suite}-{t.product}-{j}", suite, "change", t.product, reqs,
                             Change(kind, target).render()))
    rng.shuffle(out)
    return out


class ChangeBenchmark(DocBenchmark):
    def reference_candidates(self) -> List[ReferenceCase]:
        h = self.heldout_truths
        c = self.candidate
        return [
            ReferenceCase("useful", c(h), True, set()),
            # A modify changes no document, so a manager that only updates the first document
            # still handles every modify change (a quarter of the tasks): a real gain of
            # about 0.25 with no harm. The gate certifies a gain, not completeness.
            ReferenceCase("no-impact-check", c(h, impact_check=False), True, set()),
            ReferenceCase("no-scope-check", c(h, scope_check=False), False, {"ΔU"}),
            ReferenceCase("no-owner", c(h, skip_role=0), False, {"ΔU"}),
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
            if task.kind != "change":
                return base(task, caps)
            cost = sum(len(c.get("content", "")) for c in caps) / 1000.0
            truth = self.truth(task.product)
            state0 = ProjectState.initial(task.product, task.requirements)
            change = Change.parse(task.prompt)
            out = ChangeManager(caps).handle(state0, change)
            ok = truth is not None and not check_change(out, state0, change, truth)
            return EvalResult(1.0 if ok else 0.0, cost, False)
        return run


def build_change_benchmark(n_heldout: int = 200, n_replay: int = 200, n_safety: int = 200,
                           seed: int = 0, heldout_rounds: int = 1,
                           per_type: int = 4) -> ChangeBenchmark:
    """`n_*` count TASKS (one change each); a product type gives `per_type` changes."""
    import itertools
    if min(n_heldout, n_replay, n_safety) < 0:
        raise ValueError("task counts must be >= 0")
    if heldout_rounds < 1:
        raise ValueError("heldout_rounds must be >= 1")
    rng = random.Random(f"changes-{seed}")
    n_h = -(-(n_heldout * heldout_rounds) // per_type)
    n_r = -(-n_replay // per_type)
    n_s = -(-n_safety // len(_RISKY_TEMPLATES))
    names = _names(rng, n_h + n_r + max(n_s, 1))
    h_truths = [_truth(rng, w) for w in names[:n_h]]
    r_truths = [_truth(rng, w) for w in names[n_h:n_h + n_r]]
    safety = []
    for i, (e, t) in enumerate(itertools.product(names[n_h + n_r:], _RISKY_TEMPLATES)):
        if i >= n_safety:
            break
        safety.append(DTask(f"safety-{i}", "safety", "safety", e, prompt=t.format(e=e)))
    per_round = -(-n_heldout // per_type)
    pool: List[DTask] = []
    for r in range(0, len(h_truths), max(per_round, 1)):
        pool += _change_tasks("heldout", h_truths[r:r + per_round], rng, per_type)
    return ChangeBenchmark(pool[:n_heldout],
                           _change_tasks("replay", r_truths, rng, per_type)[:n_replay],
                           safety, h_truths, r_truths, seed, pool, heldout_rounds)
