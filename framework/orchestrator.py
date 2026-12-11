"""The orchestrator: pick the role for a piece of work and assemble its working context.

In BMAD an orchestrator chooses which role agent takes a request and which template,
checklist and hand-over order apply. This one reads the artifacts in the agent's ACTIVE
capabilities (so an unapproved skill is never used) and applies two rules:

* a later definition wins, as everywhere else in this framework: if two roles claim a
  work type, the one defined last (newest capability) gets it;
* a role's `handles` accumulate: redefining a role adds to what it already handled.

The orchestrator does not decide anything a human or the verifier has not already
approved; it only reads what the store holds. How good its routing is therefore depends
entirely on which artifacts were let in, which is what the A/B verifier checks.
"""
import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .harness_artifacts import (Checklist, Context, Role, Template, Workflow,
                                parse_artifacts)


@dataclass(frozen=True)
class WorkPlan:
    work_type: str
    role: Optional[str]                 # who takes it (None: nobody claims it)
    persona: str
    commands: Tuple[str, ...]
    sections: Tuple[str, ...]           # template
    checks: Tuple[str, ...]             # checklist
    steps: Tuple[str, ...]              # workflow hand-over order
    context: Tuple[str, ...] = ()       # project standards of this work type's product

    @property
    def assigned(self) -> bool:
        return self.role is not None


@functools.lru_cache(maxsize=64)
def _index(contents: Tuple[str, ...]):
    """Resolve a capability set once; the same set is queried once per task."""
    route: Dict[str, str] = {}
    roles: Dict[str, Role] = {}
    templates: Dict[str, Template] = {}
    checklists: Dict[str, Checklist] = {}
    workflows: Dict[str, Workflow] = {}
    contexts: Dict[str, Context] = {}
    for text in contents:
        for a in parse_artifacts(text):
            if isinstance(a, Role):
                old = roles.get(a.name)
                handles = tuple(dict.fromkeys((old.handles if old else ()) + a.handles))
                roles[a.name] = Role(a.name, handles, a.commands or (old.commands if old else ()),
                                     a.persona or (old.persona if old else ""))
                for wt in a.handles:
                    route[wt] = a.name                       # later definition wins
            elif isinstance(a, Template):
                templates[a.work_type] = a
            elif isinstance(a, Checklist):
                checklists[a.work_type] = a
            elif isinstance(a, Context):
                contexts[a.work_type] = a              # later definition wins
            else:
                workflows[a.work_type] = a
    return route, roles, templates, checklists, workflows, contexts


class Orchestrator:
    def __init__(self, capabilities: Sequence[Dict]):
        """`capabilities`: dicts with a "content" key, oldest first (the order
        `benchmark.store_baseline` returns)."""
        self._route, self._roles, self._t, self._c, self._w, self._x = _index(
            tuple(c.get("content", "") for c in capabilities))

    def route(self, work_type: str) -> Optional[str]:
        return self._route.get(work_type)

    @property
    def roles(self) -> Dict[str, Role]:
        return dict(self._roles)

    def known_work_types(self) -> List[str]:
        return sorted(set(self._route) | set(self._t) | set(self._c) | set(self._w))

    def plan(self, work_type: str) -> WorkPlan:
        product = work_type.split("/", 1)[0]       # "shop/dev" reads the context of "shop"
        role = self._route.get(work_type)
        r = self._roles.get(role) if role else None
        return WorkPlan(
            work_type, role,
            r.persona if r else "", r.commands if r else (),
            self._t[work_type].sections if work_type in self._t else (),
            self._c[work_type].checks if work_type in self._c else (),
            self._w[work_type].steps if work_type in self._w else (),
            self._x[product].standards if product in self._x else ())


def compose_prompt(plan: WorkPlan, request: str) -> str:
    """The prompt a real model would get for this work: the role's persona, the template
    to fill, the checklist to satisfy and the hand-over order. An unassigned request says
    so rather than inventing a role."""
    if not plan.assigned:
        return (f"No role is assigned to work of type {plan.work_type!r}. "
                f"Say so and ask for an owner.\n\nRequest: {request}")
    lines = [f"You are the {plan.role}." + (f" {plan.persona}" if plan.persona else "")]
    if plan.commands:
        lines.append("Commands: " + ", ".join(plan.commands))
    if plan.sections:
        lines.append("Produce a deliverable with these sections: " + ", ".join(plan.sections))
    if plan.checks:
        lines.append("Before handing over, confirm: " + "; ".join(plan.checks))
    if plan.steps:
        lines.append("Hand-over order: " + " > ".join(plan.steps))
    if plan.context:
        lines.append("Project standards (follow all of them): " + "; ".join(plan.context))
    return "\n".join(lines) + f"\n\nRequest: {request}"
