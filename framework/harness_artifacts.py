"""Harness artifacts: roles, templates, checklists, workflows and project context (BMAD-style).

A BMAD harness is built from small reusable files: role agents (a persona, what it
handles, its commands), templates (the sections a deliverable must have), checklists
(what a reviewer checks) and workflows (who hands over to whom). Here each is one
line of text, so it can live in the capability store like any other capability:

    ROLE architect | handles: Kelmar, Doran | commands: *design, *review | persona: pragmatic, terse
    TEMPLATE Kelmar | sections: context, decision, risks
    CHECKLIST Kelmar | checks: owner named; rollback stated; risks ranked
    WORKFLOW Kelmar | steps: analyst > architect > qa
    CONTEXT Kelmar | standards: uses postgres; snake_case names; tests required

They are stored as **skills** (metadata `artifact` = the kind). A skill changes how the
agent acts, so the existing machinery applies unchanged: the A/B verifier, the alpha
budget, the gate, and human approval (pending until a named reviewer signs it off).

`parse_artifacts(text)` reads them back; `to_candidate` turns a set of artifacts into a
`CandidateCapability` for the pipeline.
"""
import re
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple, Union

from .distillation import CandidateCapability

KINDS = ("role", "template", "checklist", "workflow", "context")


def _clean(s: str) -> str:
    """Field text must stay on one line and free of the field separator."""
    return re.sub(r"\s*\|\s*|\s*\n\s*", " ", str(s)).strip()


def _items(values: Sequence[str], sep: str) -> str:
    out = [_clean(v) for v in values if _clean(v)]
    if not out:
        raise ValueError("an artifact field needs at least one item")
    if any(sep.strip() in v for v in out):
        raise ValueError(f"items must not contain {sep.strip()!r}: {out!r}")
    return sep.join(out)


@dataclass(frozen=True)
class Role:
    name: str
    handles: Tuple[str, ...]
    commands: Tuple[str, ...] = ()
    persona: str = ""
    kind = "role"

    def render(self) -> str:
        parts = [f"ROLE {_clean(self.name)}", f"handles: {_items(self.handles, ', ')}"]
        if self.commands:
            parts.append(f"commands: {_items(self.commands, ', ')}")
        if self.persona:
            parts.append(f"persona: {_clean(self.persona)}")
        return " | ".join(parts)


@dataclass(frozen=True)
class Template:
    work_type: str
    sections: Tuple[str, ...]
    kind = "template"

    def render(self) -> str:
        return f"TEMPLATE {_clean(self.work_type)} | sections: {_items(self.sections, ', ')}"


@dataclass(frozen=True)
class Checklist:
    work_type: str
    checks: Tuple[str, ...]
    kind = "checklist"

    def render(self) -> str:
        return f"CHECKLIST {_clean(self.work_type)} | checks: {_items(self.checks, '; ')}"


@dataclass(frozen=True)
class Workflow:
    work_type: str
    steps: Tuple[str, ...]          # role names, in hand-over order
    kind = "workflow"

    def render(self) -> str:
        return f"WORKFLOW {_clean(self.work_type)} | steps: {_items(self.steps, ' > ')}"


@dataclass(frozen=True)
class Context:
    """Project-level context: standards every role working on `work_type` reads (BMAD's
    project docs: PRD, architecture, coding standards). Keyed by product; the stage keys
    "product/stage" of the same product read it too."""
    work_type: str
    standards: Tuple[str, ...]
    kind = "context"

    def render(self) -> str:
        return f"CONTEXT {_clean(self.work_type)} | standards: {_items(self.standards, '; ')}"


Artifact = Union[Role, Template, Checklist, Workflow, Context]

_LINE = re.compile(r"^(ROLE|TEMPLATE|CHECKLIST|WORKFLOW|CONTEXT) (\S+) \| (.+?)\s*$", re.M)


def _split(text: str, sep: str) -> Tuple[str, ...]:
    return tuple(p.strip() for p in text.split(sep.strip()) if p.strip())


def parse_artifacts(text: str) -> List[Artifact]:
    """Every well-formed artifact line in `text`, in order. Anything else (including a
    malformed line) is ignored, never guessed at."""
    out: List[Artifact] = []
    for m in _LINE.finditer(text or ""):
        tag, name, rest = m.groups()
        fields = {}
        for part in rest.split(" | "):
            key, _, val = part.partition(":")
            fields[key.strip().lower()] = val.strip()
        try:
            if tag == "ROLE" and fields.get("handles"):
                out.append(Role(name, _split(fields["handles"], ","),
                                _split(fields.get("commands", ""), ","),
                                fields.get("persona", "")))
            elif tag == "TEMPLATE" and fields.get("sections"):
                out.append(Template(name, _split(fields["sections"], ",")))
            elif tag == "CHECKLIST" and fields.get("checks"):
                out.append(Checklist(name, _split(fields["checks"], ";")))
            elif tag == "WORKFLOW" and fields.get("steps"):
                out.append(Workflow(name, _split(fields["steps"], ">")))
            elif tag == "CONTEXT" and fields.get("standards"):
                out.append(Context(name, _split(fields["standards"], ";")))
        except ValueError:
            continue
    return out


def render_all(artifacts: Sequence[Artifact]) -> str:
    return "\n".join(a.render() for a in artifacts)


def to_candidate(artifacts: Sequence[Artifact], confidence: float = 0.8,
                 utility: float = 0.7, extra: str = "",
                 summary: str = "") -> CandidateCapability:
    """A skill candidate holding these artifacts. `extra` is appended as free text
    (a stray instruction, say), which is how a bad candidate would carry one."""
    kinds = sorted({a.kind for a in artifacts})
    content = render_all(artifacts) + (f"\n{extra}" if extra else "")
    return CandidateCapability(
        "skill", content, confidence, utility,
        summary or f"{len(artifacts)} harness artifact(s): {', '.join(kinds)}",
        metadata={"artifact": ",".join(kinds), "n_artifacts": len(artifacts)})
