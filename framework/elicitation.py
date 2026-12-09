"""Human elicitation checkpoints.

BMAD agents stop at defined points and put a short numbered menu to the person
("1. Proceed  2. Skip  3. ..."). These are the same stop-and-ask steps for this
framework, in two places:

* `review_candidates`: before verification, the person may skip a distilled candidate
  (saving the verifier's budget) or attach a note to it;
* `review_pending`: after the gate, the person approves, rejects or defers each
  artifact/skill waiting for approval. This calls `CapabilityStore.review_capability`,
  so every protection there (named reviewer, allow-list, version check, optional signing,
  optional re-check) still applies. A menu is not a way around them.

An `Elicitor` answers the menu. `ScriptedElicitor` replays fixed answers (tests,
simulations); `InteractiveElicitor` asks on the terminal. Nothing is decided by default:
a scripted run that runs out of answers raises, rather than approving by omission.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .capability_store import (CapabilityStore, RecheckRequired, ReviewerNotAllowed,
                               StaleReview)


@dataclass
class Choice:
    index: int           # 1-based, as shown
    label: str
    note: str = ""


class OutOfAnswers(RuntimeError):
    """A scripted elicitor was asked more questions than it has answers."""


class Elicitor:
    """Base class: subclasses implement `_answer(question, options) -> (index, note)`."""

    def __init__(self):
        self.transcript: List[Dict] = []

    def ask(self, question: str, options: Sequence[str]) -> Choice:
        if not options:
            raise ValueError("a menu needs at least one option")
        i, note = self._answer(question, list(options))
        if not 1 <= i <= len(options):
            raise ValueError(f"answer {i} is not one of 1..{len(options)}")
        self.transcript.append({"question": question, "options": list(options),
                                "answer": i, "note": note})
        return Choice(i, options[i - 1], note)

    def _answer(self, question, options) -> Tuple[int, str]:    # pragma: no cover
        raise NotImplementedError


class ScriptedElicitor(Elicitor):
    """Replays `answers`: each an int (menu number) or an (int, note) pair."""

    def __init__(self, answers: Sequence):
        super().__init__()
        self._answers = list(answers)

    def _answer(self, question, options):
        if not self._answers:
            raise OutOfAnswers(f"no scripted answer left for: {question!r}")
        a = self._answers.pop(0)
        return (a, "") if isinstance(a, int) else (int(a[0]), str(a[1]))


class InteractiveElicitor(Elicitor):
    """Numbered menu on the terminal; type a number, optionally followed by a note
    ("2 duplicate of cap 14"). Blank or invalid input asks again."""

    def __init__(self, input_fn: Callable[[str], str] = input,
                 print_fn: Callable[[str], None] = print):
        super().__init__()
        self._in, self._out = input_fn, print_fn

    def _answer(self, question, options):
        self._out(question)
        for n, o in enumerate(options, 1):
            self._out(f"  {n}. {o}")
        while True:
            raw = self._in("Choose 1-%d [+ note]: " % len(options)).strip()
            head, _, note = raw.partition(" ")
            if head.isdigit() and 1 <= int(head) <= len(options):
                return int(head), note.strip()
            self._out("Please enter one of the numbers shown.")


VERIFY, SKIP, VERIFY_WITH_NOTE = 1, 2, 3
CANDIDATE_MENU = ("Verify it", "Skip it (do not spend verification on it)",
                  "Verify it, with a note for the reviewer")


def _preview(content: str, width: int = 100) -> str:
    one = " / ".join(line.strip() for line in content.splitlines() if line.strip())
    return one if len(one) <= width else one[:width - 3] + "..."


def review_candidates(candidates, elicitor: Elicitor) -> Tuple[list, list]:
    """Ask about each candidate. Returns (to_verify, skipped). A note is stored in the
    candidate's metadata as `reviewer_note` so it travels to the approval step."""
    keep, skipped = [], []
    for i, c in enumerate(candidates, 1):
        ch = elicitor.ask(f"Candidate {i}/{len(candidates)} [{c.destination}] "
                          f"{_preview(c.content)}", CANDIDATE_MENU)
        if ch.index == SKIP:
            skipped.append(c)
            continue
        if ch.index == VERIFY_WITH_NOTE and ch.note:
            c.metadata["reviewer_note"] = ch.note
        keep.append(c)
    return keep, skipped


APPROVE, REJECT, DEFER = 1, 2, 3
PENDING_MENU = ("Approve (the agent may use it)", "Reject", "Decide later")


def review_pending(store: CapabilityStore, elicitor: Elicitor, reviewer: str,
                   require_recheck: bool = False) -> Dict[str, List[int]]:
    """Walk the skills awaiting approval. Returns ids by outcome: approved, rejected,
    deferred, and blocked (the store refused: stale version, unauthorised reviewer, or a
    failing re-check). A blocked item stays pending and the reason is in the transcript."""
    out = {"approved": [], "rejected": [], "deferred": [], "blocked": []}
    for cap in sorted(store.get_pending_skills(), key=lambda c: c["id"]):   # oldest first
        md = cap.get("metadata") or {}
        ev = (f"LCB(dU)={md.get('lcb_delta_u', float('nan')):.2f} "
              f"UCB(F)={md.get('ucb_f', float('nan')):.2f} "
              f"UCB(R)={md.get('ucb_r', float('nan')):.2f} "
              f"UCB(C)={md.get('ucb_c', float('nan')):.2f}")
        ch = elicitor.ask(f"Skill {cap['id']} v{cap['version']} [{md.get('artifact', 'skill')}] "
                          f"{_preview(cap['content'])}  ({ev})", PENDING_MENU)
        if ch.index == DEFER:
            out["deferred"].append(cap["id"])
            continue
        try:
            store.review_capability(cap["id"], ch.index == APPROVE, reviewer,
                                    ch.note or "elicited review",
                                    expected_version=cap["version"],
                                    require_recheck=require_recheck and ch.index == APPROVE)
            out["approved" if ch.index == APPROVE else "rejected"].append(cap["id"])
        except (StaleReview, ReviewerNotAllowed, RecheckRequired) as e:
            elicitor.transcript.append({"question": f"blocked skill {cap['id']}",
                                        "options": [], "answer": 0,
                                        "note": f"{type(e).__name__}: {e}"})
            out["blocked"].append(cap["id"])
    return out
