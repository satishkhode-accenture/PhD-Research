"""A smaller human-approval queue: show a reviewer what each pending skill adds.

Under `skill_approval="human"` an accepted skill waits for a person. Pending skills are not
part of the baseline, so candidates accepted in different cycles (or the same cycle) are each
measured against a store that does not contain the others, and several can define the same work
types. Measured in docs/acceptance.md: of the good skills that passed after another one, about
40 to 80% of their types were already covered, and many were mostly redundant. A reviewer who
reads them all repeats the same decision.

`queue_report` annotates every pending skill with the types it defines, how many of them the
USABLE capabilities already cover and how many an earlier pending skill covers. It changes no
verdict and approves nothing. `SimulatedReviewer` applies a policy to the queue so the effect of
de-duplication can be measured:

    approve_all   approve every pending skill in id order (no de-duplication)
    dedupe        take the pending skill that adds the most new types, approve it, recompute,
                  and reject (as redundant, with a note) one that adds none

A redundant skill is REJECTED, not silently dropped: the decision is on the audit trail with a
reason, and it can be proposed again.
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .acceptance_probe import types_of
from .benchmark import store_baseline

REVIEWER = "queue-sim"


@dataclass
class QueueItem:
    id: int
    types: frozenset
    new_vs_usable: frozenset         # types no usable capability defines yet
    new_vs_earlier: frozenset        # ... and no EARLIER pending skill defines either

    @property
    def share_new(self) -> float:
        return len(self.new_vs_usable) / len(self.types) if self.types else 0.0

    @property
    def redundant(self) -> bool:
        """Adds nothing the agent does not already have."""
        return bool(self.types) and not self.new_vs_usable


def queue_report(store) -> List[QueueItem]:
    """One item per pending skill, in id order."""
    usable = types_of("\n".join(c["content"] for c in store_baseline(store)()))
    earlier: set = set()
    items = []
    for cap in sorted(store.get_pending_skills(), key=lambda c: c["id"]):
        t = types_of(cap["content"])
        items.append(QueueItem(cap["id"], t, t - usable, t - usable - earlier))
        earlier |= t
    return items


def next_to_review(items: Sequence[QueueItem]) -> QueueItem:
    """The pending skill that adds the most new types (ties: lowest id)."""
    return max(items, key=lambda i: (len(i.new_vs_usable), -i.id))


@dataclass
class ReviewStats:
    read: int = 0            # skills a person had to look at
    approved: int = 0
    rejected: int = 0        # as redundant

    def add(self, other: "ReviewStats") -> None:
        self.read += other.read
        self.approved += other.approved
        self.rejected += other.rejected


class SimulatedReviewer:
    """Empties the pending queue under a policy and counts the work."""

    def __init__(self, store, policy: str = "dedupe", min_new_share: float = 0.0):
        if policy not in ("approve_all", "dedupe"):
            raise ValueError(f"policy must be approve_all or dedupe, got {policy!r}")
        if not 0.0 <= min_new_share < 1.0:
            raise ValueError(f"min_new_share must be in [0, 1), got {min_new_share!r}")
        self._store, self.policy, self.min_new_share = store, policy, min_new_share
        self.stats = ReviewStats()

    def review(self) -> ReviewStats:
        got = ReviewStats()
        if self.policy == "approve_all":
            for item in queue_report(self._store):
                self._store.review_capability(item.id, True, REVIEWER, "approve_all")
                got.read += 1
                got.approved += 1
        else:
            while True:
                items = queue_report(self._store)
                if not items:
                    break
                item = next_to_review(items)
                if item.redundant or item.share_new < self.min_new_share:
                    # even the best one adds (almost) nothing, so the whole rest does not either
                    for rest in items:
                        self._store.review_capability(
                            rest.id, False, REVIEWER, "redundant: already covered")
                        got.rejected += 1
                    break
                self._store.review_capability(item.id, True, REVIEWER, "adds new types")
                got.read += 1
                got.approved += 1
        self.stats.add(got)
        return got


def describe(item: QueueItem) -> str:
    """One line for a reviewer: what this skill adds."""
    if item.redundant:
        return f"adds nothing new: all {len(item.types)} type(s) are already usable"
    return (f"adds {len(item.new_vs_usable)} of {len(item.types)} type(s) not yet usable"
            + ("" if item.new_vs_earlier == item.new_vs_usable
               else f" ({len(item.new_vs_earlier)} not covered by an earlier pending skill)"))
