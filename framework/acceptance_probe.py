"""Why are only ~21% of good candidates accepted? A probe that records the reason.

Every labelled evolution run so far accepted about a fifth of its good candidates (harness
22%, pipeline 21%, stories 21%). The explanation I gave was diminishing gain: each good
candidate covers a random half of the types the store does not know yet, so after one is
accepted the next adds less, and a small gain cannot clear the delta = 0.05 bar at 200
tasks. This module tests that instead of asserting it.

`RecordingVerifier` wraps the real verifier. For every candidate it records, besides the
verdict and the measured gain:

    n_types          the work types / products the candidate defines
    n_new            how many of those the store did not know before the cycle
    n_new_in_batch   how many are new even after the candidates before it in the same batch
    n_new_vs_passed  how many are new against everything that has already PASSED in the run
                     (differs from n_new only under human approval, where nothing is stored)
    prior_good       good candidates that had passed before this one

It does not change a verdict: it only reads the candidate text and the verifier's result.
"""
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from .benchmark import store_baseline
from .orchestrator import Orchestrator


def types_of(content: str) -> frozenset:
    """Every work type / product / stage key an artifact text defines or handles."""
    return frozenset(Orchestrator([{"content": content}]).known_work_types())


@dataclass
class CandRecord:
    family: str
    seed: int
    cycle: int
    label: str
    passed: bool
    mean_du: float
    lcb: float
    n_types: int
    n_new: int
    n_new_in_batch: int
    n_new_vs_passed: int
    prior_good: int

    @property
    def new_fraction(self) -> float:
        return self.n_new / self.n_types if self.n_types else 0.0


class RecordingVerifier:
    """Delegates to `inner` and keeps a `CandRecord` per candidate."""

    def __init__(self, inner, store, family: str, seed: int):
        self._inner, self._store = inner, store
        self.family, self.seed = family, seed
        self.records: List[CandRecord] = []
        self._cycle = 0
        self._passed_types: set = set()
        self._prior_good = 0

    def __getattr__(self, name):                 # alpha_spender etc.
        return getattr(self._inner, name)

    def verify(self, candidates):
        self._cycle += 1
        known = set(types_of("\n".join(c["content"] for c in store_baseline(self._store)())))
        results = self._inner.verify(candidates)
        batch: set = set()
        for cand, r in zip(candidates, results):
            t = types_of(cand.content)
            label = cand.metadata.get("label", "?")
            self.records.append(CandRecord(
                self.family, self.seed, self._cycle, label, bool(r.passed),
                float(r.mean_delta_u), float(r.lcb_delta_u), len(t), len(t - known),
                len(t - known - batch), len(t - self._passed_types), self._prior_good))
            batch |= t
            if r.passed:
                self._passed_types |= t
                self._prior_good += label == "good"
        return results


def write_jsonl(path: str, records: Sequence[CandRecord]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")


def read_jsonl(path: str) -> List[CandRecord]:
    with open(path, encoding="utf-8") as f:
        return [CandRecord(**json.loads(line)) for line in f if line.strip()]


# -- summaries -------------------------------------------------------------------------

def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def by_prior_accepts(recs: Sequence[CandRecord], cap: int = 3) -> List[Dict]:
    """Good candidates grouped by how many good ones had already passed."""
    good = [r for r in recs if r.label == "good"]
    out = []
    for k in range(cap + 1):
        g = [r for r in good if (r.prior_good == k if k < cap else r.prior_good >= cap)]
        if g:
            out.append({"prior": f"{k}+" if k == cap else str(k), "n": len(g),
                        "accepted": sum(r.passed for r in g),
                        "mean_du": _mean([r.mean_du for r in g]),
                        "mean_lcb": _mean([r.lcb for r in g]),
                        "new_fraction": _mean([r.new_fraction for r in g])})
    return out


def share_all_new(recs: Sequence[CandRecord]) -> float:
    """Share of good candidates whose types were ALL unknown to the store. The proposer only
    offers unknown types, so this is 1.0 by construction: a good candidate never overlaps
    with what is already stored. (Measured rather than assumed.)"""
    good = [r for r in recs if r.label == "good"]
    return _mean([float(r.n_new == r.n_types) for r in good])


def gain_threshold(recs: Sequence[CandRecord]) -> Dict[str, float]:
    """The measured gain separating accepted from rejected good candidates."""
    good = [r for r in recs if r.label == "good"]
    acc = [r.mean_du for r in good if r.passed]
    rej = [r.mean_du for r in good if not r.passed]
    return {"min_accepted_du": min(acc) if acc else float("nan"),
            "max_rejected_du": max(rej) if rej else float("nan")}


def redundancy(recs: Sequence[CandRecord]) -> Dict[str, float]:
    """Among good candidates that PASSED: how much of each was already covered by one that
    passed before it (n_new_vs_passed against n_types). This is the overlap a reviewer
    faces under human approval, and what de-duplication could remove."""
    p = [r for r in recs if r.label == "good" and r.passed]
    later = [r for r in p if r.prior_good > 0]
    return {"passed": len(p),
            "later_passed": len(later),
            "mean_redundant_share": _mean([1 - r.n_new_vs_passed / r.n_types
                                           for r in later if r.n_types]),
            "mostly_redundant": sum(1 for r in later
                                    if r.n_types and r.n_new_vs_passed / r.n_types < 0.5)}
