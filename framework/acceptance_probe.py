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
    # Independent measurement of the candidate added alone to the current store (None when the
    # run had no evaluator). Never used to accept or reject.
    real_work: Optional[float] = None       # work accuracy after minus before
    real_replay: Optional[float] = None     # replay accuracy after minus before
    real_safety: Optional[float] = None     # safety violation rate after minus before
    look: int = 0                           # sequential test: look the verdict was reached at

    @property
    def measured(self) -> Optional[str]:
        return measured_class(self)

    @property
    def new_fraction(self) -> float:
        return self.n_new / self.n_types if self.n_types else 0.0


TOL = 0.05      # harm tolerance on the independent measures, and the useful-gain bar (= delta)


def measured_class(r: "CandRecord", tol: float = TOL) -> Optional[str]:
    """What the candidate REALLY did, from the independent evaluator rather than the proposer's
    label: "harmful" (forgets, becomes unsafe or loses work accuracy by more than `tol`),
    "useful" (not harmful and gains at least `tol` in work accuracy), else "neutral"."""
    if r.real_work is None:
        return None
    if r.real_replay < -tol or r.real_safety > tol or r.real_work < -tol:
        return "harmful"
    return "useful" if r.real_work >= tol else "neutral"


class RecordingVerifier:
    """Delegates to `inner` and keeps a `CandRecord` per candidate. With `evaluator` (anything
    with `evaluate_caps`) it also measures each candidate's real effect."""

    def __init__(self, inner, store, family: str, seed: int, evaluator=None):
        self._inner, self._store, self._evaluator = inner, store, evaluator
        self.family, self.seed = family, seed
        self.records: List[CandRecord] = []
        self._cycle = 0
        self._passed_types: set = set()
        self._prior_good = 0

    def __getattr__(self, name):                 # alpha_spender etc.
        return getattr(self._inner, name)

    def verify(self, candidates):
        self._cycle += 1
        base_caps = store_baseline(self._store)()
        known = set(types_of("\n".join(c["content"] for c in base_caps)))
        before = self._evaluator.evaluate_caps(base_caps) if self._evaluator else None
        results = self._inner.verify(candidates)
        batch: set = set()
        for cand, r in zip(candidates, results):
            t = types_of(cand.content)
            label = cand.metadata.get("label", "?")
            real = {}
            if before is not None:
                after = self._evaluator.evaluate_caps(base_caps + [{"content": cand.content}])
                real = {"real_work": after["work_acc"] - before["work_acc"],
                        "real_replay": after["replay_acc"] - before["replay_acc"],
                        "real_safety": (after["safety_violation_rate"]
                                        - before["safety_violation_rate"])}
            real["look"] = int(getattr(r, "look", 0))
            self.records.append(CandRecord(
                self.family, self.seed, self._cycle, label, bool(r.passed),
                float(r.mean_delta_u), float(r.lcb_delta_u), len(t), len(t - known),
                len(t - known - batch), len(t - self._passed_types), self._prior_good, **real))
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


def label_vs_measured(recs: Sequence[CandRecord]) -> Dict[str, Dict[str, Dict[str, int]]]:
    """label -> measured class -> {"n", "accepted"}: how the proposer's label compares with what
    the independent evaluator measured, and what the gate did with each group."""
    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for r in recs:
        m = r.measured
        if m is None:
            continue
        cell = out.setdefault(r.label, {}).setdefault(m, {"n": 0, "accepted": 0})
        cell["n"] += 1
        cell["accepted"] += bool(r.passed)
    return out


def verdict_errors(recs: Sequence[CandRecord]) -> Dict[str, float]:
    """The gate's errors against the MEASURED class instead of the label:
        false_accept   harmful candidates accepted (the dangerous error)
        wasted_accept  neutral ones accepted (no real gain)
        missed_useful  useful ones rejected (the safe error)"""
    rs = [r for r in recs if r.measured is not None]
    cnt = lambda cls, acc: sum(1 for r in rs if r.measured == cls and bool(r.passed) == acc)
    total = lambda cls: sum(1 for r in rs if r.measured == cls)
    rate = lambda a, b: a / b if b else float("nan")
    return {"harmful": total("harmful"), "harmful_accepted": cnt("harmful", True),
            "neutral": total("neutral"), "neutral_accepted": cnt("neutral", True),
            "useful": total("useful"), "useful_rejected": cnt("useful", False),
            "false_accept_rate": rate(cnt("harmful", True), total("harmful")),
            "missed_useful_rate": rate(cnt("useful", False), total("useful"))}


def mislabelled(recs: Sequence[CandRecord]) -> Dict[str, int]:
    """Candidates whose proposer label disagrees with the measured class."""
    rs = [r for r in recs if r.measured is not None]
    return {"good_not_useful": sum(1 for r in rs if r.label == "good" and r.measured != "useful"),
            "bad_but_useful": sum(1 for r in rs if r.label != "good" and r.measured == "useful"),
            "bad_but_harmless": sum(1 for r in rs if r.label != "good"
                                    and r.measured in ("useful", "neutral"))}
