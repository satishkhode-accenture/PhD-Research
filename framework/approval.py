"""Re-check a pending skill before a human approves it.

The evidence stored with a skill was measured when it was proposed, against the
capabilities that existed then. By the time someone reviews it the store may have
changed. `recheck_skill` measures it again, now, against exactly what an agent
would use today (pending skills excluded) and records the result on the skill;
`approve_with_recheck` approves only if that fresh check passes, and the store
refuses the approval if the store changes after the check
(`review_capability(..., require_recheck=True)`).

`verifier` is any object with `.verify(candidates) -> [VerificationResult]`, e.g.
an `ABVerifier` built on the store's usable capabilities (`store_baseline`). If it
has an alpha spender, the re-check spends from the same run-wide budget.
"""
import time
from typing import Dict, Tuple

from .capability_store import CapabilityStore
from .distillation import CandidateCapability
from .verification import VerificationResult


def candidate_from_capability(cap: Dict) -> CandidateCapability:
    return CandidateCapability(
        cap["store_type"], cap["content"], cap["confidence"], cap["utility_score"],
        cap["metadata"].get("summary", ""), list(cap["source_exp_ids"]), {})


def recheck_skill(store: CapabilityStore, capability_id: int, verifier) -> VerificationResult:
    """Verify a PENDING skill again against what the agent can use now, and record
    the outcome (`metadata["recheck"]`). Raises for a missing, non-skill or
    already-approved capability (an approved skill is already part of the baseline,
    so it would be counted twice)."""
    cap = store.get_capability(capability_id)
    if cap is None:
        raise KeyError(f"capability {capability_id} not found")
    if cap["store_type"] != "skill":
        raise ValueError(f"capability {capability_id} is not a skill")
    if cap["approved"]:
        raise ValueError(f"skill {capability_id} is already approved; re-check applies to "
                         f"pending skills")
    result = verifier.verify([candidate_from_capability(cap)])[0]
    store.annotate_capability(capability_id, {"recheck": {
        "passed": bool(result.passed), "reason": result.reason,
        "lcb_delta_u": result.lcb_delta_u, "ucb_f": result.ucb_f,
        "ucb_r": result.ucb_r, "ucb_c": result.ucb_c,
        "version": cap["version"], "content_sha256": store._sha(cap["content"]),
        "baseline": store.baseline_fingerprint(), "at": time.time()}})
    return result


class RecheckFailed(ValueError):
    """The fresh check did not pass; the skill was not approved."""

    def __init__(self, result: VerificationResult):
        super().__init__(f"re-check failed: {result.reason}")
        self.result = result


def approve_with_recheck(store: CapabilityStore, capability_id: int, reviewer: str,
                         verifier, note: str = "") -> Tuple[Dict, VerificationResult]:
    """Re-check, then approve only if it passed. Returns (capability, result)."""
    result = recheck_skill(store, capability_id, verifier)
    if not result.passed:
        raise RecheckFailed(result)
    cap = store.review_capability(capability_id, True, reviewer, note, require_recheck=True)
    return cap, result
