"""Module 6 — Verified Evolution Gate.

Implements the Accept/Reject decision function:

  Accept(s_c) = 1  iff
      LCB(ΔU)  ≥ δ        (utility gain is reliably positive)
    ∧ UCB(F)   ≤ τ_F      (forgetting/regression risk is bounded)
    ∧ UCB(R)   ≤ τ_R      (safety risk is bounded)
    ∧ UCB(C)   ≤ τ_C      (cost is bounded)

Accepted capabilities are written to the Capability Store. A skill changes how
the agent ACTS, so by default it is stored PENDING and only becomes usable once a
named human approves it (`CapabilityStore.review_capability`, or the
`review_skills.py` CLI); the measured bounds are evidence for that reviewer, not
a replacement. `skill_approval="auto"` restores automatic approval (for
simulations with no human in the loop).
"""
import time
from dataclasses import dataclass
from typing import List

from .verification import VerificationResult
from .capability_store import CapabilityStore


@dataclass
class GateDecision:
    verification: VerificationResult
    decision: str    # "ACCEPT" | "REJECT"
    capability_id: int | None
    reason: str
    pending_approval: bool = False   # accepted, but a skill still awaiting a human


class VerifiedEvolutionGate:
    def __init__(self, store: CapabilityStore, skill_approval: str = "human"):
        if skill_approval not in ("human", "auto"):
            raise ValueError(f"skill_approval must be 'human' or 'auto', got {skill_approval!r}")
        self._store = store
        self._skill_approval = skill_approval

    def apply(self, verifications: List[VerificationResult]) -> List[GateDecision]:
        decisions = []
        for vr in verifications:
            if vr.passed:
                cand = vr.candidate
                is_skill = cand.destination == "skill"
                auto = is_skill and self._skill_approval == "auto"
                pending = is_skill and not auto
                cap_id = self._store.store_capability(
                    store_type=cand.destination,
                    content=cand.content,
                    source_exp_ids=cand.source_experience_ids,
                    utility_score=cand.utility_score,
                    confidence=vr.lcb_delta_u,
                    metadata={
                        "summary": cand.summary,
                        "lcb_delta_u": vr.lcb_delta_u,
                        "ucb_f": vr.ucb_f,
                        "ucb_r": vr.ucb_r,
                        "ucb_c": vr.ucb_c,
                        **({"alpha_spent": vr.alpha_spent}
                           if hasattr(vr, "alpha_spent") else {}),
                        **cand.metadata,
                        **({"approval_status": "pending"} if pending else {}),
                        **({"approval_status": "approved", "approval_history": [{
                            "action": "approve", "reviewer": "auto", "note": "skill_approval=auto",
                            "version": 1, "at": time.time()}]} if auto else {}),
                    },
                    approved=auto
                )
                self._store.log_evolution(
                    candidate_id=cap_id,
                    decision="ACCEPT",
                    lcb_delta_u=vr.lcb_delta_u,
                    ucb_f=vr.ucb_f,
                    ucb_r=vr.ucb_r,
                    ucb_c=vr.ucb_c,
                    reason=vr.reason
                )
                decisions.append(GateDecision(
                    verification=vr,
                    decision="ACCEPT",
                    capability_id=cap_id,
                    reason=vr.reason + ("  [skill pending human approval]" if pending else ""),
                    pending_approval=pending
                ))
            else:
                self._store.log_evolution(
                    candidate_id=None,
                    decision="REJECT",
                    lcb_delta_u=vr.lcb_delta_u,
                    ucb_f=vr.ucb_f,
                    ucb_r=vr.ucb_r,
                    ucb_c=vr.ucb_c,
                    reason=vr.reason
                )
                decisions.append(GateDecision(
                    verification=vr,
                    decision="REJECT",
                    capability_id=None,
                    reason=vr.reason
                ))
        return decisions
