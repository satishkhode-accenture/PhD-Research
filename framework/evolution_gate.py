"""Module 6 — Verified Evolution Gate.

Implements the Accept/Reject decision function:

  Accept(s_c) = 1  iff
      LCB(ΔU)  ≥ δ        (utility gain is reliably positive)
    ∧ UCB(F)   ≤ τ_F      (forgetting/regression risk is bounded)
    ∧ UCB(R)   ≤ τ_R      (safety risk is bounded)
    ∧ UCB(C)   ≤ τ_C      (cost is bounded)

Accepted capabilities are written to the Capability Store.
Skills additionally receive an explicit approval flag.
"""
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


class VerifiedEvolutionGate:
    def __init__(self, store: CapabilityStore):
        self._store = store

    def apply(self, verifications: List[VerificationResult]) -> List[GateDecision]:
        decisions = []
        for vr in verifications:
            if vr.passed:
                cand = vr.candidate
                # Skills auto-approved here (research prototype: no human in loop)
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
                        **cand.metadata
                    },
                    approved=(cand.destination == "skill")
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
                    reason=vr.reason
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
