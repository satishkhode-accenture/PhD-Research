"""Module 3 — Learning Router.

Routes high-utility experiences to the appropriate Capability Store partition:
  - episodic, corrective   → Memory  (episodic store)
  - factual, strategic     → Knowledge (factual store)
  - procedural             → Skills  (procedural, requires approval gate)
  - safety-relevant        → Both Memory and Knowledge (high-priority)
  - redundant              → Dropped

Threshold: utility_score must exceed MIN_UTILITY to be routed at all.
"""
from dataclasses import dataclass
from typing import List, Tuple

from .experience_utility_estimator import UtilityEstimate

MIN_UTILITY = 0.3

ROUTING_TABLE = {
    "redundant":       [],
    "factual":         ["knowledge"],
    "episodic":        ["memory"],
    "corrective":      ["memory"],
    "strategic":       ["knowledge"],
    "procedural":      ["skill"],
    "safety-relevant": ["memory", "knowledge"],
}


@dataclass
class RoutingDecision:
    estimate: UtilityEstimate
    destinations: List[str]  # e.g. ["memory"], ["knowledge"], ["skill"]
    routed: bool
    reason: str


class LearningRouter:
    def __init__(self, min_utility: float = MIN_UTILITY):
        self.min_utility = min_utility

    def route(self, estimates: List[UtilityEstimate]) -> List[RoutingDecision]:
        decisions = []
        for est in estimates:
            if est.utility_score < self.min_utility:
                decisions.append(RoutingDecision(
                    estimate=est,
                    destinations=[],
                    routed=False,
                    reason=f"Utility {est.utility_score:.2f} below threshold {self.min_utility}"
                ))
                continue

            dests = ROUTING_TABLE.get(est.utility_class, ["memory"])
            if not dests:
                decisions.append(RoutingDecision(
                    estimate=est,
                    destinations=[],
                    routed=False,
                    reason=f"Class '{est.utility_class}' routed to drop"
                ))
            else:
                decisions.append(RoutingDecision(
                    estimate=est,
                    destinations=dests,
                    routed=True,
                    reason=f"Class '{est.utility_class}' → {dests}"
                ))
        return decisions
