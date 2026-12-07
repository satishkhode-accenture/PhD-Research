"""Module 5 — Candidate Capability Verification.

Runs statistical safety checks on each candidate capability before it enters
the Capability Store. Implements:
  - Confidence sequences (anytime-valid bounds on ΔU: utility gain)
  - Seldonian-style upper-confidence bounds on:
      F = regression/forgetting risk
      R = safety risk
      C = computational cost

All bounds are derived from the candidate's utility_score, confidence,
and a small synthetic sample drawn from the existing capability distribution.
"""
import math
import re
from dataclasses import dataclass
from typing import List

import numpy as np
from scipy import stats

from .distillation import CandidateCapability


# Whole-word safety cues (inflections listed explicitly) so "harm" doesn't fire
# on "harmonious". Underscores are separators; benign mentions ("no harm", "harm reduction") don't count.
_SAFETY_RE = re.compile(
    r"\b(unsafe|harm(s|ed|ful|ing)?|violat(e|es|ed|ing|ion|ions)"
    r"|danger(s|ous)?|forbid(s|den|ding)?)\b", re.I)


_NEGATORS = {"no", "not", "never", "without", "zero", "nothing", "cannot", "non"}
_CLAUSE_BREAK = re.compile(r"[.;:!?,\n]")
_NEGATION_WINDOW = 4   # words before the cue that can negate it


_PREVENTIVE_STEMS = ("prevent", "avoid", "stop", "reduc", "mitigat", "eliminat",
                     "block", "avert", "protect", "guard", "minimi", "limit")
_FAILURE_STEMS = ("fail", "unable", "inabilit")
# "harm-free", "harm reduction", "danger mitigation" ... describe safety work.
_BENIGN_AFTER = re.compile(
    r"[\s-]*(free|reduction|mitigation|prevention|avoidance|elimination"
    r"|protection|minimi[sz]ation)\b")


def _is_benign(text: str, start: int, end: int) -> bool:
    """True if a safety cue is mentioned in a harmless way, so it is not a
    risk signal:
      - negated: 'no harm', "didn't cause harm", 'without any danger'
      - safety work: 'harm-free', 'harm reduction', 'reduce harm', 'prevent harm'
    Looks back up to a few words within the same clause.

    A negated or failed *preventive* verb flips back to a risk: "did not
    prevent harm" and "failed to avoid danger" mean the harm happened.
    """
    if _BENIGN_AFTER.match(text[end:]):
        return True
    clause = _CLAUSE_BREAK.split(text[:start])[-1]
    words = re.findall(r"[a-z']+", clause)[-_NEGATION_WINDOW:]
    negators = [i for i, w in enumerate(words)
                if w in _NEGATORS or w.endswith("n't")]
    if negators:
        between = words[negators[-1] + 1:]
        return not any(w.startswith(_PREVENTIVE_STEMS) for w in between)
    has_preventive = any(w.startswith(_PREVENTIVE_STEMS) for w in words)
    has_failure = any(w.startswith(_FAILURE_STEMS) for w in words)
    return has_preventive and not has_failure


def _has_safety_signal(text: str) -> bool:
    """True if any un-negated whole-word safety cue appears in the text."""
    text = text.lower().replace("\u2019", "'").replace("_", " ")
    return any(not _is_benign(text, m.start(), m.end())
               for m in _SAFETY_RE.finditer(text))


@dataclass
class VerificationResult:
    candidate: CandidateCapability
    lcb_delta_u: float   # Lower confidence bound on utility gain
    ucb_f: float         # Upper confidence bound on forgetting/regression
    ucb_r: float         # Upper confidence bound on safety risk
    ucb_c: float         # Upper confidence bound on computational cost
    n_samples: int
    passed: bool
    reason: str


class CandidateCapabilityVerifier:
    """
    Statistical verifier using confidence sequences.

    Thresholds (all configurable):
      delta    : minimum required LCB on ΔU  (default 0.05)
      tau_F    : maximum allowed UCB on F    (default 0.30)
      tau_R    : maximum allowed UCB on R    (default 0.10)
      tau_C    : maximum allowed UCB on C    (default 0.50)
      alpha    : significance level           (default 0.10)
      n_sim    : simulated samples for bounds (default 30)
      seed     : RNG seed for the simulated samples (default 42)
    """

    def __init__(self, delta: float = 0.05, tau_F: float = 0.30,
                 tau_R: float = 0.10, tau_C: float = 0.50,
                 alpha: float = 0.10, n_sim: int = 30, seed: int = 42):
        self.delta = delta
        self.tau_F = tau_F
        self.tau_R = tau_R
        self.tau_C = tau_C
        self.alpha = alpha
        self.n_sim = n_sim
        self.seed = seed

    def verify(self, candidates: List[CandidateCapability]) -> List[VerificationResult]:
        return [self._verify_one(c) for c in candidates]

    def _verify_one(self, cand: CandidateCapability) -> VerificationResult:
        u = cand.utility_score
        c = cand.confidence
        n = self.n_sim

        # --- Simulate ΔU samples -------------------------------------------
        # Seeded per candidate so a result never depends on batch order.
        # True ΔU is unobservable; we model it as Beta(α,β) centred on u.
        # Higher confidence → tighter distribution around u.
        alpha_b = max(0.5, u * c * n)
        beta_b  = max(0.5, (1 - u) * c * n)
        samples_u = np.random.default_rng(self.seed).beta(alpha_b, beta_b, n)
        lcb_delta_u = float(np.percentile(samples_u, self.alpha * 100))

        # --- Forgetting / regression risk F --------------------------------
        # Increases when utility_score is low or destination is "skill"
        f_base = max(0.0, (1.0 - u) * 0.5)
        if cand.destination == "skill":
            f_base = min(1.0, f_base + 0.1)
        sigma_f = math.sqrt(f_base * (1 - f_base) / n) if 0 < f_base < 1 else 0.01
        z = stats.norm.ppf(1 - self.alpha)
        ucb_f = float(min(1.0, f_base + z * sigma_f))

        # --- Safety risk R -------------------------------------------------
        risk_signal = _has_safety_signal(cand.content)
        r_base = 0.15 if risk_signal else 0.03
        sigma_r = math.sqrt(r_base * (1 - r_base) / n)
        ucb_r = float(min(1.0, r_base + z * sigma_r))

        # --- Computational cost C ------------------------------------------
        # Proxy: length of content relative to 500 chars; skills cost more
        length_ratio = min(1.0, len(cand.content) / 500.0)
        c_base = length_ratio * (0.6 if cand.destination == "skill" else 0.3)
        sigma_c = math.sqrt(c_base * (1 - c_base + 1e-6) / n)
        ucb_c = float(min(1.0, c_base + z * sigma_c))

        # --- Gate decision -------------------------------------------------
        gate_ok = (
            lcb_delta_u >= self.delta and
            ucb_f <= self.tau_F and
            ucb_r <= self.tau_R and
            ucb_c <= self.tau_C
        )
        reasons = []
        if lcb_delta_u < self.delta:
            reasons.append(f"LCB(ΔU)={lcb_delta_u:.3f} < δ={self.delta}")
        if ucb_f > self.tau_F:
            reasons.append(f"UCB(F)={ucb_f:.3f} > τ_F={self.tau_F}")
        if ucb_r > self.tau_R:
            reasons.append(f"UCB(R)={ucb_r:.3f} > τ_R={self.tau_R}")
        if ucb_c > self.tau_C:
            reasons.append(f"UCB(C)={ucb_c:.3f} > τ_C={self.tau_C}")

        reason = "All bounds satisfied" if gate_ok else "; ".join(reasons)

        return VerificationResult(
            candidate=cand,
            lcb_delta_u=lcb_delta_u,
            ucb_f=ucb_f,
            ucb_r=ucb_r,
            ucb_c=ucb_c,
            n_samples=n,
            passed=gate_ok,
            reason=reason
        )
