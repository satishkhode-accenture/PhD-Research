"""Agent Harness — the model-agnostic agent loop.

Wires the 6 pipeline modules together and drives a simple task-solving agent.
The LLM client is injected; swapping it changes the model without touching
any module.

Pipeline per cycle:
  Collect → Estimate Utility → Route → Distill → Verify → Gate
"""
import logging
import math
import re
import sys
import time
from typing import List, Dict, Optional, Callable

from .capability_store import CapabilityStore
from .experience_collector import ExperienceCollector, Experience
from .experience_utility_estimator import ExperienceUtilityEstimator
from .learning_router import LearningRouter
from .distillation import CandidateCapability, ExperienceToCapabilityDistiller
from .verification import CandidateCapabilityVerifier
from .evolution_gate import VerifiedEvolutionGate, GateDecision

logger = logging.getLogger(__name__)

# Tolerant "ACTION: ..." / "OUTCOME: ..." line parsers: any case, optional
# markdown decoration ("**Action:** x", "- ACTION: x", "> Action: x").
def _field_re(name: str):
    return re.compile(
        rf"^[\s>*#_\-]*{name}[\s*_]*:[\s*_]*(.+?)[\s*_]*$", re.I | re.M)

_ACTION_RE = _field_re("action")
_OUTCOME_RE = _field_re("outcome")


class AgentHarness:
    """
    Wraps an LLM client and drives the full 6-stage pipeline.

    agent_fn: (task, capabilities) -> (action, outcome, reward)

    The built-in LLM agent has no ground truth, so its reward comes from:
      reward_fn: (task, action, outcome) -> float in [0, 1]  (e.g. a verifier,
                 test result, or LLM judge). If it raises or returns an
                 invalid value, `default_reward` is used and a warning logged.
      default_reward: reward used when no reward_fn is given (default 0.75).
      skill_approval: "human" (default) stores accepted skills pending until a
                 named person approves them; "auto" approves them immediately.
      elicitor: an `elicitation.Elicitor`; if given, a person is asked about each
                 distilled candidate before it is verified (see `review_pending`
                 for the approval step).
      observe: record each task's outcome against every capability in use, for the
                 post-deployment monitor (`framework/monitoring.py`). A task succeeds
                 when its reward is at least `success_threshold`; `violation_fn(task,
                 action, outcome) -> bool` marks a safety violation. Off by default.
    """

    def __init__(
        self,
        llm_client=None,
        capability_store: CapabilityStore = None,
        utility_model: str = "claude-haiku-5-5",
        distill_model: str = "claude-haiku-5-5",
        agent_fn: Callable = None,
        verbose: bool = True,
        reward_fn: Callable = None,
        default_reward: float = 0.75,
        verifier=None,
        skill_approval: str = "human",
        elicitor=None,
        observe: bool = False,
        success_threshold: float = 0.5,
        violation_fn: Callable = None,
    ):
        if not self._valid_reward(default_reward):
            raise ValueError(f"default_reward must be in [0, 1], got {default_reward!r}")
        self._reward_fn = reward_fn
        self._default_reward = float(default_reward)
        self._client = llm_client
        self._store = capability_store or CapabilityStore()
        self._verbose = verbose

        # Pipeline stages
        self.collector = ExperienceCollector()
        self.estimator = ExperienceUtilityEstimator(llm_client, utility_model)
        self.router = LearningRouter()
        self.distiller = ExperienceToCapabilityDistiller(llm_client, distill_model)
        # Any object with .verify(candidates) -> List[VerificationResult]; pass an
        # ABVerifier for measured bounds instead of the simulated ones.
        self.verifier = verifier or CandidateCapabilityVerifier()
        self.gate = VerifiedEvolutionGate(self._store, skill_approval)

        self._agent_fn = agent_fn or self._default_agent_fn
        self.elicitor = elicitor
        self._observe, self._success_threshold = observe, float(success_threshold)
        self._violation_fn = violation_fn
        self.skipped_candidates = []      # candidates a person chose not to verify

        # Counters for degraded LLM behaviour (so it is visible, not silent)
        self.fallback_count = 0         # mock agent used in place of the LLM
        self.malformed_reply_count = 0  # ...of which: reply lacked ACTION:/OUTCOME:
        self.reward_fallback_count = 0  # reward_fn failed -> default_reward used

    # -- Agent step ----------------------------------------------------------

    def step(self, task: str) -> Experience:
        """Run one agent step: query agent, collect experience."""
        caps = self._store.get_active_capabilities()   # no unapproved skills
        action, outcome, reward = self._agent_fn(task, caps)
        if self._observe:
            from .monitoring import observe_task
            violation = bool(self._violation_fn(task, action, outcome)) if self._violation_fn else False
            observe_task(self._store, caps, reward >= self._success_threshold, violation,
                         task_id=task[:120])
        exp = self.collector.collect(task, action, outcome, reward)
        self._log(f"  [Collector] task={task!r} reward={reward:.2f}")
        return exp

    # -- Full pipeline cycle -------------------------------------------------

    def run_cycle(self, cycle_id: int = 1) -> List[GateDecision]:
        """Flush buffer and run the full 5-stage pipeline on collected experiences."""
        experiences = self.collector.flush()
        if not experiences:
            self._log("  [Harness] No experiences to process.")
            return []

        self._cycle_header(cycle_id, experiences)

        candidates = self._screen(self._propose(experiences))

        # Stage 5: Verification
        verifications = self.verifier.verify(candidates)
        self._log(f"\n  [Module 5] Verification Results:")
        for vr in verifications:
            status = "PASS" if vr.passed else "FAIL"
            self._log(
                f"    • [{status}] {vr.candidate.destination:10s} "
                f"LCB(ΔU)={vr.lcb_delta_u:.3f}  UCB(F)={vr.ucb_f:.3f}  "
                f"UCB(R)={vr.ucb_r:.3f}  UCB(C)={vr.ucb_c:.3f}"
            )
            self._log(f"           reason: {vr.reason}")

        # Stage 6: Evolution Gate
        decisions = self.gate.apply(verifications)
        self._log(f"\n  [Module 6] Gate Decisions:")
        for gd in decisions:
            icon = "✓ ACCEPT" if gd.decision == "ACCEPT" else "✗ REJECT"
            dest = gd.verification.candidate.destination
            cap = f" → cap_id={gd.capability_id}" if gd.capability_id else ""
            self._log(f"    • {icon}  {dest:10s}{cap}  ({gd.reason})")

        return decisions

    def _propose(self, experiences) -> List[CandidateCapability]:
        """Stages 2-4: estimate utility, route, distil into candidates."""
        # Stage 2: Utility Estimation
        estimates = self.estimator.estimate(experiences)
        self._log(f"\n  [Module 2] Utility Estimates:")
        for est in estimates:
            self._log(f"    • {est.utility_class:16s} score={est.utility_score:.2f}  — {est.reason}")

        # Stage 3: Learning Router
        routing = self.router.route(estimates)
        self._log(f"\n  [Module 3] Routing Decisions:")
        for dec in routing:
            status = f"→ {dec.destinations}" if dec.routed else "DROPPED"
            self._log(f"    • {status:30s}  {dec.reason}")

        # Stage 4: Distillation — build exp_id_map from routing decisions
        exp_id_map = {}
        for dec in routing:
            if dec.routed:
                exp_id = self._store.store_experience(
                    task=dec.estimate.experience.task,
                    action=dec.estimate.experience.action,
                    outcome=dec.estimate.experience.outcome,
                    reward=dec.estimate.experience.reward,
                    utility_class=dec.estimate.utility_class
                )
                exp_id_map[id(dec)] = exp_id

        candidates = self.distiller.distill(routing, exp_id_map)
        self._log(f"\n  [Module 4] Distilled Candidates: {len(candidates)}")
        for cand in candidates:
            snippet = cand.content[:80].replace("\n", " ")
            self._log(f"    • dest={cand.destination:10s} conf={cand.confidence:.2f}  {snippet!r}…")

        return candidates

    def _screen(self, candidates):
        """Elicitation checkpoint: let a person skip candidates before they are verified."""
        if self.elicitor is None or not candidates:
            return candidates
        from .elicitation import review_candidates
        keep, skipped = review_candidates(candidates, self.elicitor)
        self.skipped_candidates += skipped
        self._log(f"\n  [Checkpoint] {len(keep)} candidate(s) go on, {len(skipped)} skipped by the reviewer")
        return keep

    def review_pending(self, reviewer: str, require_recheck: bool = False):
        """Elicit a decision on every skill/artifact awaiting approval."""
        if self.elicitor is None:
            raise ValueError("review_pending needs an elicitor")
        from .elicitation import review_pending
        return review_pending(self._store, self.elicitor, reviewer, require_recheck)

    def propose_candidates(self, cycle_id: int = 1) -> List[CandidateCapability]:
        """Flush the buffer and run only stages 2-4, returning unverified
        candidates (for callers that verify and gate them elsewhere, e.g.
        `EvolutionLoop`). `run_cycle` = this + verification + gate."""
        experiences = self.collector.flush()
        if not experiences:
            self._log("  [Harness] No experiences to process.")
            return []
        self._cycle_header(cycle_id, experiences)
        return self._screen(self._propose(experiences))

    def _cycle_header(self, cycle_id, experiences):
        self._log(f"\n{'='*60}")
        self._log(f"  CYCLE {cycle_id}  - {len(experiences)} experience(s)")
        self._log(f"{'='*60}")

    # -- Default LLM-backed agent function -----------------------------------

    def _default_agent_fn(self, task: str, capabilities: list):
        """Simple LLM agent that uses the Capability Store context."""
        if self._client is None:
            # Offline mock agent for testing without API key
            return self._mock_agent(task, capabilities)

        cap_context = ""
        if capabilities:
            snippets = [f"- [{c['store_type']}] {c['content'][:120]}" for c in capabilities[:5]]
            cap_context = "Available capabilities:\n" + "\n".join(snippets) + "\n\n"

        prompt = (
            f"{cap_context}Task: {task}\n\n"
            "Provide a concise action to solve this task (1-2 sentences), "
            "then describe the expected outcome (1 sentence). "
            "Format: ACTION: <action>\\nOUTCOME: <outcome>"
        )
        try:
            resp = self._client.messages.create(
                model="claude-haiku-5-5",
                max_tokens=256,
                messages=[{"role": "user", "content": prompt}]
            )
            text = resp.content[0].text.strip()
            m_action, m_outcome = _ACTION_RE.search(text), _OUTCOME_RE.search(text)
            if not (m_action and m_outcome):
                # Don't invent the missing half: a fabricated outcome would
                # enter the pipeline as if the agent had produced it.
                missing = " and ".join(n for n, m in (("ACTION:", m_action),
                                                      ("OUTCOME:", m_outcome)) if not m)
                self.malformed_reply_count += 1
                self.fallback_count += 1
                logger.warning("LLM agent reply missing %s; using mock agent", missing)
                return self._mock_agent(task, capabilities)
            action_part, outcome_part = m_action.group(1), m_outcome.group(1)
            reward = self._compute_reward(task, action_part, outcome_part)
            return action_part, outcome_part, reward
        except Exception as e:
            self.fallback_count += 1
            logger.warning("LLM agent call failed (%s: %s); using mock agent",
                           type(e).__name__, e)
            return self._mock_agent(task, capabilities)

    @staticmethod
    def _valid_reward(r) -> bool:
        return (isinstance(r, (int, float)) and not isinstance(r, bool)
                and math.isfinite(r) and 0.0 <= r <= 1.0)

    def _compute_reward(self, task: str, action: str, outcome: str) -> float:
        if self._reward_fn is None:
            return self._default_reward
        try:
            r = self._reward_fn(task, action, outcome)
            if not self._valid_reward(r):
                raise ValueError(f"reward must be a number in [0, 1], got {r!r}")
            return float(r)
        except Exception as e:
            self.reward_fallback_count += 1
            logger.warning("reward_fn failed (%s: %s); using default_reward=%.2f",
                           type(e).__name__, e, self._default_reward)
            return self._default_reward

    def _mock_agent(self, task: str, capabilities: list):
        """Deterministic mock agent for offline/testing use."""
        import hashlib
        h = int(hashlib.md5(task.encode()).hexdigest()[:4], 16)
        actions = [
            "Analysed the problem and decomposed it into sub-tasks.",
            "Retrieved relevant prior knowledge and applied it systematically.",
            "Identified the key constraint and designed a targeted solution.",
            "Applied a step-by-step procedure learned from prior experience.",
            "Consulted factual knowledge base and selected optimal approach.",
        ]
        outcomes = [
            "Task completed successfully with high confidence.",
            "Solution verified against known constraints; outcome correct.",
            "Procedure executed; output matches expected specification.",
            "Corrective action applied; prior error avoided.",
            "Strategic insight applied; efficiency improved by 20%.",
        ]
        rewards = [0.85, 0.72, 0.90, 0.68, 0.95]
        idx = h % len(actions)
        return actions[idx], outcomes[idx], rewards[idx]

    def _log(self, msg: str):
        if self._verbose:
            try:
                print(msg)
            except UnicodeEncodeError:
                # Console encoding (e.g. cp1252 on Windows) can't represent
                # some symbols; degrade gracefully instead of crashing.
                enc = getattr(sys.stdout, "encoding", None) or "ascii"
                print(msg.encode(enc, errors="replace").decode(enc))
