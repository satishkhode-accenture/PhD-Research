"""Module 4 — Experience-to-Capability Distillation.

Batches routed experiences by destination and calls the LLM to extract
a concise candidate capability update (a generalised insight or procedure).

Each batch produces one CandidateCapability per destination partition.
"""
import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Dict

from .learning_router import RoutingDecision

logger = logging.getLogger(__name__)

DISTILLATION_PROMPT = """\
You are a capability distillation engine for a self-evolving AI agent.

Your task: given a batch of agent experiences all routed to the '{dest}' store,
synthesise them into a single, generalised capability update — a compact, reusable
insight or procedure the agent can apply in future tasks.

Target store: {dest}
  - memory:    a specific episodic memory or corrective lesson (1-3 sentences, concrete)
  - knowledge: a reusable factual or strategic insight (1-2 sentences, general)
  - skill:     a step-by-step procedure (numbered steps, ≤6 steps)

Experiences (task / action / outcome / reward / utility_class):
{experience_lines}

Respond with a JSON object:
{{
  "content": "<the distilled capability>",
  "confidence": <0.0-1.0>,
  "utility_score": <0.0-1.0>,
  "summary": "<one-line summary>"
}}
"""


@dataclass
class CandidateCapability:
    destination: str          # "memory" | "knowledge" | "skill"
    content: str
    confidence: float
    utility_score: float
    summary: str
    source_experience_ids: List[int] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


class ExperienceToCapabilityDistiller:
    def __init__(self, llm_client=None, model: str = "claude-haiku-5-5"):
        self._client = llm_client
        self._model = model
        self.fallback_count = 0   # LLM calls that fell back to the heuristic

    def distill(self, routing_decisions: List[RoutingDecision],
                exp_id_map: Dict[int, int]) -> List[CandidateCapability]:
        """
        exp_id_map: maps index-in-decisions → store experience id
        Returns one candidate per (destination, batch).
        """
        # Group routed decisions by destination
        by_dest: Dict[str, List[RoutingDecision]] = {}
        for dec in routing_decisions:
            if not dec.routed:
                continue
            for dest in dec.destinations:
                by_dest.setdefault(dest, []).append(dec)

        candidates = []
        for dest, decisions in by_dest.items():
            if self._client is not None:
                cand = self._llm_distill(dest, decisions, exp_id_map)
            else:
                cand = self._heuristic_distill(dest, decisions, exp_id_map)
            candidates.append(cand)
        return candidates

    def _llm_distill(self, dest: str, decisions: List[RoutingDecision],
                     exp_id_map: Dict[int, int]) -> CandidateCapability:
        lines = []
        exp_ids = []
        for i, dec in enumerate(decisions):
            e = dec.estimate.experience
            lines.append(
                f"  [{i+1}] task={e.task!r} | action={e.action!r} | "
                f"outcome={e.outcome!r} | reward={e.reward:.2f} | class={dec.estimate.utility_class}"
            )
            if id(dec) in exp_id_map:
                exp_ids.append(exp_id_map[id(dec)])

        prompt = DISTILLATION_PROMPT.format(
            dest=dest,
            experience_lines="\n".join(lines)
        )
        try:
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = resp.content[0].text.strip()
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
                return CandidateCapability(
                    destination=dest,
                    content=data.get("content", "No content extracted"),
                    confidence=float(data.get("confidence", 0.6)),
                    utility_score=float(data.get("utility_score", 0.6)),
                    summary=data.get("summary", "LLM distilled"),
                    source_experience_ids=exp_ids,
                    metadata={"model": self._model, "n_experiences": len(decisions)}
                )
            self._fallback(dest, "no JSON object in LLM reply")
        except Exception as e:
            self._fallback(dest, f"{type(e).__name__}: {e}")
        return self._heuristic_distill(dest, decisions, exp_id_map)

    def _fallback(self, dest: str, why: str):
        self.fallback_count += 1
        logger.warning("LLM distillation for '%s' failed (%s); using heuristic fallback",
                       dest, why)

    def _heuristic_distill(self, dest: str, decisions: List[RoutingDecision],
                            exp_id_map: Dict[int, int]) -> CandidateCapability:
        exp_ids = [exp_id_map[id(dec)] for dec in decisions if id(dec) in exp_id_map]
        # Concatenate outcomes as the distilled content
        parts = []
        for dec in decisions:
            e = dec.estimate.experience
            parts.append(f"[{dec.estimate.utility_class}] {e.outcome}")
        content = " | ".join(parts)
        avg_score = sum(d.estimate.utility_score for d in decisions) / len(decisions)
        avg_reward = sum(d.estimate.experience.reward for d in decisions) / len(decisions)

        if dest == "skill":
            content = f"Procedure derived from {len(decisions)} experience(s):\n1. {content}"

        return CandidateCapability(
            destination=dest,
            content=content,
            confidence=min(1.0, avg_score * 0.9 + avg_reward * 0.1),
            utility_score=avg_score,
            summary=f"Heuristic distillation of {len(decisions)} {dest} experience(s)",
            source_experience_ids=exp_ids,
            metadata={"n_experiences": len(decisions), "avg_reward": avg_reward}
        )
