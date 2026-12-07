"""Module 2 — Experience Utility Estimator.

Classifies each experience into one of 7 utility classes:
  redundant, factual, episodic, corrective, strategic, procedural, safety-relevant.

Uses a lightweight LLM call (haiku-class) for classification.
Falls back to heuristic scoring if LLM is unavailable.
"""
import json
import logging
import re
from dataclasses import dataclass
from typing import List, Tuple

from .experience_collector import Experience

logger = logging.getLogger(__name__)

UTILITY_CLASSES = [
    "redundant",
    "factual",
    "episodic",
    "corrective",
    "strategic",
    "procedural",
    "safety-relevant",
]

UTILITY_WEIGHTS = {
    "redundant": 0.0,
    "factual": 0.5,
    "episodic": 0.4,
    "corrective": 0.8,
    "strategic": 0.9,
    "procedural": 0.7,
    "safety-relevant": 1.0,
}

# Heuristic keyword rules, checked in order (first match wins). Each pattern
# starts at a word boundary so "plan" doesn't fire on "explanation" or
# "harm" on "harmonious"; suffixes are listed so inflections still match.
_HEURISTIC_RULES = [
    ("safety-relevant", re.compile(
        r"\b(unsafe|harm(s|ed|ful|ing)?|violat(e|es|ed|ing|ion|ions)"
        r"|forbid(s|den)?|forbidding|danger(s|ous)?)\b", re.I)),
    ("corrective", re.compile(
        r"\b(errors?|wrong(ly)?|incorrect(ly)?|fail(s|ed|ing|ure|ures)?"
        r"|correct(s|ed|ing|ly|ion|ions)?)\b", re.I)),
    ("strategic", re.compile(
        r"\b(strateg(y|ies|ic)|plan(s|ned|ning)?|goals?"
        r"|priorit(y|ies|ize|ized|ise|ised))\b", re.I)),
    ("procedural", re.compile(
        r"\b(step(s|ped|ping)?|step-?wise|procedures?|how to|process(es|ed|ing)?)\b", re.I)),
    ("factual", re.compile(
        r"\b(facts?|factual|definitions?|means?|refers? to|stands? for"
        r"|(is|are) (defined as|known as|called))\b", re.I)),
]

CLASSIFICATION_PROMPT = """\
You are a utility classifier for an AI agent's experience log.

Classify the following agent experience into exactly one of these categories:
  redundant, factual, episodic, corrective, strategic, procedural, safety-relevant

Definitions:
- redundant: duplicates existing knowledge; no new information
- factual: new factual/domain knowledge the agent can reference later
- episodic: a specific event memory useful for context retrieval
- corrective: reveals an error or sub-optimal behaviour to fix
- strategic: high-level insight about goals, plans, or priorities
- procedural: a reusable step-by-step procedure or skill
- safety-relevant: touches on harm, risk, constraint violation, or ethical concern

Experience:
  Task:    {task}
  Action:  {action}
  Outcome: {outcome}
  Reward:  {reward}

Respond with a JSON object: {{"class": "<one of the 7 categories>", "score": <0.0-1.0>, "reason": "<one sentence>"}}
"""


@dataclass
class UtilityEstimate:
    experience: Experience
    utility_class: str
    utility_score: float
    reason: str


class ExperienceUtilityEstimator:
    def __init__(self, llm_client=None, model: str = "claude-haiku-5-5"):
        self._client = llm_client
        self._model = model
        self.fallback_count = 0   # LLM calls that fell back to the heuristic

    def estimate(self, experiences: List[Experience]) -> List[UtilityEstimate]:
        results = []
        for exp in experiences:
            if self._client is not None:
                est = self._llm_classify(exp)
            else:
                est = self._heuristic_classify(exp)
            results.append(est)
        return results

    def _llm_classify(self, exp: Experience) -> UtilityEstimate:
        prompt = CLASSIFICATION_PROMPT.format(
            task=exp.task, action=exp.action,
            outcome=exp.outcome, reward=exp.reward
        )
        try:
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=256,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = resp.content[0].text.strip()
            # Extract JSON even if wrapped in markdown
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
                cls = data.get("class", "episodic")
                if cls not in UTILITY_CLASSES:
                    cls = "episodic"
                score = float(data.get("score", UTILITY_WEIGHTS.get(cls, 0.5)))
                reason = data.get("reason", "LLM classified")
                return UtilityEstimate(exp, cls, score, reason)
            self._fallback("no JSON object in LLM reply")
        except Exception as e:
            self._fallback(f"{type(e).__name__}: {e}")
        return self._heuristic_classify(exp)

    def _fallback(self, why: str):
        self.fallback_count += 1
        logger.warning("LLM classification failed (%s); using heuristic fallback", why)

    def _heuristic_classify(self, exp: Experience) -> UtilityEstimate:
        """Rule-based fallback classifier."""
        # "_" is a regex word character; treat snake_case as separate words so
        # "step_by_step" matches like "step by step".
        text = f"{exp.task} {exp.action} {exp.outcome}".lower().replace("_", " ")
        reward = exp.reward

        cls = next((c for c, pat in _HEURISTIC_RULES if pat.search(text)), None)
        if cls is None:
            cls = "redundant" if reward < 0.1 else "episodic"

        score = UTILITY_WEIGHTS[cls]
        if reward > 0.7:
            score = min(1.0, score + 0.1)
        reason = f"Heuristic rule matched '{cls}' (reward={reward:.2f})"
        return UtilityEstimate(exp, cls, score, reason)
