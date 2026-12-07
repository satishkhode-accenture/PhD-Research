"""Module 1 — Experience Collector.

Captures agent trajectories: (task, action, outcome, reward).
Acts as the ingestion boundary between the agent harness and the pipeline.
"""
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class Experience:
    task: str
    action: str
    outcome: str
    reward: float
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ExperienceCollector:
    """Accumulates experiences from an agent harness."""

    def __init__(self):
        self._buffer: List[Experience] = []
        self._hooks: List[Callable[[Experience], None]] = []

    def collect(self, task: str, action: str, outcome: str, reward: float,
                **metadata) -> Experience:
        exp = Experience(task=task, action=action, outcome=outcome,
                         reward=reward, metadata=metadata)
        self._buffer.append(exp)
        for hook in self._hooks:
            hook(exp)
        return exp

    def add_hook(self, fn: Callable[[Experience], None]):
        self._hooks.append(fn)

    def flush(self) -> List[Experience]:
        batch, self._buffer = self._buffer, []
        return batch

    def peek(self) -> List[Experience]:
        return list(self._buffer)

    @property
    def size(self) -> int:
        return len(self._buffer)
