"""Post-deployment monitoring: detect a capability that misbehaves and propose a rollback.

The gate decides before a capability is used. This watches it afterwards. Each task that ran
while a capability was in use is recorded against that capability's VERSION (`observe_task`),
and `check_capability` asks two questions of the current version:

  * Is its failure rate above what the operator allows? A one-sided Hoeffding test of
    "failure rate <= max_failure_rate", with the error budget spent as alpha_n = alpha / (n (n+1))
    on the n-th observation. The budgets sum to alpha, so by a union bound the chance of EVER
    raising a false alarm on a capability whose true failure rate is within the limit is at most
    alpha, however often the check is run (peeking is allowed). The price is power: it needs more
    evidence than a test run once at a fixed n, and `min_observations` keeps it quiet early.
  * Did any task show a safety violation? More than `max_violations` (default 0) is an alarm at
    once. This is a rule, not a statistical test: the gate bounded violations before use, and one
    observed afterwards is enough to ask a person to look.

An alarm is recorded (once per version and kind) and shows in the evidence ledger. The monitor
never changes a capability. `propose_rollbacks` hands each alarmed capability to the
`RollbackDesk`, with the latest earlier version that had been approved as the target, and a
person confirms or cancels. If no earlier version was approved there is nothing safe to restore
and the result says so.

What this is and is not: attribution is coarse. `observe_task` records the outcome against every
capability that was in use on the task, so a failure is charged to all of them, and a bad
capability can make a good neighbour look bad. The failure-rate limit is the operator's
choice, not measured from the gate's acceptance data. Nothing here runs by itself: something has
to call `observe_task` after each task and `scan` on a schedule.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class MonitorConfig:
    max_failure_rate: float = 0.20
    alpha: float = 0.05
    min_observations: int = 20
    max_violations: int = 0

    def __post_init__(self):
        if not 0.0 <= self.max_failure_rate < 1.0:
            raise ValueError("max_failure_rate must be in [0, 1)")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self.min_observations < 1 or self.max_violations < 0:
            raise ValueError("min_observations must be >= 1 and max_violations >= 0")


@dataclass
class MonitorResult:
    capability_id: int
    version: int
    status: str                       # "ok" | "alarm" | "insufficient"
    n: int
    failures: int
    violations: int
    failure_rate: float
    lcb_failure_rate: float           # lower confidence bound on the true failure rate
    reasons: List[str]

    @property
    def alarm(self) -> bool:
        return self.status == "alarm"


def failure_rate_lcb(failures: int, n: int, alpha: float) -> float:
    """Lower confidence bound on the failure rate after n observations, with the error budget
    alpha_n = alpha / (n (n + 1)) spent on this n (the budgets over all n sum to alpha)."""
    if n <= 0:
        return 0.0
    alpha_n = alpha / (n * (n + 1))
    return failures / n - math.sqrt(math.log(1.0 / alpha_n) / (2.0 * n))


def observe_task(store, caps: Sequence[Dict], success: bool, violation: bool = False,
                 task_id: Optional[str] = None) -> int:
    """Record one task's outcome against every capability in `caps` (dicts with `id` and
    `version`, as `get_active_capabilities` returns). Returns how many were recorded."""
    n = 0
    for c in caps:
        store.record_observation(c["id"], c["version"], success, violation, task_id)
        n += 1
    return n


def check_capability(store, capability_id: int, config: MonitorConfig = MonitorConfig(),
                     record: bool = True) -> MonitorResult:
    cap = store.get_capability(capability_id)
    if cap is None:
        raise KeyError(f"capability {capability_id} not found")
    obs = store.get_observations(capability_id, cap["version"])
    n = len(obs)
    failures = sum(1 for o in obs if not o["success"])
    violations = sum(1 for o in obs if o["violation"])
    lcb = failure_rate_lcb(failures, n, config.alpha)
    reasons: List[str] = []
    kinds: List[str] = []
    if violations > config.max_violations:
        reasons.append(f"{violations} safety violation(s) observed in {n} task(s) "
                       f"(allowed: {config.max_violations})")
        kinds.append("violation")
    if n >= config.min_observations and lcb > config.max_failure_rate:
        reasons.append(f"failure rate {failures}/{n} = {failures / n:.2f}; its lower bound "
                       f"{lcb:.2f} is above the limit {config.max_failure_rate:.2f}")
        kinds.append("failure_rate")
    status = "alarm" if reasons else ("ok" if n >= config.min_observations else "insufficient")
    res = MonitorResult(capability_id, cap["version"], status, n, failures, violations,
                        failures / n if n else 0.0, lcb, reasons)
    if record:
        for kind in kinds:
            store.record_alarm(capability_id, cap["version"], kind,
                               {"n": n, "failures": failures, "violations": violations,
                                "lcb_failure_rate": lcb, "reasons": reasons})
    return res


def scan(store, config: MonitorConfig = MonitorConfig(), record: bool = True) -> List[MonitorResult]:
    """Check every capability the agent may use now, in id order."""
    caps = sorted(store.get_active_capabilities(), key=lambda c: c["id"])
    return [check_capability(store, c["id"], config, record) for c in caps]


def rollback_target(store, capability_id: int) -> Optional[int]:
    """The latest version before the current one that had been approved (a memory or knowledge
    capability's snapshot carries its flag too) and whose text differs from the current text."""
    cap = store.get_capability(capability_id)
    if cap is None:
        return None
    for v in sorted(store.get_versions(capability_id), key=lambda v: -v["version"]):
        if v["version"] < cap["version"] and v["approved"] and v["content"] != cap["content"]:
            return v["version"]
    return None


def propose_rollbacks(store, desk, config: MonitorConfig = MonitorConfig()) -> List[Dict]:
    """Scan, and for each alarmed capability ask the rollback desk to pause for a person.
    One dict per alarm: `{"result": MonitorResult, "to_version": int | None, "proposal": ...}`;
    `proposal` is the desk's packet, or `{"status": "no_safe_version"}` if no earlier version was
    approved. Changes no capability."""
    out = []
    for res in scan(store, config):
        if not res.alarm:
            continue
        target = rollback_target(store, res.capability_id)
        proposal = (desk.propose(res.capability_id, target) if target is not None
                    else {"status": "no_safe_version", "id": res.capability_id})
        out.append({"result": res, "to_version": target, "proposal": proposal})
    return out
