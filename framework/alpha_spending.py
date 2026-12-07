"""Alpha spending: a run-wide error budget for repeated capability testing.

Every `ABVerifier` test accepts a bad capability with probability at most
`alpha`. Run it every cycle for many candidates and those risks add up: after k
tests at alpha = 0.10 the chance that *some* bad capability slipped through can
approach 1 (union bound: min(1, k * alpha)).

An `AlphaSpender` fixes this. It owns one total budget and hands each test its
own, shrinking level alpha_k with  sum_k alpha_k <= total_alpha.  By the union
bound, the probability that ANY candidate violating a gate condition is ever
accepted, over the whole run and however many cycles, is at most `total_alpha`.

Schedules (k = 1, 2, 3, ... is the index of the test):
    riemann    alpha_k = total * 6 / (pi^2 k^2)       any length run; front-loaded
    geometric  alpha_k = total * (1 - rate) * rate^(k-1)   any length; tune `rate`
    uniform    alpha_k = total / horizon for k <= horizon, then 0   known length

Each level is spent whether the candidate passes or fails (the decision to test
cannot depend on the outcome). Later tests get smaller alpha, so their bounds
are wider and need more tasks; `min_samples_for_bound(..., alpha=alpha_at(k))`
tells you how many. When a uniform budget is used up, `next_alpha()` returns 0
and no further candidate can be certified.

Assumption: each test's tasks are independent of how that candidate was chosen.
Re-using one fixed held-out set across many adaptive rounds can erode this;
refresh or rotate tasks (see the README).

Pass `store=` (a CapabilityStore) to persist the counter, so a restart cannot
reset the budget.
"""
import math
import threading
from typing import Optional

SCHEDULES = ("riemann", "geometric", "uniform")


class AlphaSpender:
    def __init__(self, total_alpha: float = 0.10, schedule: str = "riemann",
                 rate: float = 0.9, horizon: Optional[int] = None,
                 store=None, key: str = "alpha_spender"):
        if not 0.0 < total_alpha < 1.0:
            raise ValueError(f"total_alpha must be in (0, 1), got {total_alpha!r}")
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        if schedule == "geometric" and not 0.0 < rate < 1.0:
            raise ValueError(f"rate must be in (0, 1), got {rate!r}")
        if schedule == "uniform" and (horizon is None or int(horizon) != horizon
                                      or horizon < 1):
            raise ValueError("uniform schedule needs an integer horizon >= 1")
        self.total_alpha = float(total_alpha)
        self.schedule = schedule
        self.rate = float(rate)
        self.horizon = horizon
        self.tests = 0            # tests spent so far
        self._spent = 0.0
        self._lock = threading.Lock()
        self._store, self._key = store, key
        if store is not None:
            self._load()

    # -- schedule ---------------------------------------------------------

    def alpha_at(self, k: int) -> float:
        """The level given to the k-th test (k >= 1)."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if self.schedule == "riemann":
            return self.total_alpha * 6.0 / (math.pi ** 2 * k ** 2)
        if self.schedule == "geometric":
            return self.total_alpha * (1.0 - self.rate) * self.rate ** (k - 1)
        return self.total_alpha / self.horizon if k <= self.horizon else 0.0

    def next_alpha(self) -> float:
        """Spend and return the level for the next test (0.0 if exhausted)."""
        with self._lock:
            self.tests += 1
            a = self.alpha_at(self.tests)
            self._spent += a
            self._save()
            return a

    @property
    def spent(self) -> float:
        return self._spent

    @property
    def remaining(self) -> float:
        return max(0.0, self.total_alpha - self._spent)

    @property
    def exhausted(self) -> bool:
        return self.schedule == "uniform" and self.tests >= self.horizon

    # -- persistence --------------------------------------------------------

    def _config(self) -> dict:
        return {"total_alpha": self.total_alpha, "schedule": self.schedule,
                "rate": self.rate, "horizon": self.horizon}

    def _load(self):
        state = self._store.get_meta(self._key)
        if not state:
            return
        saved = {k: state.get(k) for k in self._config()}
        cfg = self._config()
        same = all(math.isclose(saved[k], cfg[k]) if isinstance(cfg[k], float)
                   else saved[k] == cfg[k] for k in cfg)
        if not same:
            raise ValueError(
                f"stored alpha budget {saved} differs from requested {cfg}; "
                "changing the schedule mid-run would void the error guarantee")
        self.tests = int(state["tests"])
        self._spent = sum(self.alpha_at(j) for j in range(1, self.tests + 1))

    def _save(self):
        if self._store is not None:
            self._store.set_meta(self._key, {**self._config(), "tests": self.tests})
