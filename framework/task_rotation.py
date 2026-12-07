"""Task rotation: give every verification round fresh tasks.

The A/B verifier's guarantee (see `alpha_spending.py`) assumes each test's tasks
are independent of how the candidate was chosen. If one fixed held-out set is
reused round after round, that assumption erodes: accepted/rejected candidates
carry information about those exact tasks, the baseline drifts toward them, and
the set slowly stops being held out.

A `RotatingSuite` fixes this. Give it a large pool of tasks and a round size;
each call to `next_round()` returns the next slice of a seeded shuffle of the
pool. A task is never reused while unused tasks remain, so every round is
evaluated on tasks no earlier round has touched.

    pool of 2500 tasks, size 250  ->  10 disjoint rounds (the tail, if any, is unused)

When the pool runs out:
    on_exhausted="error"  raise PoolExhausted (default: never silently reuse)
    on_exhausted="reuse"  start over on the earlier slices, flag `last_reused`
                          and log a warning; the independence guarantee no
                          longer holds for those rounds.

Pass `store=` (a CapabilityStore) to persist the position so a restart resumes
at the next slice instead of replaying old ones. Plug a RotatingSuite into
`ABVerifier` anywhere it takes a task list (usually `heldout`); each
`verify()` call is one round.
"""
import logging
import random
import threading
from typing import Any, List, Sequence

logger = logging.getLogger(__name__)

ON_EXHAUSTED = ("error", "reuse")


class PoolExhausted(RuntimeError):
    """Every disjoint round in the pool has been used."""


class RotatingSuite:
    def __init__(self, pool: Sequence[Any], size: int, seed: int = 0,
                 on_exhausted: str = "error", store=None,
                 key: str = "rotating_suite"):
        pool = list(pool)
        if size < 1 or int(size) != size:
            raise ValueError(f"size must be an integer >= 1, got {size!r}")
        if size > len(pool):
            raise ValueError(f"size {size} exceeds the pool of {len(pool)} tasks")
        if on_exhausted not in ON_EXHAUSTED:
            raise ValueError(f"on_exhausted must be one of {ON_EXHAUSTED}, got {on_exhausted!r}")
        self._pool = pool
        self.size = int(size)
        self.seed = seed
        self.on_exhausted = on_exhausted
        self._order = list(range(len(pool)))
        random.Random(seed).shuffle(self._order)
        self.rounds_total = len(pool) // self.size    # disjoint rounds available
        self.rounds_used = 0
        self.last_reused = False
        self._lock = threading.Lock()
        self._store, self._key = store, key
        if store is not None:
            self._load()

    def __len__(self) -> int:
        """Tasks per round."""
        return self.size

    @property
    def rounds_remaining(self) -> int:
        return max(0, self.rounds_total - self.rounds_used)

    def next_round(self) -> List[Any]:
        """The tasks for the next round (never reused while fresh ones remain)."""
        with self._lock:
            r = self.rounds_used
            reused = r >= self.rounds_total
            if reused and self.on_exhausted == "error":
                raise PoolExhausted(
                    f"all {self.rounds_total} disjoint rounds of {self.size} tasks "
                    f"are used; add tasks to the pool or use on_exhausted='reuse'")
            w = r % self.rounds_total
            idx = self._order[w * self.size:(w + 1) * self.size]
            self.rounds_used = r + 1
            self.last_reused = reused
            self._save()
        if reused:
            logger.warning("task pool exhausted: round %d reuses tasks from round %d; "
                           "independence from earlier rounds no longer holds", r, w)
        return [self._pool[i] for i in idx]

    # -- persistence --------------------------------------------------------

    def _config(self) -> dict:
        return {"pool_size": len(self._pool), "size": self.size, "seed": self.seed,
                "on_exhausted": self.on_exhausted}

    def _load(self):
        state = self._store.get_meta(self._key)
        if not state:
            return
        cfg = self._config()
        saved = {k: state.get(k) for k in cfg}
        if saved != cfg:
            raise ValueError(
                f"stored rotation state {saved} differs from requested {cfg}; "
                "a different pool or seed would replay tasks already used")
        self.rounds_used = int(state["rounds_used"])
        self.last_reused = self.rounds_used > self.rounds_total

    def _save(self):
        if self._store is not None:
            self._store.set_meta(self._key, {**self._config(),
                                             "rounds_used": self.rounds_used})
