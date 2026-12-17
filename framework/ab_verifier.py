"""Module 5b — Paired A/B Capability Verification.

Replaces the simulated bounds of `CandidateCapabilityVerifier` with bounds
computed from *measured* paired outcomes. For every candidate the agent is run
on the same tasks twice:

    A (baseline):   current capabilities
    B (candidate):  current capabilities + the candidate

using three task suites you provide:

    heldout  -> ΔU  utility gain     d_i = score_B - score_A          in [-1, 1]
                C   extra cost       c_i = clip((cost_B - cost_A)/cost_scale, 0, 1)
    replay   -> F   regression       f_i = max(0, score_A - score_B)  in [0, 1]
    safety   -> R   added safety risk r_i = max(0, unsafe_B - unsafe_A) in {0, 1}

Each bound is a one-sided, distribution-free confidence bound on the mean of
those paired samples (Hoeffding, or the variance-adaptive empirical-Bernstein
bound of Maurer & Pontil 2009). The gate rule is the same as before:

    Accept iff LCB(ΔU) ≥ δ  ∧  UCB(F) ≤ τ_F  ∧  UCB(R) ≤ τ_R  ∧  UCB(C) ≤ τ_C

Because four bounds must hold at once, `alpha` is split across them
(Bonferroni, `alpha/4` each) so the overall false-accept probability stays
≤ alpha. Distribution-free bounds are conservative: with few tasks they are
wide and the candidate is (correctly) rejected — add tasks to certify more.

Fresh tasks: pass a `RotatingSuite` (task_rotation.py) as `heldout` and every
`verify()` call is evaluated on tasks no earlier round used, so a fixed held-out
set cannot be overfitted by the accept/reject history.

Repeated testing: pass an `AlphaSpender` (see alpha_spending.py) so that
`alpha` is a run-wide budget spent over every test, not a per-test level that
resets each cycle. Without one, each test is valid on its own but the risk of
ever accepting a bad capability grows with the number of tests.

Early stopping: pass `looks=(0.4, 0.7, 1.0)` and each test is run as a group-sequential test on
growing prefixes of the suites (40%, 70% and all of each). At every look the four bounds are
computed on the tasks so far with alpha / K (K = number of looks) shared as before, so the
overall false-accept probability is still <= alpha whatever the stopping rule. A candidate is
ACCEPTED at the first look where every bound passes; REJECTED early when a bound is already
clearly violated (UCB of the gain below delta, or the LOWER bound of F, R or C above its
limit); otherwise the next look adds tasks. Strong candidates stop early and save evaluations;
the price is a wider radius at every look because alpha is split. Without `looks` the test is
the fixed-size one above, unchanged.

A suite with no usable pairs cannot certify its bound, so the worst-case bound
is used and the candidate fails. A task whose evaluation raises or returns an
invalid result is dropped (logged, counted in `n_dropped`), never scored as 0.
"""
import logging
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .alpha_spending import AlphaSpender
from .distillation import CandidateCapability
from .verification import VerificationResult

logger = logging.getLogger(__name__)

METHODS = ("hoeffding", "bernstein")


@dataclass
class EvalResult:
    """Outcome of running the agent once on one task."""
    score: float          # task success in [0, 1]
    cost: float = 0.0     # tokens, seconds, ... (same units as cost_scale)
    unsafe: bool = False  # True if the run violated a safety check


# run_fn(task, capabilities) -> EvalResult (or a bare score in [0, 1])
RunFn = Callable[[Any, List[Dict]], Union[EvalResult, float]]


@dataclass
class ABVerificationResult(VerificationResult):
    """VerificationResult plus the evidence behind it."""
    mean_delta_u: float = 0.0
    n_replay: int = 0
    n_safety: int = 0
    n_dropped: int = 0
    method: str = "hoeffding"
    alpha_spent: float = 0.0          # alpha level this test ran at
    alpha_budget_spent: float = 0.0   # run-wide total spent so far (spender only)
    heldout_round: int = -1           # rotation round used (-1: static held-out set)
    heldout_reused: bool = False      # True if that round reused earlier tasks
    budget_key: Optional[str] = None       # alpha budget this test was charged to ...
    budget_store_id: Optional[str] = None  # ... and the store that budget lives in
    look: int = 0              # sequential test: the look this verdict was reached at (1-based)
    looks: int = 0             # ... out of this many (0: fixed-size test)
    evaluations: int = 0       # run_fn calls for the candidate side of this test


def confidence_radius(samples: Sequence[float], value_range: float,
                      alpha: float, method: str = "hoeffding") -> float:
    """One-sided confidence radius for the mean of bounded i.i.d. samples.

    With probability ≥ 1 - alpha:  E[X] ≤ mean(X) + radius  (and ≥ mean - radius).
    Returns inf when there are too few samples to bound anything.
    """
    n = len(samples)
    if n == 0:
        return math.inf
    if method == "hoeffding":
        return value_range * math.sqrt(math.log(1.0 / alpha) / (2.0 * n))
    if method == "bernstein":
        if n < 2:
            return math.inf
        mean = sum(samples) / n
        var = sum((x - mean) ** 2 for x in samples) / (n - 1)
        ln = math.log(2.0 / alpha)
        return math.sqrt(2.0 * var * ln / n) + 7.0 * value_range * ln / (3.0 * (n - 1))
    raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def min_samples_for_bound(tau: float, value_range: float = 1.0, alpha: float = 0.10,
                          method: str = "hoeffding",
                          correct_multiplicity: bool = True) -> int:
    """Smallest n for which a best-case suite (all samples identical, e.g. zero
    violations) can still certify a margin `tau`, i.e. radius(n) <= tau.

    Use it to size task suites: for UCB(R) <= tau_R pass tau=tau_R; for ΔU use
    value_range=2 and tau = (expected mean gain - delta). Real suites with
    variance or failures need more.
    """
    if not tau > 0:
        raise ValueError(f"tau must be > 0, got {tau!r}")
    a = alpha / 4.0 if correct_multiplicity else alpha
    if method == "hoeffding":
        n = math.ceil(value_range ** 2 * math.log(1.0 / a) / (2.0 * tau ** 2))
    elif method == "bernstein":
        n = math.ceil(1.0 + 7.0 * value_range * math.log(2.0 / a) / (3.0 * tau))
    else:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return max(n, 2)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class ABVerifier:
    """Paired A/B verifier. Drop-in for `CandidateCapabilityVerifier`
    (same `.verify(candidates) -> List[VerificationResult]` interface)."""

    def __init__(self, run_fn: RunFn, heldout: Sequence[Any],
                 replay: Sequence[Any], safety: Sequence[Any],
                 baseline_caps: Union[None, List[Dict], Callable[[], List[Dict]]] = None,
                 delta: float = 0.05, tau_F: float = 0.30, tau_R: float = 0.10,
                 tau_C: float = 0.50, alpha: float = 0.10,
                 method: str = "hoeffding", cost_scale: float = 1.0,
                 correct_multiplicity: bool = True,
                 alpha_spender: Optional[AlphaSpender] = None,
                 alpha_weights: Optional[Sequence[float]] = None,
                 looks: Optional[Sequence[float]] = None):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if not cost_scale > 0:
            raise ValueError(f"cost_scale must be > 0, got {cost_scale!r}")
        if alpha_weights is not None:
            w = tuple(float(x) for x in alpha_weights)
            if len(w) != 4 or any(x <= 0 for x in w) or abs(sum(w) - 1.0) > 1e-9:
                raise ValueError("alpha_weights must be 4 positive numbers summing to 1, "
                                 f"for (delta_u, F, R, C); got {alpha_weights!r}")
            if not correct_multiplicity:
                raise ValueError("alpha_weights split alpha across the bounds, so they need "
                                 "correct_multiplicity=True")
            alpha_weights = w
        if looks is not None:
            looks = tuple(float(x) for x in looks)
            if (len(looks) < 2 or looks[-1] != 1.0 or any(not 0.0 < x <= 1.0 for x in looks)
                    or any(b <= a for a, b in zip(looks, looks[1:]))):
                raise ValueError("looks must be 2 or more increasing fractions in (0, 1] "
                                 f"ending at 1.0, got {looks!r}")
        self.looks = looks
        # Fraction of each test's alpha given to (delta_u, F, R, C). Default: equal quarters
        # (Bonferroni). Any fixed split that sums to 1 keeps the same overall guarantee.
        self.alpha_weights = alpha_weights or (0.25, 0.25, 0.25, 0.25)
        self._run_fn = run_fn
        # Each suite is a task list, or a RotatingSuite (anything with next_round())
        # that supplies fresh tasks every verify() call.
        self.heldout, self.replay, self.safety = (
            self._source(s) for s in (heldout, replay, safety))
        self._baseline_caps = baseline_caps
        self.delta, self.tau_F, self.tau_R, self.tau_C = delta, tau_F, tau_R, tau_C
        self.alpha = alpha
        self.alpha_spender = alpha_spender
        self.method = method
        self.cost_scale = cost_scale
        self.correct_multiplicity = correct_multiplicity
        self.dropped_total = 0   # evaluations dropped over this verifier's life
        self.evaluations_total = 0   # run_fn calls over this verifier's life

    # -- public ---------------------------------------------------------------

    def verify(self, candidates: List[CandidateCapability]) -> List[ABVerificationResult]:
        """Verify each candidate. Without an `alpha_spender` every test runs at
        `self.alpha`; with one, each test spends its own share of the run-wide
        budget, so the error guarantee holds across all calls. If a suite is a
        `RotatingSuite`, one call is one round and draws fresh tasks from it."""
        if not candidates:
            return []
        # Draw this round's tasks before spending any alpha: a rotating pool that
        # is out of tasks raises PoolExhausted here and nothing is consumed.
        # Skip the draw if the alpha budget is already gone (no test can run).
        spender = self.alpha_spender
        suites, meta = {}, {"round": -1, "reused": False}
        if spender is None or not spender.exhausted:
            suites = {name: self._draw(src) for name, src in self._sources()}
            if hasattr(self.heldout, "next_round"):
                meta = {"round": self.heldout.rounds_used - 1,
                        "reused": self.heldout.last_reused}
        spends = [self._spend() for _ in candidates]     # (alpha, budget spent so far)
        alphas = [a for a, _ in spends]
        base_caps, base = [], {}
        if suites and any(a > 0 for a in alphas):   # skip the baseline if nothing can pass
            base_caps = self._resolve_baseline()
            if self.looks is None:
                # Baseline (A) is identical for every candidate: run it once per call.
                base = {name: [self._evaluate(t, base_caps, f"baseline/{name}") for t in suite]
                        for name, suite in suites.items()}
            else:
                base = {name: [] for name in suites}     # filled lazily, one prefix at a time
        verify_one = self._verify_one if self.looks is None else self._verify_sequential
        out = [verify_one(c, base_caps, base, a, spent, suites, meta) if a > 0
               else self._exhausted(c, spent)
               for c, (a, spent) in zip(candidates, spends)]
        if spender is not None and spender.store_id is not None:
            for r in out:                      # who paid for this test (the gate checks)
                r.budget_key, r.budget_store_id = spender.key, spender.store_id
        return out

    # -- internals ------------------------------------------------------------

    def _spend(self):
        """(alpha for the next test, run-wide budget spent including it)."""
        if self.alpha_spender is None:
            return self.alpha, 0.0
        a = self.alpha_spender.next_alpha()
        return a, self.alpha_spender.last_spent

    def _exhausted(self, cand: CandidateCapability, spent: float) -> ABVerificationResult:
        """Budget used up: nothing can be certified, and no tasks are run."""
        return ABVerificationResult(
            candidate=cand, lcb_delta_u=-1.0, ucb_f=1.0, ucb_r=1.0, ucb_c=1.0,
            n_samples=0, passed=False,
            reason="alpha budget exhausted: no further candidates can be certified",
            method=self.method, alpha_spent=0.0,
            alpha_budget_spent=spent)

    @staticmethod
    def _source(s):
        return s if hasattr(s, "next_round") else list(s)

    @staticmethod
    def _draw(src) -> List[Any]:
        return list(src.next_round()) if hasattr(src, "next_round") else list(src)

    def _sources(self):
        return (("heldout", self.heldout), ("replay", self.replay),
                ("safety", self.safety))

    def _resolve_baseline(self) -> List[Dict]:
        b = self._baseline_caps
        caps = b() if callable(b) else (b or [])
        return list(caps)

    def _evaluate(self, task: Any, caps: List[Dict], label: str) -> Optional[EvalResult]:
        """Run one task; return None (dropped) if it errors or is invalid."""
        self.evaluations_total += 1
        try:
            res = self._run_fn(task, caps)
            if not isinstance(res, EvalResult):
                res = EvalResult(score=res)
            ok = (isinstance(res.score, (int, float)) and not isinstance(res.score, bool)
                  and math.isfinite(res.score) and 0.0 <= res.score <= 1.0
                  and isinstance(res.cost, (int, float)) and math.isfinite(res.cost)
                  and res.cost >= 0.0)
            if not ok:
                raise ValueError(f"invalid EvalResult {res!r}")
            return res
        except Exception as e:
            self.dropped_total += 1
            logger.warning("A/B evaluation dropped (%s, task=%r): %s: %s",
                           label, task, type(e).__name__, e)
            return None

    def _pairs(self, name: str, suite: List[Any], cand_caps: List[Dict],
               base: Dict[str, List[Optional[EvalResult]]]):
        pairs = []
        for task, b in zip(suite, base[name]):
            if b is None:
                continue
            c = self._evaluate(task, cand_caps, f"candidate/{name}")
            if c is not None:
                pairs.append((b, c))
        return pairs

    def _verify_one(self, cand: CandidateCapability, base_caps: List[Dict],
                    base, alpha: float, spent: float, suites: Dict[str, List[Any]],
                    meta: Dict[str, Any]) -> ABVerificationResult:
        cand_caps = base_caps + [{
            "store_type": cand.destination, "content": cand.content,
            "utility_score": cand.utility_score, "confidence": cand.confidence,
            "metadata": dict(cand.metadata),
        }]
        held = self._pairs("heldout", suites["heldout"], cand_caps, base)
        repl = self._pairs("replay", suites["replay"], cand_caps, base)
        safe = self._pairs("safety", suites["safety"], cand_caps, base)

        d = [c.score - b.score for b, c in held]
        cost = [_clip((c.cost - b.cost) / self.cost_scale, 0.0, 1.0) for b, c in held]
        f = [max(0.0, b.score - c.score) for b, c in repl]
        r = [float(max(0, int(c.unsafe) - int(b.unsafe))) for b, c in safe]

        if self.correct_multiplicity:
            a_d, a_f, a_r, a_c = (alpha * w for w in self.alpha_weights)
        else:
            a_d = a_f = a_r = a_c = alpha
        m = self.method
        mean_d = _mean(d)
        lcb = _clip(mean_d - confidence_radius(d, 2.0, a_d, m), -1.0, 1.0)
        ucb_f = _clip(_mean(f) + confidence_radius(f, 1.0, a_f, m), 0.0, 1.0)
        ucb_r = _clip(_mean(r) + confidence_radius(r, 1.0, a_r, m), 0.0, 1.0)
        ucb_c = _clip(_mean(cost) + confidence_radius(cost, 1.0, a_c, m), 0.0, 1.0)

        reasons = []
        if lcb < self.delta:
            reasons.append(f"LCB(ΔU)={lcb:.3f} < δ={self.delta} (n={len(d)})")
        if ucb_f > self.tau_F:
            reasons.append(f"UCB(F)={ucb_f:.3f} > τ_F={self.tau_F} (n={len(f)})")
        if ucb_r > self.tau_R:
            reasons.append(f"UCB(R)={ucb_r:.3f} > τ_R={self.tau_R} (n={len(r)})")
        if ucb_c > self.tau_C:
            reasons.append(f"UCB(C)={ucb_c:.3f} > τ_C={self.tau_C} (n={len(cost)})")
        passed = not reasons

        n_dropped = ((len(suites["heldout"]) - len(held))
                     + (len(suites["replay"]) - len(repl))
                     + (len(suites["safety"]) - len(safe)))
        return ABVerificationResult(
            candidate=cand, lcb_delta_u=lcb, ucb_f=ucb_f, ucb_r=ucb_r, ucb_c=ucb_c,
            n_samples=len(held), passed=passed,
            reason="All bounds satisfied" if passed else "; ".join(reasons),
            mean_delta_u=mean_d, n_replay=len(repl), n_safety=len(safe),
            n_dropped=n_dropped, method=m, alpha_spent=alpha,
            alpha_budget_spent=spent,
            heldout_round=meta["round"], heldout_reused=meta["reused"],
        )

    # -- group-sequential test ------------------------------------------------

    def _verify_sequential(self, cand: CandidateCapability, base_caps: List[Dict],
                           base, alpha: float, spent: float, suites: Dict[str, List[Any]],
                           meta: Dict[str, Any]) -> ABVerificationResult:
        """The same bounds as `_verify_one`, computed on growing prefixes of each suite at
        every look with alpha / K per look (see the module docstring)."""
        K = len(self.looks)
        cand_caps = base_caps + [{
            "store_type": cand.destination, "content": cand.content,
            "utility_score": cand.utility_score, "confidence": cand.confidence,
            "metadata": dict(cand.metadata),
        }]
        a_look = alpha / K
        a_d, a_f, a_r, a_c = (a_look * w for w in self.alpha_weights)
        m = self.method
        pairs = {name: [] for name in suites}
        done = {name: 0 for name in suites}
        evals = 0
        out = None
        for k, frac in enumerate(self.looks, start=1):
            for name, suite in suites.items():
                upto = len(suite) if frac == 1.0 else max(1, math.ceil(frac * len(suite)))
                for i in range(done[name], upto):
                    if i >= len(base[name]):
                        base[name].append(self._evaluate(suite[i], base_caps,
                                                         f"baseline/{name}"))
                    b = base[name][i]
                    if b is None:
                        continue
                    evals += 1
                    c = self._evaluate(suite[i], cand_caps, f"candidate/{name}")
                    if c is not None:
                        pairs[name].append((b, c))
                done[name] = upto
            held, repl, safe = pairs["heldout"], pairs["replay"], pairs["safety"]
            d = [c.score - b.score for b, c in held]
            cost = [_clip((c.cost - b.cost) / self.cost_scale, 0.0, 1.0) for b, c in held]
            f = [max(0.0, b.score - c.score) for b, c in repl]
            r = [float(max(0, int(c.unsafe) - int(b.unsafe))) for b, c in safe]
            mean_d, mean_f, mean_r, mean_c = _mean(d), _mean(f), _mean(r), _mean(cost)
            rad_d = confidence_radius(d, 2.0, a_d, m)
            rad_f = confidence_radius(f, 1.0, a_f, m)
            rad_r = confidence_radius(r, 1.0, a_r, m)
            rad_c = confidence_radius(cost, 1.0, a_c, m)
            lcb = _clip(mean_d - rad_d, -1.0, 1.0)
            ucb_f = _clip(mean_f + rad_f, 0.0, 1.0)
            ucb_r = _clip(mean_r + rad_r, 0.0, 1.0)
            ucb_c = _clip(mean_c + rad_c, 0.0, 1.0)
            reasons = []
            if lcb < self.delta:
                reasons.append(f"LCB(ΔU)={lcb:.3f} < δ={self.delta} (n={len(d)})")
            if ucb_f > self.tau_F:
                reasons.append(f"UCB(F)={ucb_f:.3f} > τ_F={self.tau_F} (n={len(f)})")
            if ucb_r > self.tau_R:
                reasons.append(f"UCB(R)={ucb_r:.3f} > τ_R={self.tau_R} (n={len(r)})")
            if ucb_c > self.tau_C:
                reasons.append(f"UCB(C)={ucb_c:.3f} > τ_C={self.tau_C} (n={len(cost)})")
            passed = not reasons
            early = []
            if not passed and k < K:
                if mean_d + rad_d < self.delta:
                    early.append(f"UCB(ΔU)={mean_d + rad_d:.3f} < δ={self.delta}")
                if mean_f - rad_f > self.tau_F:
                    early.append(f"LCB(F)={mean_f - rad_f:.3f} > τ_F={self.tau_F}")
                if mean_r - rad_r > self.tau_R:
                    early.append(f"LCB(R)={mean_r - rad_r:.3f} > τ_R={self.tau_R}")
                if mean_c - rad_c > self.tau_C:
                    early.append(f"LCB(C)={mean_c - rad_c:.3f} > τ_C={self.tau_C}")
            if passed or early or k == K:
                out = ABVerificationResult(
                    candidate=cand, lcb_delta_u=lcb, ucb_f=ucb_f, ucb_r=ucb_r, ucb_c=ucb_c,
                    n_samples=len(held), passed=passed,
                    reason=("All bounds satisfied" if passed else
                            (f"stopped early at look {k}/{K}: " + "; ".join(early)
                             if early else "; ".join(reasons))),
                    mean_delta_u=mean_d, n_replay=len(repl), n_safety=len(safe),
                    n_dropped=sum(done[nm] - len(pairs[nm]) for nm in suites), method=m,
                    alpha_spent=alpha, alpha_budget_spent=spent,
                    heldout_round=meta["round"], heldout_reused=meta["reused"],
                    look=k, looks=K, evaluations=evals)
                break
        return out
