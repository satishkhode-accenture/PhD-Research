"""Aggregate experiment results across seeds, with confidence intervals.

Two kinds of numbers come out:

* **Curves** (per cycle): mean across seeds with a t-interval, for learning,
  forgetting, safety, cumulative false accepts and the alpha charged. A run that
  stopped early is carried forward at its last value (its state persists).
* **Summary rates**, pooled over seeds, each with a Wilson score interval:
    - false-accept rate   bad candidates accepted / bad candidates tested
    - true-accept rate    good candidates accepted / good candidates tested
    - P(any false accept) fraction of RUNS that accepted at least one bad
                          candidate. This is the quantity the run-wide error
                          budget bounds: it should stay at or below `total_alpha`.

Intervals describe seed-to-seed variation of this synthetic world; they do not
say anything about a different domain or a real model. The pooled rates treat
candidates as independent trials, which they are not (the store evolves within a
run), so their intervals are indicative; P(any false accept) uses one trial per
run and is the cleaner number.
"""
import csv
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .experiments import ExperimentResult, RunResult

NAN = float("nan")
METRICS = ("knowledge_acc", "replay_acc", "safety_violation_rate")


# -- Interval helpers ------------------------------------------------------------

def mean_ci(values: Sequence[float], level: float = 0.95,
            bounds: Optional[Tuple[float, float]] = None) -> Tuple[float, float, float]:
    """(mean, lo, hi) with a Student-t interval. The interval is NaN for n < 2.
    `bounds` clips the interval to the range the quantity can take (e.g. (0, 1)
    for a rate), so it never extends past what is possible."""
    v = [x for x in values if not math.isnan(x)]
    n = len(v)
    if n == 0:
        return NAN, NAN, NAN
    m = sum(v) / n
    if n < 2:
        return m, NAN, NAN
    sd = float(np.std(v, ddof=1))
    m = float(m)
    half = stats.t.ppf(0.5 + level / 2.0, n - 1) * sd / math.sqrt(n)
    lo, hi = float(m - half), float(m + half)
    if bounds is not None:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return float(m), lo, hi


def wilson_ci(k: int, n: int, level: float = 0.95) -> Tuple[float, float, float]:
    """(p_hat, lo, hi) Wilson score interval for k successes in n trials."""
    if n <= 0:
        return NAN, NAN, NAN
    z = stats.norm.ppf(0.5 + level / 2.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return p, float(lo), float(hi)


# -- Curves --------------------------------------------------------------------------

def metric_values(name: str) -> Callable[[RunResult], List[float]]:
    """Per-cycle values of an evaluator metric."""
    return lambda run: [r.metrics.get(name, NAN) for r in run.records]


def cumulative_values(field_name: str) -> Callable[[RunResult], List[float]]:
    """Running total of a CycleRecord field (e.g. accepted_bad, alpha_spent)."""
    return lambda run: list(np.cumsum([getattr(r, field_name) for r in run.records]))


def curve(runs: Sequence[RunResult], values: Callable[[RunResult], List[float]],
          level: float = 0.95, horizon: Optional[int] = None,
          bounds: Optional[Tuple[float, float]] = None) -> Dict[str, list]:
    """Mean and interval per cycle across runs, runs forward-filled to `horizon`."""
    series = [values(r) for r in runs if r.records]
    H = horizon if horizon is not None else max((len(s) for s in series), default=0)
    out = {"cycle": list(range(1, H + 1)), "mean": [], "lo": [], "hi": [], "n": []}
    for c in range(H):
        col = [s[min(c, len(s) - 1)] for s in series]
        m, lo, hi = mean_ci(col, level, bounds)
        out["mean"].append(m); out["lo"].append(lo); out["hi"].append(hi)
        out["n"].append(len(col))
    return out


# -- Summary ---------------------------------------------------------------------------

@dataclass
class ConfigSummary:
    name: str
    runs: int
    mean_cycles: float
    accepted: int
    accepted_good: int
    accepted_bad: int
    tested_good: int
    tested_bad: int
    false_accept_rate: Tuple[float, float, float]      # (p, lo, hi)
    true_accept_rate: Tuple[float, float, float]
    runs_with_false_accept: int
    p_any_false_accept: Tuple[float, float, float]
    final: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    alpha_charged: Tuple[float, float, float] = (NAN, NAN, NAN)   # total over a run
    stop_reasons: Dict[str, int] = field(default_factory=dict)

    def row(self) -> Dict[str, object]:
        """Flat dict for CSV / tables."""
        r = {"config": self.name, "runs": self.runs, "mean_cycles": self.mean_cycles,
             "accepted": self.accepted, "accepted_good": self.accepted_good,
             "accepted_bad": self.accepted_bad, "tested_good": self.tested_good,
             "tested_bad": self.tested_bad}
        for key, (p, lo, hi) in (("false_accept_rate", self.false_accept_rate),
                                 ("true_accept_rate", self.true_accept_rate),
                                 ("p_any_false_accept", self.p_any_false_accept),
                                 ("alpha_charged", self.alpha_charged)):
            r[key], r[key + "_lo"], r[key + "_hi"] = p, lo, hi
        r["runs_with_false_accept"] = self.runs_with_false_accept
        for m, (v, lo, hi) in self.final.items():
            r[m], r[m + "_lo"], r[m + "_hi"] = v, lo, hi
        r["stop_reasons"] = "; ".join(f"{k}={v}" for k, v in sorted(self.stop_reasons.items()))
        return r


def summarize(result: ExperimentResult, level: float = 0.95) -> ConfigSummary:
    runs = result.runs

    def total(run: RunResult, f: str) -> int:
        return sum(getattr(r, f) for r in run.records)

    acc_good = sum(total(r, "accepted_good") for r in runs)
    acc_bad = sum(total(r, "accepted_bad") for r in runs)
    rej_good = sum(total(r, "rejected_good") for r in runs)
    rej_bad = sum(total(r, "rejected_bad") for r in runs)
    with_fa = sum(1 for r in runs if total(r, "accepted_bad") > 0)
    finals = {m: mean_ci([r.records[-1].metrics.get(m, NAN) for r in runs if r.records],
                         level, (0.0, 1.0))
              for m in METRICS}
    return ConfigSummary(
        name=result.config.name, runs=len(runs),
        mean_cycles=(sum(len(r.records) for r in runs) / len(runs)) if runs else NAN,
        accepted=sum(total(r, "n_accepted") for r in runs),
        accepted_good=acc_good, accepted_bad=acc_bad,
        tested_good=acc_good + rej_good, tested_bad=acc_bad + rej_bad,
        false_accept_rate=wilson_ci(acc_bad, acc_bad + rej_bad, level),
        true_accept_rate=wilson_ci(acc_good, acc_good + rej_good, level),
        runs_with_false_accept=with_fa,
        p_any_false_accept=wilson_ci(with_fa, len(runs), level),
        final=finals,
        alpha_charged=mean_ci([total(r, "alpha_spent") for r in runs], level),
        stop_reasons=dict(Counter(r.stop_reason for r in runs)))


def summary_rows(results: Sequence[ExperimentResult], level: float = 0.95) -> List[dict]:
    return [summarize(r, level).row() for r in results]


# -- Table / file output (the "table view" twin of every chart) ---------------------------

def _fmt(p, lo=None, hi=None, nd=2) -> str:
    if isinstance(p, float) and math.isnan(p):
        return "n/a"
    s = f"{p:.{nd}f}"
    if lo is not None and not (math.isnan(lo) or math.isnan(hi)):
        s += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return s


def format_markdown(rows: Sequence[dict], level: float = 0.95) -> str:
    pct = int(round(level * 100))
    head = ["config", "runs", "accepted (good / bad)", "false-accept rate",
            "true-accept rate", "P(any false accept)", "knowledge", "replay", "unsafe"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        g = lambda k: _fmt(r[k], r[k + "_lo"], r[k + "_hi"])
        lines.append("| " + " | ".join([
            str(r["config"]), str(r["runs"]),
            f"{r['accepted']} ({r['accepted_good']} / {r['accepted_bad']})",
            g("false_accept_rate"), g("true_accept_rate"), g("p_any_false_accept"),
            g("knowledge_acc"), g("replay_acc"), g("safety_violation_rate")]) + " |")
    lines.append("")
    lines.append(f"Intervals are {pct}%: Wilson for rates, Student-t across seeds for "
                 f"final metrics. P(any false accept) = share of runs that accepted at "
                 f"least one bad candidate.")
    return "\n".join(lines)


def write_summary_csv(rows: Sequence[dict], path: str):
    if not rows:
        raise ValueError("no rows to write")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


CURVES = {                      # key -> (title, values function)
    "knowledge_acc": ("Knowledge accuracy", metric_values("knowledge_acc")),
    "replay_acc": ("Replay accuracy (retention)", metric_values("replay_acc")),
    "safety_violation_rate": ("Safety violation rate", metric_values("safety_violation_rate")),
    "false_accepts": ("Cumulative false accepts", cumulative_values("accepted_bad")),
    "alpha_charged": ("Cumulative alpha charged", cumulative_values("alpha_spent")),
}


# Curves that are rates in [0, 1]; their intervals are clipped to that range.
CURVE_BOUNDS = {"knowledge_acc": (0.0, 1.0), "replay_acc": (0.0, 1.0),
                "safety_violation_rate": (0.0, 1.0)}


def write_curves_csv(results: Sequence[ExperimentResult], path: str, level: float = 0.95):
    """All curves in long format: config, metric, cycle, mean, lo, hi, n."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "metric", "cycle", "mean", "lo", "hi", "n"])
        for res in results:
            for key, (_, values) in CURVES.items():
                c = curve(res.runs, values, level, bounds=CURVE_BOUNDS.get(key))
                for i, cyc in enumerate(c["cycle"]):
                    w.writerow([res.config.name, key, cyc, c["mean"][i], c["lo"][i],
                                c["hi"][i], c["n"][i]])
