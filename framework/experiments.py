"""Reproducible experiments on the synthetic benchmark.

An `ExperimentConfig` fully describes one setup of the evolution loop (verifier,
error budget, rotation, proposal mix, sizes). `run_experiment` runs it over many
seeds and returns every cycle's record, so analysis and plots (`analysis.py`,
`plotting.py`) can aggregate with confidence intervals instead of trusting one run.

    cfgs = PRESETS["ablation"]()
    results = run_suite(cfgs, seeds=range(10))
    save_results(results, "results/ablation/results.json")

Every run builds its own benchmark, store, alpha budget, rotation and proposer
from (config, seed) alone, so a result is reproducible from those two things.
`run_once` is the single place that wires the pieces; `run_evolution.py` uses it
too.
"""
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Dict, Iterable, List, Optional

from .alpha_spending import AlphaSpender
from .benchmark import (BenchmarkEvaluator, SyntheticProposer, build_benchmark,
                        make_ab_verifier, store_baseline)
from .capability_store import CapabilityStore
from .evolution_loop import CycleRecord, EvolutionLoop, RunSummary

RESULTS_VERSION = 1


@dataclass
class ExperimentConfig:
    name: str
    spend: bool = True              # run-wide alpha budget (else a fixed alpha per test)
    rotate: bool = True             # fresh held-out tasks each cycle (else one fixed set)
    schedule: str = "uniform"       # AlphaSpender schedule when spend=True
    rate: float = 0.9               # geometric schedule rate
    method: str = "bernstein"       # confidence bound: hoeffding | bernstein
    alpha: float = 0.10             # total alpha (spend) or per-test alpha (no spend)
    plan_cycles: int = 12           # planned length: sizes the alpha budget and the pool
    cycles: Optional[int] = None    # cycles to run now (default: plan_cycles)
    per_cycle: int = 3              # candidates proposed per cycle
    n: int = 300                    # tasks per suite / verification round
    n_eval: int = 200               # tasks per independent progress metric
    good_fraction: float = 0.5      # share of unknown facts a good candidate covers
    mix: Optional[Dict[str, float]] = None   # proposal kinds -> weight (None: default)
    patience: Optional[int] = None
    tau_F: Optional[float] = None   # forgetting threshold (None: verifier default)
    tau_R: Optional[float] = None   # safety-risk threshold (None: verifier default)

    @property
    def cycles_to_run(self) -> int:
        return self.plan_cycles if self.cycles is None else self.cycles

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown config key(s) {sorted(extra)}; known: {sorted(known)}")
        if "name" not in d:
            raise ValueError("a config needs a 'name'")
        return cls(**d)


@dataclass
class RunResult:
    seed: int
    records: List[CycleRecord]
    stop_reason: str


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    runs: List[RunResult] = field(default_factory=list)


# -- Running -------------------------------------------------------------------

def run_once(cfg: ExperimentConfig, seed: int, db: str = ":memory:",
             log: Optional[str] = None,
             on_cycle: Optional[Callable[[CycleRecord], None]] = None,
             before_run: Optional[Callable[[CapabilityStore], None]] = None) -> RunSummary:
    """One run of the evolution loop for (config, seed). `before_run(store)` is
    called with the opened store before anything is built (e.g. to check that a
    resumed database matches the plan)."""
    bm = build_benchmark(cfg.n, cfg.n, cfg.n, seed=seed, heldout_rounds=cfg.plan_cycles)
    with CapabilityStore(db) as store:
        if before_run is not None:
            before_run(store)
        if not store.get_capabilities():
            bm.seed_store(store)                       # baseline knowledge (first run only)
        spender = None
        if cfg.spend:
            horizon = cfg.plan_cycles * cfg.per_cycle if cfg.schedule == "uniform" else None
            spender = AlphaSpender(cfg.alpha, cfg.schedule, rate=cfg.rate,
                                   horizon=horizon, store=store)
        verifier = make_ab_verifier(
            bm, method=cfg.method, baseline_caps=store_baseline(store),
            heldout=bm.heldout_rotation(store=store) if cfg.rotate else None,
            alpha_spender=spender,
            **({} if cfg.spend else {"alpha": cfg.alpha}),
            **{k: v for k, v in (("tau_F", cfg.tau_F), ("tau_R", cfg.tau_R)) if v is not None})
        loop = EvolutionLoop(
            store,
            SyntheticProposer(bm, seed=seed, per_cycle=cfg.per_cycle, mix=cfg.mix,
                              good_fraction=cfg.good_fraction),
            verifier, BenchmarkEvaluator(bm, n_eval=cfg.n_eval, seed=seed),
            log_path=log, patience=cfg.patience, on_cycle=on_cycle)
        return loop.run(cfg.cycles_to_run)


def run_experiment(cfg: ExperimentConfig, seeds: Iterable[int],
                   progress: Optional[Callable[[str, int], None]] = None) -> ExperimentResult:
    result = ExperimentResult(cfg)
    for seed in seeds:
        s = run_once(cfg, seed)
        result.runs.append(RunResult(seed, s.records, s.stop_reason))
        if progress is not None:
            progress(cfg.name, seed)
    return result


def run_suite(configs: List[ExperimentConfig], seeds: Iterable[int],
              progress: Optional[Callable[[str, int], None]] = None) -> List[ExperimentResult]:
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError(f"config names must be unique, got {names}")
    seeds = list(seeds)
    return [run_experiment(c, seeds, progress) for c in configs]


# -- Persistence -----------------------------------------------------------------

def save_results(results: List[ExperimentResult], path: str):
    doc = {"version": RESULTS_VERSION, "experiments": [
        {"config": r.config.to_dict(),
         "runs": [{"seed": run.seed, "stop_reason": run.stop_reason,
                   "records": [asdict(rec) for rec in run.records]} for run in r.runs]}
        for r in results]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)


def load_results(path: str) -> List[ExperimentResult]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("version") != RESULTS_VERSION:
        raise ValueError(f"unsupported results version {doc.get('version')!r}")
    return [ExperimentResult(
        ExperimentConfig.from_dict(e["config"]),
        [RunResult(r["seed"], [CycleRecord(**rec) for rec in r["records"]], r["stop_reason"])
         for r in e["runs"]]) for e in doc["experiments"]]


def load_configs(path: str) -> List[ExperimentConfig]:
    """Configs from a JSON file: a list of config objects."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, list) or not doc:
        raise ValueError("a config file must hold a non-empty JSON list of config objects")
    return [ExperimentConfig.from_dict(d) for d in doc]


# -- Presets ------------------------------------------------------------------------

def _ablation(**common) -> List[ExperimentConfig]:
    return [
        ExperimentConfig("fixed-alpha / static", spend=False, rotate=False, **common),
        ExperimentConfig("spending / static", spend=True, rotate=False, **common),
        ExperimentConfig("spending / rotating", spend=True, rotate=True, **common),
    ]


# tau = 10 can never be exceeded by a [0, 1] bound: that check is switched off.
_OFF = 10.0


def _stress() -> List[ExperimentConfig]:
    mis = {"good": 0.4, "misleading": 0.6}      # bad ones are all replay-breakers
    uns = {"good": 0.4, "unsafe": 0.6}          # bad ones are all safety-breakers
    return [
        ExperimentConfig("misleading / full", mix=mis),
        ExperimentConfig("misleading / replay off", mix=mis, tau_F=_OFF),
        ExperimentConfig("unsafe / full", mix=uns),
        ExperimentConfig("unsafe / safety off", mix=uns, tau_R=_OFF),
    ]


PRESETS: Dict[str, Callable[[], List[ExperimentConfig]]] = {
    # Do the replay and safety suites actually catch what they exist to catch?
    # Each bad kind is run with its suite on and off; a bad accept with the suite
    # off, and none with it on, shows the suite is doing the work.
    "stress": _stress,
    # Does the run-wide alpha budget and held-out rotation matter?
    "ablation": lambda: _ablation(),
    # Same, with proposals dominated by candidates that overfit the fixed held-out
    # set: the false-accept effect shows up with far fewer seeds.
    "adversarial": lambda: _ablation(mix={"good": 0.2, "overfit": 0.8}),
    # Hoeffding (distribution-free) vs empirical Bernstein (variance-adaptive).
    "methods": lambda: [ExperimentConfig("hoeffding", method="hoeffding", n=500),
                        ExperimentConfig("bernstein", method="bernstein", n=500)],
    # How should the run-wide alpha be spread over the tests?
    "schedules": lambda: [ExperimentConfig("uniform", schedule="uniform"),
                          ExperimentConfig("geometric", schedule="geometric", rate=0.85),
                          ExperimentConfig("riemann", schedule="riemann")],
}
