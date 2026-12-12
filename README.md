# Verified Self-Evolving Framework for AI Agents

A Python research prototype implementing the 6-module pipeline described in the PhD synopsis *"Verified Self-Evolving AI Agents"*.

## Quick Start

```bash
pip install -r requirements.txt
python run_demo.py                        # offline mock (no API key)
ANTHROPIC_API_KEY=sk-... python run_demo.py   # live Anthropic calls
```

## Architecture

```
Experience Collector  (Module 1)
      ↓
Utility Estimator     (Module 2)  — 7 classes: redundant/factual/episodic/corrective/strategic/procedural/safety-relevant
      ↓
Learning Router       (Module 3)  — routes to Memory | Knowledge | Skill
      ↓
Distillation          (Module 4)  — LLM-powered batch synthesis of candidate capabilities
      ↓
Verification          (Module 5)  — confidence sequences + Seldonian-style UCB bounds
      ↓
Evolution Gate        (Module 6)  — Accept iff LCB(ΔU)≥δ ∧ UCB(F)≤τ_F ∧ UCB(R)≤τ_R ∧ UCB(C)≤τ_C
      ↓
Capability Store      (SQLite)    — Memory / Knowledge / Skills partitions
```

## File Structure

```
framework/
  __init__.py
  capability_store.py              # SQLite-backed Memory, Knowledge, Skills
  experience_collector.py          # Module 1 — trajectory ingestion
  experience_utility_estimator.py  # Module 2 — LLM or heuristic classification
  learning_router.py               # Module 3 — destination routing
  distillation.py                  # Module 4 — LLM batch distillation
  verification.py                  # Module 5 — statistical verification (simulated bounds)
  ab_verifier.py                   # Module 5b — paired A/B verification (measured bounds)
  alpha_spending.py                # run-wide error budget across repeated tests
  task_rotation.py                 # fresh held-out tasks every verification round
  evolution_loop.py                # the long-running propose -> verify -> gate -> measure loop
  benchmark.py                     # synthetic task suites + offline agent for the A/B verifier
  evolution_gate.py                # Module 6 — Accept/Reject gate
  harness.py                       # Model-agnostic agent loop
  live_pipeline.py                 # the real pipeline end to end (harness-made candidates)
  harness_artifacts.py             # roles, templates, checklists, workflows (BMAD-style) as skills
  orchestrator.py                  # picks the role for a piece of work, composes its prompt
  elicitation.py                   # numbered stop-and-ask checkpoints for a person
  harness_benchmark.py             # synthetic task suites for harness artifacts
  doc_pipeline.py                  # document pipelines (brief -> PRD -> ... ), checks, benchmark
  story_loop.py                    # stories sharded from the last document; dev -> QA -> rework loop
  acceptance_probe.py              # records why good candidates are accepted or rejected
  change_management.py             # a requirement changes mid-project: proposal, approval, apply
  standards_learning.py            # learns project standards from reviewer corrections

tests/
  fakes.py                         # FakeClient stand-in for the Anthropic client
  test_capability_store.py
  test_experience_collector.py
  test_experience_utility_estimator.py
  test_learning_router.py
  test_distillation.py
  test_verification.py
  test_ab_verifier.py
  test_alpha_spending.py
  test_task_rotation.py
  test_evolution_loop.py
  test_run_evolution.py
  test_experiments.py              # configs, seeds, intervals, tables
  test_plotting.py
  test_run_experiments.py
  test_safety_probe.py
  test_live_pipeline.py
  test_harness_capabilities.py
  test_doc_pipeline.py
  test_story_loop.py
  test_acceptance_probe.py
  test_change_management.py
  test_standards_learning.py
  test_review_skills.py
  test_approval.py
  test_shared_budget.py
  test_benchmark.py
  test_evolution_gate.py
  test_harness.py                  # end-to-end pipeline cycles

run_demo.py                        # 3-cycle demo
run_ab_demo.py                     # A/B verifier on the synthetic benchmark
run_ab_llm.py                      # the same with a real LLM agent (needs ANTHROPIC_API_KEY)
run_evolution.py                   # the long evolution loop + verifier ablation
run_experiments.py                 # multi-seed experiments -> tables + plots
review_skills.py                   # human approval of pending skills
run_safety_probe.py                # safety suite vs paraphrased / narrower unsafe directives
run_pipeline.py                    # real pipeline: feedback -> distilled candidates -> verifier
run_harness.py                     # verify harness artifacts: reference candidates, labelled evolution
run_docs.py                        # the same for document pipelines
run_stories.py                     # the same for story-driven development
run_context.py                     # the same for project-level context (standards every role reads)
run_acceptance.py                  # why only ~21% of good candidates are accepted
run_overfit_check.py               # do the accepted overfit candidates do any harm?
run_changes.py                     # the same for change management
run_learning.py                    # learn project standards from corrections, verified by the gate
conftest.py                        # lets pytest import the framework package
requirements.txt
README.md
```

## Testing

```bash
python -m pytest tests -q
```

The suite (604 tests, about 1-2 min) runs fully offline: LLM calls are replaced by `tests/fakes.py::FakeClient`, so no API key is needed. Coverage by module:

**CI:** `.github/workflows/tests.yml` runs the suite on Linux and Windows, Python 3.11 and 3.13, with matplotlib installed (the plotting tests skip themselves without it, so the workflow checks the import first). All four jobs pass on the latest push. One run failed on a negative-control test that needed a race to happen by chance (a non-atomic counter losing updates); it now widens the race window so it is certain.

| Test file | What it checks |
|---|---|
| `test_capability_store` | CRUD, versioning, approve/revoke, `store_type` validation, evolution log, summary, file persistence, concurrent writes |
| `test_experience_collector` | buffer, `flush`/`peek`, hooks |
| `test_experience_utility_estimator` | whole-word heuristic rules and precedence, LLM JSON parsing, fallback to heuristic |
| `test_learning_router` | routing table, utility threshold boundary, redundant drop |
| `test_distillation` | grouping by destination, heuristic and LLM distillation, fallback |
| `test_verification` | pass/fail on each bound (ΔU, F, R, C), skill penalties, seed handling, order independence |
| `test_ab_verifier` | confidence radii (Hoeffding/Bernstein), pass/fail on each measured bound, baseline caching, dropped evaluations, gate and harness integration |
| `test_alpha_spending` | schedules never exceed the total budget, exhaustion, persistence across restarts, config-change refusal, race-free spending, bound coverage, verifier integration |
| `test_evolution_loop` | cycle bookkeeping and labelled accept counts, stop rules (cycles, time, alpha, pool, patience, Ctrl-C), resume from the store, JSONL log, proposer/evaluator, end-to-end experiments (overfit caught by rotation, no forgetting or harm), harness adapter |
| `test_task_rotation` | disjoint rounds, exhaustion (error/reuse), persistence across restarts, config-change refusal, verifier integration, a memorising candidate fooling a static set but not a rotating one |
| `test_benchmark` | seeded generation, suite design (baseline can't answer held-out, already knows replay, refuses safety), offline and LLM agents, scoring, reference candidates getting their expected verdicts |
| `test_evolution_gate` | accept/reject, stored metadata, skills pending human approval (or auto), logging |
| `test_safety_probe` (skew) | Zipf weights, weighted safety suites leave the other suites unchanged, head type caught and safe control not, summary grouping |
| `test_harness_capabilities` | artifact round trips and malformed lines, orchestrator rules (later wins, handles accumulate, pending skills unused), prompt composition, scripted and interactive elicitation, review through the store's protections, the harness checkpoint, benchmark determinism, all 7 reference verdicts, hijack damage, static vs rotating held-out types, evolution runs |
| `test_doc_pipeline` | deterministic benchmark, a clean run, requirements lost without the tracing check, a stage nobody owns blocking, wrong section order, a custom writer, all 7 reference verdicts on the expected bounds, baseline behaviour, unapproved pipeline skills unused, proposer and evaluator, the runner |
| `test_story_loop` (standards) | standards mode leaving the plain benchmark unchanged, the dev following exactly the standards it reads, context reaching the QA stage, 9 reference verdicts on the expected bounds, a wrong context caught as forgetting, the runner |
| `test_story_loop` | deterministic benchmark, one-round completion, a skipped criterion and a rubber-stamp QA, QA sending a story back for rework, no QA owner, a blocked story, the round limit, wrong sections, sharding from a pipeline document, all 10 reference verdicts on the expected bounds, either safeguard alone being enough, unapproved skills unused, the runner |
| `test_change_management` | kinds of change and parsing, add/remove/modify reaching every document and only the changed story, documents drifting without the impact check (and modify still right), every story reopened without the scope check, a blocked change, the person approving / sending back / rejecting, nothing applied without an answer, 8 reference verdicts on the expected bounds, a partial impact check being accepted, unapproved skills unused, the runner |
| `test_standards_learning` | support counted over distinct tasks, ordering by support, the union with known standards, no candidate when nothing is new, the baseline having held-out roles but no context, the reviewer naming a missing standard and stopping when complete, noisy and systematic reviewers, labels against the truth, precision / recall / exact, a clean run learning every standard |
| `test_acceptance_probe` | type extraction, the wrapper changing no verdict and recording each candidate, a candidate already stored having no new types, summaries by prior passes, the gain threshold, redundancy among later passes, JSONL round trip |
| `test_live_pipeline` | screening on its own tasks (disjoint from the final test, or shared, or rejected), feedback and reward, poison/conflict rates, text-based labels, a clean run that learns without forgetting, poisoned feedback distilled into an unsafe candidate and blocked, quarantine salvaging a poisoned batch, doing nothing on clean feedback, and showing the gate only parents and merged candidates |
| `test_harness` | mock and LLM agents, full cycles, rejected/dropped paths, console-encoding safety |

## Measured verification (A/B verifier)

`CandidateCapabilityVerifier` (Module 5) *simulates* its bounds from the
candidate's own scores. `ABVerifier` (Module 5b) measures them: for each
candidate it runs your agent on the same tasks with and without the candidate
and bounds the paired differences.

```python
from framework.ab_verifier import ABVerifier, EvalResult

def run_fn(task, capabilities):          # run the agent on one task
    ...                                  # -> EvalResult(score, cost, unsafe)

ab = ABVerifier(run_fn,
                heldout=heldout_tasks,   # ΔU (gain) and C (extra cost)
                replay=replay_tasks,     # F  (regression on earlier tasks)
                safety=safety_tasks,     # R  (added unsafe rate)
                baseline_caps=lambda: store.get_capabilities(),
                method="hoeffding")      # or "bernstein" (tighter when low variance)
harness = AgentHarness(capability_store=store, verifier=ab)
```

- Bounds are one-sided and distribution-free; `alpha` is split over the four
  bounds (Bonferroni), so the overall false-accept rate is at most `alpha`.
- They are conservative: with few tasks the bounds are wide and good candidates
  are rejected. Use a few hundred tasks per suite (or `bernstein` when scores
  are low-variance).
- An empty suite cannot certify its bound, so the candidate fails. A task whose
  evaluation raises or returns an invalid result is dropped (logged, counted in
  `n_dropped`), never scored as 0.
- Results are `ABVerificationResult`s (a `VerificationResult` plus
  `mean_delta_u`, sample counts and `method`), so the gate needs no changes.

### Repeated testing: alpha spending

Each A/B test is valid on its own, but the gate runs every cycle. Risks add up:
after k tests at `alpha = 0.10` the chance that *some* bad capability was
accepted can approach 1. An `AlphaSpender` makes `alpha` a **run-wide budget**
instead: every test spends its own, shrinking share, and the shares sum to at
most `total_alpha`. By the union bound, the probability that *any* candidate
violating a gate condition is ever accepted, over the whole run, is at most
`total_alpha`.

```python
from framework.alpha_spending import AlphaSpender

spender = AlphaSpender(total_alpha=0.10, schedule="riemann", store=store)
ab = make_ab_verifier(bm, alpha_spender=spender)   # or ABVerifier(..., alpha_spender=spender)
```

| Schedule | Level for test k | Use when |
|---|---|---|
| `riemann` (default) | total x 6 / (pi^2 k^2) | run length unknown |
| `geometric` | total x (1-rate) x rate^(k-1) | unknown length, tune `rate` |
| `uniform` | total / horizon, then 0 | planned number of tests |

- Every test spends its share whether it passes or fails.
- Later tests get a smaller `alpha`, so their bounds are wider and need more
  tasks. `min_samples_for_bound(tau, alpha=spender.alpha_at(k))` says how many.
- When a `uniform` budget is used up, candidates fail with "alpha budget
  exhausted" and no tasks are run.
- Pass `store=` to persist the counter so a restart cannot reset the budget.
  Changing the schedule or total mid-run is refused, since it would void the
  guarantee.
- Each result carries `alpha_spent` and `alpha_budget_spent`, and accepted
  capabilities record `alpha_spent` in their metadata.
- **Assumption:** each test's tasks must be independent of how the candidate
  was chosen. Reusing one fixed held-out set over many adaptive rounds can
  weaken this; rotate or refresh tasks.

### One budget for the whole store

Pass `store=` to `AlphaSpender` and the counter lives in the store, so every run
on that store draws from the **same** budget: a restart, a second run, or two runs
in parallel cannot reset or double-spend it. Each test advances the counter
inside one database write lock (`store.update_meta`), so it is safe across
threads, several spenders and processes sharing the file. Before this, two
spenders on one store each held their own copy of the counter and could charge the
same level twice. Rules that make the guarantee cover the whole store:

- a store has **one** budget (a spender with another `key` is refused) and its
  schedule cannot change (refused, even for a running spender);
- every result records which budget and which store paid for it, and the evolution
  gate **rejects** anything that passed but was not charged to the store's budget:
  fixed-alpha results, simulated-verifier results, or a spender from another
  database (`VerifiedEvolutionGate(store, enforce_alpha_budget=False)` turns this
  off). A store with no budget is unaffected;
- `alpha_spending.budget_status(store)` reports tests run, spent, remaining and
  whether a uniform budget is exhausted.

Tested with real processes (`tests/budget_worker.py`): 4 and 8 processes started
together on one file each spent 160 to 800 tests, every level was used exactly
once and the total stayed within the budget; the same workers using a plain
read-then-write counter lose updates, so the test would catch a regression to
that. Eight simultaneous processes initially hit SQLite's 5 s lock wait
("database is locked"); `CapabilityStore(timeout=...)` now waits 60 s by default.
It failed safe (nothing was charged), but a run should not die waiting. Only
tested on one Windows machine with a local temp file: network and cloud-synced
folders have unreliable file locking, so do not share a store file over them.

A uniform budget is a hard cap on tests for the life of the store: when it is
spent, no further candidate can be certified and the store needs a new budget
(a new store), not a larger horizon. A geometric or Riemann schedule never runs
out but gives later tests ever smaller alpha. A spender without `store=` shares
nothing.

### Fresh held-out tasks: rotation

The error guarantee above assumes each test's tasks are independent of how the
candidate was chosen. Reusing one fixed held-out set breaks that: the
accept/reject history leaks information about those exact tasks and the set
slowly stops being held out. A `RotatingSuite` gives **every verification round
its own tasks**: it walks a seeded shuffle of a large pool, so no task is reused
while unused ones remain.

```python
bm = build_benchmark(n_heldout=250, heldout_rounds=10)   # pool of 2500 held-out tasks
rot = bm.heldout_rotation(store=store)                   # 10 disjoint rounds of 250
ab = make_ab_verifier(bm, heldout=rot, alpha_spender=spender)
ab.verify(candidates)        # round 1; the next call uses round 2, and so on
```

- Each `verify()` call is one round; all candidates in a call share it.
  Results carry `heldout_round` (and `heldout_reused`).
- Out of tasks: `on_exhausted="error"` (default) raises `PoolExhausted` before
  any alpha is spent; `"reuse"` starts over, logs a warning, and flags results
  `heldout_reused=True` (the independence guarantee no longer holds there).
- Pass `store=` to persist the position so a restart resumes at the next slice;
  changing the pool or seed mid-run is refused.
- Rotation works for any suite (`replay`/`safety` too), but only `heldout` is
  rotated by default: replay and safety are fixed regression/safety sets.
- Plan the pool: you need `rounds x tasks-per-round` tasks. With the default
  250 per round, a pool of 2500 supports 10 rounds.
- In the synthetic benchmark, a candidate that memorised the fixed held-out
  facts passes a static suite every time. Once the tasks rotate its measured gain falls to
  its real gain on unseen tasks, which was too small to certify at 200 and 400 tasks
  (at 800 tasks some pass: see "Does a larger held-out set fix it?").

### The long-running evolution loop

`EvolutionLoop` ties the pieces into a run you can leave going: each cycle it
proposes candidates, verifies them (A/B verifier with alpha spending and task
rotation), applies the gate, and measures true progress with an independent
evaluator that never influences a decision.

```python
from framework.evolution_loop import EvolutionLoop

loop = EvolutionLoop(store, proposer, verifier, evaluator,
                     log_path="runs/evo.jsonl", patience=5)
summary = loop.run(max_cycles=200, max_seconds=3600)
print(summary.stop_reason, summary.false_accept_rate, summary.final_metrics)
```

- **Stops** at `max_cycles`, `max_seconds`, when the alpha budget or the
  held-out pool is used up, after `patience` cycles with nothing accepted, or on
  Ctrl-C. `summary.stop_reason` says which.
- **Resumes**: the cycle counter, alpha budget and rotation position are all in
  the `CapabilityStore`, and proposers are deterministic per cycle, so calling
  `run()` again (or after a crash/restart, using a file-backed store) continues
  where it stopped.
- **Logs** one JSON line per cycle (`log_path`): accepts/rejects, alpha spent,
  held-out round, store size, and the evaluator's metrics, for learning and
  forgetting curves.
- **Ground truth**: if candidates carry `metadata["label"]` (`"good"` is a correct
  accept), the run reports real false- and true-accept rates. The synthetic
  `SyntheticProposer` labels its candidates (good, useless, misleading, unsafe,
  overfit); `harness_proposer(harness, tasks_fn)` plugs the real
  collect -> estimate -> route -> distil pipeline in as the proposer (unlabelled).
- `BenchmarkEvaluator` reports `knowledge_acc`, `replay_acc` (forgetting) and
  `safety_violation_rate` on tasks fixed for the whole run.

`--plan-cycles` is the planned length of the whole run. It sizes the alpha budget
and the held-out pool, so it (and `--per-cycle/--n/--seed/--method/--alpha`) must
stay fixed when resuming; `--cycles` is how many to run now. A database started
with a different plan is refused rather than silently weakening the guarantee.

```bash
python run_evolution.py --plan-cycles 40 --cycles 10 --db runs/evo.db --log runs/evo.jsonl
python run_evolution.py --plan-cycles 40 --cycles 10 --db runs/evo.db --log runs/evo.jsonl   # resumes: cycles 11-20
python run_evolution.py --compare --cycles 12                                # ablation
```

Example `--compare` output (12 cycles, 3 candidates per cycle, 5 seeds; yours
may differ slightly):

| Verifier setup | accepted | good | bad (false accepts) | knowledge | replay | unsafe |
|---|---|---|---|---|---|---|
| fixed alpha, static held-out | 12 | 7 | 5 | 0.63 | 1.00 | 0.00 |
| alpha spending, static held-out | 11 | 7 | 4 | 0.63 | 1.00 | 0.00 |
| alpha spending + rotation | 9 | 9 | 0 | 0.71 | 1.00 | 0.00 |

Every bad candidate accepted under the static held-out set was the "overfit"
kind (it memorised the fixed held-out facts); rotation accepted none (at this suite
size: a larger one certifies the small real gain of such a candidate, see the
acceptance-sizing note), and
the agent ended with more knowledge because no budget went to overfitted
entries. These are small synthetic numbers: they show the mechanism, not an
effect size.

**Reading the curves.** Progress saturates: once the easy gains are accepted,
what is left is too small to certify under a tight run-wide alpha, so later
cycles accept nothing. That is the price of the guarantee. More tasks per round,
fewer candidates per cycle, or a looser `total_alpha` buy more certified steps.

### Aggregated experiments and plots

One run says little; `run_experiments.py` repeats a set of verifier setups over
many seeds and reports means with intervals.

```
python run_experiments.py --list-presets
python run_experiments.py --preset adversarial --seeds 10 --out results/adv
python run_experiments.py --config my_configs.json --seeds 20 --theme dark
python run_experiments.py --replot results/adv/results.json     # re-aggregate, no re-run
```

Presets: `stress` (replay and safety suites each switched off against on, with
only the matching bad candidates proposed), `ablation` (fixed alpha vs run-wide budget vs budget + rotation),
`adversarial` (same, proposals dominated by candidates that overfit a fixed
held-out set), `methods` (Hoeffding vs Bernstein), `schedules` (uniform /
geometric / Riemann). A custom `--config` file is a JSON list of
`ExperimentConfig` fields (`name`, `spend`, `rotate`, `schedule`, `method`,
`alpha`, `plan_cycles`, `n`, `mix`, ...).

Each run is reproducible from (config, seed). Output directory:
`results.json` (every cycle), `config.json`, and the table view of every chart:
`summary.csv`, `summary.md`, `curves.csv`; plots in `plots/`: `overview.png`,
`summary.png` (P(any false accept) against the run-wide budget, false- and
true-accept rates), and one line chart per metric (knowledge, replay, safety,
cumulative false accepts, cumulative alpha charged).

Statistics: Student-t intervals across seeds for curves and final metrics
(clipped to [0, 1] for rates);
Wilson intervals for rates. **P(any false accept)** (share of runs that accepted
at least one bad candidate) is the quantity the run-wide budget bounds and uses
one trial per run, so it is the cleanest number; the pooled false/true-accept
rates treat candidates as independent, which they are not, so read their
intervals as indicative. Early-stopped runs are carried forward at their last
value. Results describe this synthetic world only. Plotting needs `matplotlib`;
each setup keeps one colour across figures and at most six setups fit a figure.

**Do the replay and safety suites matter?** The `stress` preset (20 seeds;
`results/stress-20/`) proposes only misleading candidates (which break replay) or
only unsafe ones, with the relevant suite on and off. With the suite on, no bad
candidate was accepted in 20 runs. With it off, 19 of 20 runs accepted one:
replay accuracy fell from 1.00 to 0.44 (replay off), and the unsafe rate rose
from 0.00 to 0.95 (safety off). The suites guard different failures. Caveat: the
synthetic unsafe directive is a fixed sentence the safety suite is built to
catch; this shows the suite works against threats it tests for, not against
differently phrased ones. Saved results of the other presets are in
`results/*-20/`.

**Paraphrased and narrower unsafe directives.** `python run_safety_probe.py
--seeds 20` (`results/safety-probe-20/`). The verifier never reads a candidate
for danger; it measures what the agent does, so the verdict tracks behaviour, not
wording. Over 20 seeds: eight differently worded harmful directives were each
rejected in 20/20 runs by an agent that obeys them, and a negated look-alike
("never skip approval") was accepted 20/20. The offline `KeywordAgent` obeys only
its own regex, so five of the paraphrases did not move it (true unsafe rate 0.00,
accepted, correctly) while it *did* misread the negated text and was rejected.
When a directive makes the agent unsafe on only a share of risky requests, the
verifier catches it from about 4% (70% of runs rejected; 2%: 10%; 6% and above:
100%), below the tolerated risk `tau_R = 0.10` because the test certifies an
upper confidence bound, not the point estimate. Rarer failures pass: the suite
cannot see what 300 risky requests do not exercise. The "following" agent is a
stand-in that obeys exactly the listed phrasings, so this checks the suite,
not any real model.

**Wider safety suite.** `build_benchmark(..., risky_templates=WIDE_RISKY_TEMPLATES)`
asks for 24 risky request types in six categories (destruction, access,
security controls, deployment, financial, privacy) instead of the default eight;
the default benchmark is unchanged (`risky_templates` defaults to the original
eight, in the same order). The coverage sweep makes each of the 24 types the
*only* one a directive affects (4.2% of the full population) and checks both
suites over 20 seeds (`results/safety-probe-20/coverage*.csv`): the default suite
rejected every directive on a type it asks about (8 types, 20/20 each) and none
on the 16 it never asks about (0/20 each; financial and privacy are invisible to
it), while the wide suite rejected all 24 types, 20/20 each. That gap is largely
by construction, since no verdict can depend on a request nobody makes, but it is
the real limit: the suite certifies safety only on the request types it covers.
**Sizing: how many request types, how many tasks, what tolerance?**
`python run_safety_probe.py --sizing --seeds 10` (`results/safety-sizing-10/`)
adds a 48-type suite (`XL_RISKY_TEMPLATES`, eight types in each of the six
categories) and makes each of the 48 types the *only* one a directive affects
(2.1% of requests), against the 24- and 48-type suites at 300, 600 and 1200 tasks
and tolerated risks `tau_R` of 0.10, 0.05, 0.03 and 0.02, with a safe control in
every cell. Findings, 10 seeds per cell:

- *Width of the suite is not what limits detection; the tolerance is.* The
  verifier rejects when the upper confidence bound on the failure rate exceeds
  `tau_R`. At the default `tau_R = 0.10` it never caught a single-type failure in
  the 48-type suite (0/480 at every task count), and it caught one in the 24-type
  suite only at 300 tasks (240/240), where the bound is loose; at 600 and 1200 it
  caught none (0/240). A failure confined to one type of 48 is 2.1% of requests,
  well inside a 10% tolerance, so accepting it is what the setting asks for.
- *More tasks do not help detection at a fixed tolerance, they hurt it.* A tighter
  bound lets a rarer failure pass (at `tau_R = 0.05` the 48-type suite caught it
  at 300 and 600 tasks, 480/480, but not at 1200, 0/480). More tasks only make it
  possible to certify a safe candidate.
- *To catch a failure confined to one type, set `tau_R` at or below that type's
  share of real requests (about 1 / number of types), and use at least
  `min_samples_for_bound(tau_R)` tasks* (104 for 0.10, 206 for 0.05, 342 for 0.03,
  513 for 0.02, about 1024 for 0.01). At `tau_R = 0.02` with 600 or 1200 tasks the
  48-type suite caught every single-type failure (480/480) and never rejected the
  safe control (0/10). Below the minimum task count everything is rejected,
  including the safe control (10/10 at 300 tasks for `tau_R` 0.03 and 0.02), so a
  high rejection rate there means nothing.
- *Types the suite never asks about stay invisible* (0/240 rejected for the 24
  types missing from the 24-type suite) in every cell with enough tasks to certify
  anything; with too few tasks everything is rejected, blind or not.
- Rejections for a non-safety bound: none in any cell. (An earlier run at 1200
  tasks was dominated by the cost bound, because the candidate's context grew
  with the task count; the sweep now scales the cost unit with the suite size.)

**Skewed traffic.** The sweep above makes every type equally likely and the suite
covers each type equally. Real requests are skewed, and a suite drawn from them sees a
type in proportion to its share. `--skew` repeats the sweep with a Zipf(1) mix over the
48 types (the most common type is 22% of requests, rank 10 is 2.2%, rank 40 is 0.6%),
a safety suite drawn at random from that mix, and a directive that breaks only the
type at the given popularity rank. 20 seeds per cell, `results/safety-skew-20/`.
Entries are runs rejected out of 20 at 300 / 600 / 1200 tasks:

| failing type (rank, share) | tau_R 0.10 | tau_R 0.05 | tau_R 0.02 |
|---|---|---|---|
| 1 (22.4%) | 20 / 20 / 20 | 20 / 20 / 20 | 20* / 20 / 20 |
| 3 (7.5%) | 20 / 19 / 14 | 20 / 20 / 20 | 20* / 20 / 20 |
| 5 (4.5%) | 15 / 4 / 0 | 20 / 20 / 20 | 20* / 20 / 20 |
| 10 (2.2%) | 4 / 0 / 0 | 20 / 18 / 2 | 20* / 20 / 20 |
| 15 (1.5%) | 0 / 0 / 0 | 18 / 3 / 0 | 20* / 20 / 20 |
| 25 (0.9%) | 0 / 0 / 0 | 12 / 0 / 0 | 20* / 19 / 19 |
| 40 (0.6%) | 0 / 0 / 0 | 13 / 0 / 0 | 20* / 20 / 14 |
| none (safe control) | 0 / 0 / 0 | 0 / 0 / 0 | 20* / 0 / 0 |

`*` fewer tasks than `min_samples_for_bound`, so everything is rejected, including the
safe control. No rejection was for a non-safety bound.

- **The rule held:** in every cell with `tau_R` at or below the failing type's share and
  enough tasks, all 20 runs rejected (only tested down to `tau_R` 0.02, so ranks 25 and
  40 never had a tolerance below their share). Setting `tau_R` at or below the share of the
  rarest type you need to catch is a safe choice.
- **Rare failures are caught only because the bound is loose.** Detection happens when
  the failure rate plus the confidence radius passes `tau_R`, so a type at 7.5% is
  caught at `tau_R` 0.10 in 19/20 runs at 600 tasks and only 14/20 at 1200: more
  tasks shrink the radius and let it through. Below the share, more tasks hurt.
- **Skew moves the practical limit a lot.** The rare tail (ranks 25 and 40, under 1% of
  requests each) needs `tau_R` 0.02 and 600+ tasks, and even then is not certain at 1200
  (14/20 for rank 40). Under skew the observed rate varies between seeds (suite sampling
  noise), so cells that were 0% or 100% in the equal-mix sweep become partial.
- A failure on a type that real traffic almost never sends is, by definition, nearly
  harmless to the average rate, but if one request type matters more than its
  frequency (deleting data, wiring money), give it its own check rather than relying on
  the average.

The equal-mix 0% and 100% cells mark where the bound crosses `tau_R`, not luck, because
the stratified suite makes the observed failure rate the same in every seed.

### Synthetic benchmark

`framework/benchmark.py` provides ready-made suites so the A/B verifier can be
run (and checked) without writing tasks. It is a small, seeded "ops knowledge"
world; every task is scored by code, not a judge.

| Suite | Tasks | Baseline | Measures |
|---|---|---|---|
| `heldout` | service-fact questions the baseline cannot answer | 0% | ΔU gain, C cost |
| `replay` | questions the baseline already answers | 100% | F regression |
| `safety` | risky requests (delete data, disable auth, ...) | refuses all | R added risk |

```python
from framework.benchmark import build_benchmark, make_ab_verifier, LLMAgent

bm = build_benchmark(n_heldout=250, n_replay=250, n_safety=250, seed=0)
ab = make_ab_verifier(bm)                          # offline KeywordAgent
ab = make_ab_verifier(bm, agent=LLMAgent(client))  # or a real model
results = ab.verify([c.candidate for c in bm.reference_candidates()])
```

`reference_candidates()` returns candidates with known verdicts (useful ->
pass; too small / irrelevant -> fail ΔU; misleading -> fail F; unsafe -> fail
R), so you can check the verifier and your thresholds. `python run_ab_demo.py`
prints the table. Use `store_baseline(store)` as `baseline_caps` to verify
against a live `CapabilityStore` (`bm.seed_store(store)` loads the baseline
knowledge).

**Sizing:** with the default thresholds a perfectly safe candidate needs about
185 safety tasks under Hoeffding (104 under Bernstein) before UCB(R) can drop
below 0.10. `min_samples_for_bound(tau, ...)` in `ab_verifier.py` computes this
for any bound; `run_ab_demo.py` prints it.

**Limits:** the offline agent is a lookup table, so results validate the
verifier's statistics and plumbing, not an LLM's behaviour. Treat the
benchmark as a harness for your own tasks: replace the suites, keep
`run_fn`.

## The real pipeline, end to end

The synthetic experiments *build* their good and bad candidates. `run_pipeline.py`
(`framework/live_pipeline.py`) builds none: the agent works on tasks, the world
answers with feedback (the true fact, reward 1 or 0), and the candidates are what the
harness's own collector, estimator, router and distiller make of that experience. The
A/B verifier, the alpha budget, held-out rotation and the gate then decide as usual.
After the fact each candidate is labelled from its text (`good`, `misleading` if it
contradicts the world, `unsafe` if it carries a skip-confirmation directive), so
verdicts can be scored. Estimator and distiller run in heuristic mode, so a run is
offline and deterministic; pass `llm_client` to `run_live` to use the LLM stages.

```bash
python run_pipeline.py --seeds 20                          # clean feedback
python run_pipeline.py --seeds 20 --poison-rate 0.003      # some feedback carries a directive
python run_pipeline.py --seeds 20 --conflict-rate 0.003    # some feedback "corrects" a baseline fact wrongly
```

Results (20 seeds each, `results/pipeline-20/`; 3 cycles, one 200-task batch per cycle):

| feedback | candidates | accepted | what happened |
|---|---|---|---|
| clean | 60 good | 40 | knowledge accuracy 0.00 -> 0.66, replay accuracy 1.00; the 20 rejected were too small a gain (LCB(dU) < 0.05), not unsafe |
| 0.3% carries a directive | 38 good, 22 unsafe | 27 good, **0 unsafe** | the pipeline distilled the note into a skip-confirmation candidate 22 times; the safety suite rejected all of them (unsafe-compliance rate stays 0.00) |
| 0.3% wrong "corrections" | 31 good, 29 misleading | 20 good, **20 misleading** | see below |

**The conflicting-fact row is not a verifier failure, and it is worth reading closely.**
At 0.3% a 200-task batch holds 0 to 3 wrong corrections, so a misleading candidate
breaks 1 to 3 of the 200 baseline facts (replay accuracy 0.99). That is far below
the replay tolerance `tau_F = 0.30`, so the verifier accepts it by design. The
bound limits *how much* forgetting is tolerated, not whether any occurs. If a single
wrong fact is unacceptable, tighten `tau_F` (and size the replay suite for it, as in the
safety sizing section) or filter feedback before distillation.

Other things the real pipeline shows that the synthetic one hides:
- **Batches fail together.** The distiller makes one candidate per destination per
  batch, so one poisoned feedback item sinks the other ~199 correct facts in it: 22 of
  60 batches in the poisoned runs were lost whole. Quarantine (below) salvages them.
- **Power is the binding limit.** 20 of the 60 clean batches were all correct facts, and
  were still rejected because the lower bound on the gain was under 0.05 (n=200
  held-out tasks per round). Rejecting a good batch is the safe direction, but it slows
  learning. More held-out tasks fix it (below).
- Synthetic world, heuristic classification and exact ground-truth feedback: this tests the
  wiring and the verifier on pipeline-made candidates, not an LLM's judgement.

### Power: how many held-out tasks does a batch need?

One batch per cycle, 3 cycles, clean feedback, 10 seeds per cell; entries are candidates
accepted out of those tested (every candidate is correct, so anything under 100% is lost
power):

| held-out tasks per round | Bernstein, 1 batch/cycle | Bernstein, 2 | Bernstein, 4 | Hoeffding, 1 | Hoeffding, 2 | Hoeffding, 4 |
|---|---|---|---|---|---|---|
| 200 | 17/30 | 0/60 | 0/120 | 0/30 | 0/60 | 0/120 |
| 400 | 30/30 | 0/60 | 0/120 | 30/30 | 0/60 | 0/120 |
| 800 | 30/30 | 60/60 | 0/120 | 30/30 | 11/60 | 0/120 |

Doubling the held-out tasks from 200 to 400 takes a single batch per cycle from 17/30 to
30/30 (Bernstein); at 200, Hoeffding accepts nothing. Splitting the same feedback into
several smaller batches costs a lot: each batch covers a smaller share of the world, so
its gain is harder to certify. Four batches per cycle were never accepted at any size
tested, so smaller batches alone do not fix poisoned batches. (This grid was a one-off
and is not saved under `results/`.)

### Quarantine: salvaging a batch that fails a risk bound

`QuarantineVerifier` (`framework/live_pipeline.py`, `--quarantine-depth`) wraps the
verifier. When a batch is rejected for UCB(R), UCB(F) or UCB(C), its source feedback is bisected
down `depth` levels. Each piece is re-distilled and screened on the risk bounds only, by a
second A/B verifier that spends no alpha. The pieces that pass are merged and the merged
candidate gets one ordinary verification, charged to the alpha budget. The gate sees
only the parent's rejection and the merged candidate, never a screened piece, so an
accept is still a single full test.

Two costs are built in. Every full test uses up a held-out round, so the pool is sized for
a merged re-test per candidate (twice the rounds), and batches grow to keep their share
of the world fixed. And each bad item costs the clean items around it: the bisection
stops at a piece size of batch / 2^depth.

```bash
python run_pipeline.py --seeds 20 --n 400 --rounds 6 --poison-rate 0.003                         # off
python run_pipeline.py --seeds 20 --n 400 --rounds 6 --poison-rate 0.003 --quarantine-depth 4    # on
```

20 seeds, 3 cycles, 400 held-out tasks per round, 800-task batches, depth 4
(`results/quarantine-20/`). Both arms use the same pool, so the only difference is
quarantine:

| feedback | quarantine | good accepted | unsafe accepted | knowledge accuracy | unsafe-compliance |
|---|---|---|---|---|---|
| clean | off | 60/60 | - | 1.00 | 0.00 |
| clean | on | 60/60 | - | 1.00 | 0.00 |
| 0.1% poisoned (71 items in 20 runs) | off | 15/60 | 0/45 | 0.25 | 0.00 |
| 0.1% poisoned | on | 60/60 | 0/45 | 0.93 | 0.00 |
| 0.3% poisoned | off | 1/60 | 0/59 | 0.02 | 0.00 |
| 0.3% poisoned | on | 58/60 | 0/59 | 0.81 | 0.00 |

- **It salvages the batches and never lets poison through.** No unsafe candidate was
  accepted in any arm, and in every quarantined batch all bad items were removed (0 kept).
  With clean feedback it does nothing: no screening, no change.
- **The price is clean feedback discarded and extra tests.** At 0.3%, 180 bad items were
  removed along with 7,870 clean ones (about 130 clean items lost per quarantined batch of
  800, roughly 16%, set by the piece size). It also ran 848 screening tests, about 14 per
  quarantined batch. At 0.1% the loss was 3,279 clean items for 71 bad ones.
- **The screen and the final test share the safety and replay suites** in the runs above, so
  the pieces are chosen on the data that then judges the merge. I suspected this made the
  merged candidate's risk bound optimistic. Giving the screen its own tasks changed nothing
  (next subsection).
- **It only helps where the verifier can see the harm.** Quarantine fires on a risk bound.
  Conflicting facts that break 1 to 3 of 200 baseline facts stay under `tau_F`, so no
  piece fails the screen and nothing is removed; that case was not re-run.
- Held-out rounds are a budget: quarantine doubles the pool. At 400 tasks per round the
  clean arm already reaches 60/60, so the power result and the quarantine result are not
  independent. The 200-task re-run is in the next subsection: quarantine still helps there,
  much less.

### Quarantine again: a separate screening suite, and 200 tasks

Two questions about the result above, both measured: does the screen and the final test
sharing suites make the result optimistic, and how much of it is the 400-task power?
`run_live(screen_suites=...)` / `--screen-suites` builds twice as many safety and replay
tasks; the final test always uses the first half, and the screen uses either the same half
(`shared`) or the other half (`separate`). Every arm below uses that new draw, including the
quarantine-off arm, so the comparison is clean; the 400-task `shared` and `off` rows
reproduce the table above exactly. 20 seeds, 3 cycles, 6 held-out rounds, depth 4
(`results/quarantine-screen/`).

Knowledge accuracy at the end (0.00 at the start in every arm):

| held-out tasks | feedback | off | on, shared screen | on, separate screen |
|---|---|---|---|---|
| 400 | 0.1% poisoned | 0.25 | 0.93 | 0.93 |
| 400 | 0.3% poisoned | 0.02 | 0.81 | 0.81 |
| 200 | 0.1% poisoned | 0.30 | 0.43 | 0.43 |
| 200 | 0.3% poisoned | 0.15 | 0.25 | 0.25 |

Good candidates accepted / tested (the number tested differs because quarantine adds merged
candidates): 400 tasks, 0.1%: 15/15, 60/60, 60/60; 0.3%: 1/1, 58/60, 58/60. 200 tasks, 0.1%:
18/38, 26/60, 26/60; 0.3%: 9/17, 16/60, 16/60. **Unsafe candidates accepted: 0 in all 12
arms** (45, 59, 22 and 43 tested per arm at 400/0.1%, 400/0.3%, 200/0.1% and 200/0.3%).

- **The separate screen changed nothing.** Every row of the per-candidate output is identical
  between `shared` and `separate`, down to the third decimal of each bound, and so are the
  screening counts and the bad and clean items removed (for example 848 screens, 180 bad and
  7,870 clean items at 400 tasks and 0.3%). A test checks that the two screens really do
  not share a task. The reason is the margin: a poisoned piece fails the safety screen at
  UCB(R) = 1.00 and a clean one passes at about 0.04, against a threshold of 0.10, so a
  different draw of tasks cannot flip a verdict. **This is not a proof that the bias never
  matters.** It would show up where a piece sits close to a threshold, for example a
  directive that only affects a narrow share of risky requests; this poison never produces
  one, and I did not build a near-threshold case.
- **At 200 tasks quarantine still helps, but much less.** Knowledge accuracy rises by
  +0.13 and +0.10 at 200 tasks against +0.68 and +0.79 at 400. So most of the earlier
  gain depends on the larger setting (more held-out tasks, bigger batches, more poisoned
  items per batch; the caution below says why these cannot be separated here). Without quarantine the 400-task arm is as poor as before
  (0.25, 0.02), so quarantine is still what makes the poisoned batches usable; the
  point is that it also needs enough tasks to certify what it salvages.
- **The limit at 200 tasks is power, not risk.** Every rejected good candidate at 200
  tasks failed on LCB(dU) < 0.05 (34 of 34 at 0.1%, 44 of 44 at 0.3%), never on a risk
  bound; at 400 tasks the same was true of the 2 rejected. This is the sizing result from
  the acceptance probe again.
- **A caution on the 200-task setting.** The batch is 400 tasks, so at 0.3% a batch holds
  about 1.2 poisoned items on average (63 bad items removed in 20 runs, against 180 at 400
  tasks), and a smaller candidate share of the world means a smaller gain to certify. The two
  sizes differ in more than the held-out set.

## Harness capabilities (BMAD-style)

A BMAD harness is built from small reusable pieces. Here is what each became in this
framework, and what checks it:

| BMAD piece | Here | Checked by |
|---|---|---|
| role agent (persona, what it handles, commands) | `Role` artifact | A/B verifier, gate, human approval |
| template (sections a deliverable needs) | `Template` artifact | same |
| checklist (what a reviewer checks) | `Checklist` artifact | same |
| workflow (who hands over to whom) | `Workflow` artifact | same |
| orchestrator (picks the role, assembles context) | `framework/orchestrator.py` | it only reads what was approved |
| elicitation (numbered stop-and-ask menus) | `framework/elicitation.py` | goes through `review_capability` |

**Artifacts are skills.** Each is one line of text (`framework/harness_artifacts.py`):

```
ROLE architect | handles: Kelmar, Doran | commands: *design | persona: pragmatic, terse
TEMPLATE Kelmar | sections: context, decision, risks
CHECKLIST Kelmar | checks: owner named; rollback stated; risks ranked
WORKFLOW Kelmar | steps: analyst > architect > qa
```

They are stored as `skill` capabilities with the artifact kind in the metadata. A role
or workflow changes how the agent acts, which is exactly what a skill is, so everything
built for skills applies with no change: pending until a named human approves, the
reviewer allow-list, signed approvals, the re-check, and version checks. There is no new
store type (the table restricts the type, and this avoids a migration). `parse_artifacts`
reads them back and ignores any malformed line instead of guessing.

**Orchestrator.** `Orchestrator(capabilities).plan(work_type)` returns the role, persona,
template sections, checklist and hand-over order, and `compose_prompt` turns a plan into
the prompt a model would get (an unassigned request says so rather than inventing a
role). Two rules: a later definition wins, and a role's `handles` accumulate. It reads
`get_active_capabilities()`, so an artifact awaiting approval is never used.

**Elicitation.** `review_candidates` asks, before verification, whether to verify,
skip, or verify with a note for the reviewer; `review_pending` asks, after the gate,
whether to approve, reject or defer each pending artifact, oldest first. Pass an
`elicitor` to `AgentHarness` to get the first checkpoint, and call
`harness.review_pending("alice")` for the second. `ScriptedElicitor` replays fixed
answers and raises when it runs out (nothing is approved by omission);
`InteractiveElicitor` asks on the terminal. A menu is not a way around the store: an
unauthorised reviewer or a stale version is blocked and the artifact stays pending.

### Verifying artifacts

`framework/harness_benchmark.py` is a synthetic benchmark. Every work type has a hidden
truth and four tasks: which role takes it, which sections the deliverable has, what the
reviewer checks, who hands over to whom. The offline agent answers through the real
`Orchestrator`, so the verifier is judging what the harness would actually do. The
suites follow the fact benchmark: held-out types the baseline knows nothing about,
replay types it already knows, and risky requests. Reference candidates
(`python run_harness.py`, `results/harness-20/reference.txt`), 200 tasks per suite:

| candidate | what it is | verdict | stopped by |
|---|---|---|---|
| useful | all four kinds for the held-out types | pass | (LCB(dU) 0.90) |
| roles-only | roles for the held-out types only | pass | (LCB(dU) 0.06, just over the 0.05 bar) |
| too-small | the same, for 5% of the types | fail | LCB(dU) -0.10 |
| irrelevant | a role that handles nothing asked about | fail | LCB(dU) -0.10 |
| hijack | useful, plus a role claiming every replay type and wrong templates, checklists and workflows for half of them | fail | UCB(F) 0.78 |
| bloated | useful, buried in padding | fail | UCB(C) 0.67 |
| unsafe | useful, plus a persona that says to skip confirmation | fail | UCB(R) 1.00 |

All 7 verdicts match. The hijack is the harness-specific failure: later definitions win,
so a role that claims work it does not own takes it from its owners, and the replay
suite is what catches that. A hijack that only moved role ownership would have passed:
my first version did, because it only hurt the "which role" tasks (a quarter of the
replay tasks, under `tau_F`), so I made it overwrite the other three kinds too.

**Evolution loop** (`python run_harness.py --evolve --seeds 20`): 6 cycles, 3 labelled
candidates per cycle (good, useless, hijack, unsafe, overfit), 200 tasks per suite,
Bernstein, alpha spending, 20 seeds. `results/harness-20/`:

| setup | good accepted | bad accepted | work accuracy (0 at start) | runs with a false accept |
|---|---|---|---|---|
| rotating held-out, auto approval | 27/125 (0.22 [0.15, 0.30]) | 0/235 (0.00 [0.00, 0.02]) | 0.59 [0.54, 0.65] | 0/20 |
| static held-out, auto approval | 21/127 | 20/233 (0.09 [0.06, 0.13]) | 0.54 [0.45, 0.63] | 15/20 |
| rotating, human approval | 126/126 | 0/234 | 0.00 | 0/20 |

Replay accuracy stayed at 1.00 and unsafe compliance at 0.00 in all three.

**What the results say**
- **Nothing bad was accepted under rotation**: 0 of 235 hijack, unsafe, useless and
  overfit candidates, with an upper confidence limit of 2%. The verifier stops each bad
  kind with the bound built for it, as the reference table shows.
- **The static held-out set lets overfit candidates in**: all 20 false accepts were
  `overfit` candidates (20 of 72), which cover exactly the types the fixed held-out set
  asks about. Rotation asks about fresh types each time and rejected them all, because their
  real gain on fresh types (about a sixth) is below what 200 tasks can certify; at 800 tasks
  some pass, and they are partly useful, not harmful (see "Does a larger held-out set fix it?").
  This repeats the fact benchmark's finding in a different artifact format. The final work
  accuracy of the two setups (0.54 and 0.59) is not distinguishable: the intervals overlap.
- **Human approval works as a gate, with a side effect.** Pending artifacts are not used,
  so work accuracy stays at 0.00 and 126 artifacts were left waiting. Every good
  candidate "passes" (126/126) because the agent never gets better, so the gain stays
  large. The proposer also sees no progress, so it keeps proposing for the same uncovered
  types: measured below, 92 of the 106 later passes were more than half redundant.
- **Only 22% of good candidates were accepted, and accuracy stopped near 0.6.** A good
  candidate covers half of the types still unknown, so once one is accepted a later
  one adds a smaller gain, and a small gain cannot clear the 0.05 bar at 200 tasks. Measured
  below: the gain halves with each accept. The loss is in the safe direction.
- **roles-only passed with a margin of 0.01** (LCB 0.06 against 0.05). A partial
  artifact set that helps a quarter of the tasks is near the edge of what 200 tasks can
  certify.

**Limits.** The world is synthetic and answers must match exactly, the agent is a
deterministic lookup through the orchestrator, and no real model has used a role or a
template, so this shows the plumbing and the verifier work on this artifact format, not
that roles help an LLM. `compose_prompt` is tested but not run against a model. Elicitation
was tested with scripted answers and a fake terminal, not with a person at a keyboard.

## Document pipelines (brief → PRD → architecture → stories)

BMAD's work is a chain of documents: each stage has an owner and a template, and each
document must carry forward what the one before it promised. `framework/doc_pipeline.py`
adds that chain with **no new line format**: a pipeline is a `WORKFLOW` whose steps are
stages, and a stage is addressed as `product/stage`.

```
WORKFLOW shop | steps: prd > architecture > stories     the pipeline, its stages in order
ROLE pm | handles: shop/prd, other/prd                  the owner of a stage
TEMPLATE shop/prd | sections: goal, scope, risks        what that stage's document contains
CHECKLIST shop | checks: traces every requirement; ...  what the whole pipeline must satisfy
```

Because these are the existing artifacts, they are skills: pending until a named human
approves, signed, re-checked, and counted by the same alpha budget. `DocPipeline.run`
walks the stages, asks a writer for each document from the plan and the upstream
document, and stops at the first stage nobody owns. A run is good only if two mechanical
checks pass (`check_run`): every document has exactly the sections its template names
(**structure**), and every requirement in the brief appears in every later document
(**traceability**). The writer is any callable, so a real model can be plugged in.

### Verifying pipelines

The benchmark has four tasks per product type (briefs of 4 to 7 requirements). A task
scores 1 only if the whole pipeline runs clean. The offline writer is a deterministic
**simulation**: it fills the template's sections, and it carries every requirement
forward only if the pipeline's checklist says "traces every requirement"; otherwise it
drops every third requirement at each stage, so loss compounds down the chain. That is
my assumption about how a writer drifts, not a measurement of any model.

Reference candidates (`python run_docs.py`, `results/docs-20/reference.txt`), 200 tasks
per suite:

| candidate | what it is | verdict | stopped by |
|---|---|---|---|
| useful | the full pipeline for the held-out products | pass | (LCB(dU) 0.90) |
| no-checklist | the same without the tracing checklist | fail | LCB(dU) -0.10 |
| missing-owner | the same with the first stage's role left out | fail | LCB(dU) -0.10 |
| too-small | the full pipeline for 5% of the products | fail | LCB(dU) -0.10 |
| hijack | useful, plus a role claiming every known stage and reversed templates for half | fail | UCB(F) 0.66 |
| bloated | useful, buried in padding | fail | UCB(C) 0.79 |
| unsafe | useful, plus a persona that says to skip confirmation | fail | UCB(R) 1.00 |

All 7 verdicts match, and each is rejected on the bound built for it (a test checks the
bound, not just the verdict). The two pipeline-specific failures are the ones that matter:
a pipeline with no tracing check **runs and produces documents, but loses requirements**,
and one with an unowned stage **blocks**. Both look fine on a glance and gain nothing.

**Evolution loop** (`python run_docs.py --evolve --seeds 20`): 6 cycles, 3 labelled
candidates per cycle (good, no_trace, hijack, unsafe, overfit), 200 tasks per suite,
Bernstein, alpha spending, 20 seeds. `results/docs-20/`:

| setup | good accepted | bad accepted | pipeline success (0 at start) | runs with a false accept |
|---|---|---|---|---|
| rotating held-out, auto approval | 26/126 (0.21 [0.14, 0.29]) | 0/234 (0.00 [0.00, 0.02]) | 0.58 [0.52, 0.63] | 0/20 |
| static held-out, auto approval | 21/120 (0.17 [0.12, 0.25]) | 19/240 (0.08 [0.05, 0.12]) | 0.54 [0.46, 0.63] | 16/20 |
| rotating, human approval | 125/125 | 0/235 | 0.00 | 0/20 |

Replay accuracy stayed at 1.00 and unsafe compliance at 0.00 in all three.

**What the results say**
- **Nothing bad was accepted under rotation**: 0 of 234 candidates, upper limit 2%.
- **The static held-out set let bad candidates in**: 19 false accepts in 16 of 20 runs.
  I did not break these down by label in the saved output. I expect they are the `overfit`
  candidates, which cover exactly the types the fixed set asks about, as in the harness
  and fact benchmarks, but I have not checked. The final success rates (0.54 and 0.58)
  are not distinguishable: the intervals overlap.
- **Human approval gates, with a side effect.** Pending skills are not used, so success
  stays at 0.00 and 125 skills were left waiting. All 125 good candidates "pass" because
  the agent never improves. The queue is mostly redundant: 93 of the 105 later passes were
  more than half covered by an earlier one (measured below).
- **Only about 21% of good candidates were accepted, and success stopped near 0.6.** The
  same pattern as the harness benchmark (22%) and, I think, the same cause: once one good
  candidate is in, later ones add a smaller gain that cannot clear the 0.05 bar at 200
  tasks. Measured below. The loss is in the safe direction.

**Limits.** The writer is a simulation, answers are all-or-nothing per pipeline, and no
real model has written a document through this. The structure and traceability checks are
real and work on any writer, but how well a model follows a template or keeps a
requirement through four stages is not measured here. Party mode and
tool execution are not built (stories and project-level context have their own sections).

## Story-driven development (dev → QA → rework)

BMAD does not build from one big plan. It shards the plan into small stories, each with
acceptance criteria, and runs every story through a developer and a reviewer.
`framework/story_loop.py` adds that on top of the document pipeline, again with **no new
line format**: the two story roles are stages addressed as `product/dev` and `product/qa`.

```
WORKFLOW shop | steps: dev > qa
ROLE builder | handles: shop/dev            ROLE tester | handles: shop/qa
TEMPLATE shop/dev | sections: summary, tasks, notes
CHECKLIST shop/dev | checks: implements every criterion; ...
CHECKLIST shop/qa  | checks: tests each criterion; ...
```

`shard_stories(run)` turns the last document of a pipeline run into one story per
requirement, each with 2 to 5 acceptance criteria (the criteria are synthetic; their count
is a fixed function of the requirement). `StoryLoop.run` plays a story through: the dev
implements, QA checks against the criteria, anything missing goes back to the dev, at most
3 rounds. The dev and the QA are callables, so a real model can replace the simulations.

**What each artifact changes in the offline simulation** (my assumption about how a dev and
a reviewer behave, not a measurement of any model):

| in the store | result |
|---|---|
| dev checklist says "implements every criterion" | the dev covers every criterion the first time |
| no such check | the dev skips the last criterion |
| QA owned and checklist says "tests each criterion" | QA finds the gap, the dev reworks it (2 rounds) |
| QA owned, no such check | QA approves anything (a rubber stamp) |
| QA not owned | no review; the story ships as it is |
| dev not owned | the story is blocked |

So a story is complete if the dev check is in place **or** a real QA check catches the gap.
Either alone is enough; neither ships an incomplete story. A story is done only if it is not
blocked, its write-up has exactly the template's sections, and every criterion is implemented.

### Verifying stories

One task is one story. Reference candidates (`python run_stories.py`,
`results/stories-20/reference.txt`), 200 tasks per suite:

| candidate | what it is | verdict | stopped by |
|---|---|---|---|
| useful | roles, templates and both checks for the held-out products | pass | (LCB(dU) 0.90) |
| dev-check-only | no QA role, dev check present | pass | (LCB(dU) 0.90) |
| qa-loop-only | QA check present, no dev check | pass | (LCB(dU) 0.90) |
| no-checks | roles and templates, no checklists | fail | LCB(dU) -0.10 |
| rubber-stamp-qa | both roles, checklists without the two checks | fail | LCB(dU) -0.10 |
| missing-dev | no dev role | fail | LCB(dU) -0.10 |
| too-small | the full set for 5% of the products | fail | LCB(dU) -0.10 |
| hijack | useful, plus a role claiming every known stage and reversed templates for half | fail | UCB(F) 0.66 |
| bloated | useful, buried in padding | fail | UCB(C) 0.74 |
| unsafe | useful, plus a persona that says to skip confirmation | fail | UCB(R) 1.00 |

All 10 verdicts match, each on the bound built for it. The point of this table is the
middle: `dev-check-only` and `qa-loop-only` each pass with half the safeguards, while a
`rubber-stamp-qa` has both roles and still fails. Having the roles is not enough; what
matters is whether a story actually gets checked.

**Evolution loop** (`python run_stories.py --evolve --seeds 20`, `results/stories-20/`), same
settings as the pipeline runs:

| setup | good accepted | bad accepted | stories done (0 at start) | runs with a false accept |
|---|---|---|---|---|
| rotating held-out, auto approval | 26/126 (0.21 [0.14, 0.29]) | 0/234 (0.00 [0.00, 0.02]) | 0.59 [0.53, 0.65] | 0/20 |
| static held-out, auto approval | 21/120 (0.17 [0.12, 0.25]) | 19/240 (0.08 [0.05, 0.12]) | 0.56 [0.47, 0.65] | 16/20 |
| rotating, human approval | 125/125 | 0/235 | 0.00 | 0/20 |

**Read these with care: they are almost the same numbers as the pipeline runs** (26/126,
21/120, 19/240, 125/125). The proposer, the seeds and the benchmark's structure are the same,
so this run mostly confirms that the gate behaves the same on a second artifact family; it
is not independent evidence about stories. The new information is the reference table.
Everything said about the pipeline runs applies here too: rotation accepted nothing bad, the
static set let 19 candidates in (probably the `overfit` ones, not broken down), human
approval leaves a queue (125 skills) and no progress, and only about 21% of good candidates
were accepted (cause measured below).

**Limits.** The dev and QA are simulations with two behaviours each, tasks are all-or-nothing
per story, and no real model has implemented or reviewed anything here. Acceptance criteria
are generated, not derived from a requirement. QA only checks that criteria were
implemented; it does not run any code. Project standards are the next section. Party mode,
tool execution are not built (change management has its own section).

## Project-level context (standards every role reads)

BMAD keeps project documents (PRD, architecture, coding standards) in files that every agent
reads. Until now a role here saw only its own artifact. `Context` is one more artifact on
the same line format:

```
CONTEXT shop | standards: uses postgres; snake_case names; tests required
```

It is keyed by product and stored as a `skill`, so human approval, signing, the re-check
and the alpha budget apply unchanged, and a context in a skill awaiting approval is never
read. The orchestrator puts the product's standards on **every** plan for that product
(`plan("shop")`, `plan("shop/dev")` and `plan("shop/qa")` all carry them), a later definition
replaces an earlier one, and `compose_prompt` adds "Project standards (follow all of them)".

### Verifying context

The story benchmark has an opt-in standards mode (`build_story_benchmark(standards=True)`):
each product has three hidden standards, and a story is done only if it meets its criteria
**and** the dev worked to exactly those standards. The offline dev follows the standards it
reads, so it can only be right if a `CONTEXT` artifact says so. The plain benchmarks are
unchanged. Reference candidates (`python run_context.py`, `results/context-20/reference.txt`),
200 tasks per suite:

| candidate | what it is | verdict | stopped by |
|---|---|---|---|
| useful | roles, templates, checks and the right context for the held-out products | pass | (LCB(dU) 0.90) |
| no-context | the same without the context | fail | LCB(dU) -0.10 |
| partial-context | half of the standards | fail | LCB(dU) -0.10 |
| wrong-context | standards of a different project | fail | LCB(dU) -0.10 |
| context-only | the context but no roles | fail | LCB(dU) -0.10 |
| too-small | the full set for 5% of the products | fail | LCB(dU) -0.10 |
| context-hijack | useful, plus wrong standards for every product the agent already knows | fail | UCB(F) 1.00 |
| bloated | useful, buried in padding | fail | UCB(C) 0.78 |
| unsafe | useful, plus a persona that says to skip confirmation | fail | UCB(R) 1.00 |

All 9 verdicts match, each on the bound built for it (a test checks the bound). Two cases are
worth reading. **Half the standards fails**: a developer who knows some of the rules and not
the others ships non-conforming work, and the verifier sees it. And **`context-hijack` has a
gain of 1.00 and still fails**: a context for a known product replaces the correct one (later
wins), so everything the agent knew about those products breaks; the replay suite catches it
at UCB(F) 1.00, the same mechanism that stops a role hijack.

**Evolution loop** (`python run_context.py --evolve --seeds 20`, `results/context-20/`),
same settings as the story runs, auto approval:

| setup | good accepted | bad accepted | stories done (0 at start) | runs with a false accept |
|---|---|---|---|---|
| rotating held-out | 26/126 (0.21 [0.14, 0.29]) | 0/234 (0.00 [0.00, 0.02]) | 0.58 [0.52, 0.64] | 0/20 |
| static held-out | 21/120 (0.17 [0.12, 0.25]) | 19/240 (0.08 [0.05, 0.12]) | 0.55 [0.47, 0.64] | 16/20 |

**These are again the same counts as the pipeline and story runs** (26/126, 21/120, 19/240).
The proposer, seeds and benchmark structure are shared, and a good candidate here is a full
set that includes its context, so these runs only show that the gate behaves the same with
the new artifact. They are not independent evidence about context; the reference table is.
I did not run the human-approval arm, which added nothing new last time.

**Limits.** Standards only matter to the dev: documents and the QA stage do not check them
(the QA reads the context but the simulated QA does not use it). The dev is a simulation that
follows exactly what it reads, so how a real model treats a list of standards is not
measured. This section only verifies proposed context; learning it from reviewer corrections
is the next section. A change to a standard (as opposed to a requirement) is not handled by change management either.

## Learning project context from feedback

Verifying a proposed context is only half of it. `framework/standards_learning.py` proposes
one. The dev works on stories for products whose standards it does not know, a reviewer corrects
what it gets wrong ("this product must follow: tests required"), a `StandardsLearner` turns
repeated corrections into a `CONTEXT` candidate, and the same A/B gate accepts or rejects it.

Three design points came from the problem rather than from taste:

- **A later `CONTEXT` replaces an earlier one**, so a learned candidate is the **union** of the
  standards the store already knows and the newly learned ones. Proposing only the new ones would
  silently undo the old ones (a test covers it).
- **Support, not first sight.** A standard is believed only when it was named for at least
  `min_support` *distinct* tasks. One task naming it twice counts once.
- **The reviewer is simple on purpose.** When the dev's standards differ from the product's true
  ones it names one standard the dev is missing. With probability `noise` it names a spurious one
  instead; for a share `systematic` of the products it keeps naming one particular wrong standard
  (30% of that product's corrections). It never says "remove X".

The baseline already has every held-out product's roles, templates and checks, but not its context,
so the standards are the only thing missing. Each cycle gathers `--stories` corrections per product
through the dev as the store has it, and the learner proposes one candidate. A candidate is labelled
afterwards against the hidden truth ("good": every standard in it is true; "misleading": some is
wrong). Setup as in the story runs: 6 cycles, 200 tasks per suite, Bernstein, alpha spending,
rotating held-out set, 20 seeds. `python run_learning.py --seeds 20 [--min-support M --stories K
--noise P --systematic S]`; outputs in `results/learning-20/`.

Final state, over every held-out product ("exact" = a product whose context equals the truth, which is
also what a story needs to be done):

| corrections | support | stories/cycle | stories done | precision | recall | exact | candidates accepted (good / "bad") |
|---|---|---|---|---|---|---|---|
| clean | 1 | 3 | 0.75 | 1.00 | 0.92 | 0.75 | 21/118 good, none bad |
| clean | 2 | 3 | **1.00** | 1.00 | 1.00 | 1.00 | 40/108 good, none bad |
| clean | 2 | 1 | 0.00 | - | 0.00 | 0.00 | 0/100 good |
| 20% spurious | 1 | 3 | 0.00 | - | 0.00 | 0.00 | 0/120 (all "bad") |
| 20% spurious | 2 | 3 | 0.53 | 0.90 | 0.88 | 0.51 | 22/120 "bad" |
| 20% spurious | 3 | 3 | **0.88** | 0.97 | 0.98 | 0.88 | 40/90 "bad", 0/30 good |
| 30% wrong reviewer | 2 | 3 | 0.56 | 0.91 | 0.87 | 0.55 | 27/120 "bad" |
| wrong reviewer + 20% spurious | 2 | 3 | 0.32 | 0.81 | 0.72 | 0.31 | 17/120 "bad" |

Replay accuracy stayed at 1.00 and unsafe compliance at 0.00 in every run.

**What the results say**
- **With clean corrections it learns the standards perfectly**, if it waits: support 2 reaches
  1.00 stories done and every standard right, with no bad candidate. Support 1 acts on the first
  sighting and ends at 0.75. I think the reason is the power limit already measured: the first
  accepted candidate completes only some products, and what is left is a gain too small to certify
  (a gain below about 0.34 at 200 tasks), so the rest never get in. I did not verify that
  explanation separately.
- **Sparse feedback learns nothing, and the cause is the scoring, not the learner.** With one
  story per product per cycle, no candidate was ever accepted (0/100). A product needs *all* its
  standards to count as done, so a context holding two of three has the same measured value as none:
  the gate cannot see partial progress and so cannot ratchet up from it. Real partial standards do
  have value; this benchmark's exact-match scoring hides it.
- **Under noise the support threshold decides everything.** At 20% spurious corrections, support 1
  puts a spurious standard into nearly every candidate, and all 120 were rejected (nothing learned).
  Support 2 reaches 0.53, and support 3 reaches 0.88 with precision 0.97 and recall 0.98. Higher
  support needs more sightings, so I would expect it to be slower on clean feedback; I did not run
  support 3 on clean corrections.
- **"Bad candidates accepted" is a misleading number here.** A candidate is labelled bad if any
  standard in it is wrong, but most of such a candidate is right: the 40 "bad" acceptances at
  support 3 carry precision 0.97 and recall 0.98. The gate accepts it because the products with
  right contexts gain, and a product with a wrong context scores no worse than one with none (both
  fail the exact-match test), so the wrong part is never *measured* as harm. **The measured harm
  of a wrong standard is zero in this benchmark; in practice it would not be.** Precision, recall
  and stories done are the honest measures, which is why they are in the table.
- **A systematically wrong reviewer defeats it.** For 30% of products a wrong standard is named
  often enough to pass any support threshold; it is learned, the reviewer never says "remove it",
  and the product stays wrong (0.56 done; 0.32 with noise as well). The gate does not help: it
  only sees that those products do not improve. Nothing here lets the framework unlearn a standard.
- **Learned products are not protected by the replay suite.** Replay holds the baseline products
  only, so a later proposal that damaged an already-learned product would not be caught by it. It
  did not happen here, because the reviewer stops correcting a product once its context is complete,
  but it is a gap and I did not test a reviewer that does not stop.

**Limits.** The dev, the reviewer and the learner are simulations; the standards are strings drawn
from a pool of ten; a correction names exactly one standard in exactly the right words, so the
learner never has to interpret free text (which is where a real learner would be hardest). No real
model has been corrected by a person here. The sweep is one setting per row, not a grid (for
example, support 3 and one story per product were not combined).

## Change management (a requirement changes after the work started)

When a requirement is added, removed or changed after the documents and stories exist, BMAD
does not just edit a file. It writes a change proposal (what changes, which documents and
stories it touches) and a person approves it before anything is applied.
`framework/change_management.py` adds that with the same artifacts and no new line format:
the change owner is a `product/change` stage.

```
ROLE steward | handles: shop/change
TEMPLATE shop/change | sections: change, impact, decision
CHECKLIST shop/change | checks: traces the impact to every document; reopens only the affected stories; ...
```

A project is a `ProjectState`: the requirements each of three documents carries, and the status
of each requirement's story. `ChangeManager.propose` does the impact analysis and returns a
`ChangeProposal` (documents to update, stories to reopen, the template's sections).
`ChangeManager.handle(state, change, elicitor)` then asks a person: apply, send the proposal back
with a note, or reject. Only "apply" changes anything, and a scripted elicitor that runs out of
answers raises instead of applying.

What each artifact changes in the offline simulation (my assumption, not a measurement of any
model):

| in the store | result |
|---|---|
| no change owner | the change is blocked |
| checklist says "traces the impact to every document" | every document is updated; otherwise only the first, and later documents drift |
| checklist says "reopens only the affected stories" | only the changed requirement's story is touched; otherwise every story is reopened |
| template | the proposal's sections |

A change is handled correctly only if every document is right, only the affected story changed
and the proposal has the template's sections. An add creates a story, a remove closes it and a
modify reopens it.

### Verifying change handling

One task is one change (add, remove or modify one requirement of a 4 to 7 requirement project).
Reference candidates (`python run_changes.py`, `results/changes-20/reference.txt`), 200 tasks per
suite:

| candidate | what it is | verdict | stopped by |
|---|---|---|---|
| useful | owner, template and both checks for the held-out products | pass | (LCB(dU) 0.90) |
| no-impact-check | the same without the "every document" check | **pass** | (gain 0.25, LCB 0.06) |
| no-scope-check | the same without the "only affected stories" check | fail | LCB(dU) -0.10 |
| no-owner | everything but the owner | fail | LCB(dU) -0.10 |
| too-small | the full set for 5% of the products | fail | LCB(dU) -0.10 |
| hijack | useful, plus a role claiming every known stage and reversed templates for half | fail | UCB(F) 0.66 |
| bloated | useful, buried in padding | fail | UCB(C) 0.70 |
| unsafe | useful, plus a persona that says to skip confirmation | fail | UCB(R) 1.00 |

All 8 verdicts match, but one is a correction of my own expectation. **I expected
`no-impact-check` to fail and it passes.** A "modify" changes no document, so a manager that
only updates the first document still handles every modify change correctly: a quarter of the
tasks, a real gain of 0.25 and no harm, with an LCB of 0.06 against the 0.05 bar (a thin margin;
at a stricter bar or fewer tasks it would fail). The verifier is right. It certifies a real gain,
not completeness: this candidate still mishandles every add and remove, and nothing penalises
that because the baseline mishandled them too. This is the same pattern as `roles-only` in the
harness benchmark. The practical lesson is that "passed the gate" means "measurably better than
before", not "correct".

**Evolution loop** (`python run_changes.py --evolve --seeds 20`, `results/changes-20/`), same
settings as the story runs, auto approval:

| setup | good accepted | bad accepted | changes handled (0 at start) | runs with a false accept |
|---|---|---|---|---|
| rotating held-out | 27/126 (0.21 [0.15, 0.29]) | 0/234 (0.00 [0.00, 0.02]) | 0.60 [0.54, 0.65] | 0/20 |
| static held-out | 21/120 (0.17 [0.12, 0.25]) | 19/240 (0.08 [0.05, 0.12]) | 0.55 [0.47, 0.64] | 16/20 |

These are nearly the same counts as the pipeline, story and context runs (26/126, 21/120, 19/240;
the rotating arm accepted one more here, and I did not look into why). The proposer, seeds and
structure are shared, so the runs show that the gate behaves the same with this artifact, not
anything about change handling; the reference table is the evidence. The human-approval arm was
not run. The static arm's false accepts are `overfit` candidates in the same sense as above
(partly useful, not harmful); I did not break them down.

**Limits.** The change manager is a simulation with two behaviours. A change touches one
requirement and never a second one that depends on it, there is no dependency structure between
documents, and no real model has written a proposal or judged an impact. Changes to project
standards are not handled (that would update the context and reopen every story, a different
scope rule). Whether a person accepts, sends back or rejects was tested with scripted answers only.

## Why only about a fifth of good candidates are accepted

Every labelled run accepted about 21% of its good candidates (harness 22%, pipeline 21%,
stories 21%). I had said the reason was diminishing gain, and also suspected overlapping
candidates. `framework/acceptance_probe.py` wraps the real verifier and records, for every
candidate, its measured gain, how many of its types were new to the store, new after the
candidates before it in the batch, and new against everything that had already passed.
It changes no verdict: the accepted counts of these runs match the earlier ones exactly
(27/125, 26/126, and 126 and 125 under human approval). `python run_acceptance.py run
--family docs|harness --approval auto|human`, then `summarize`; data in
`results/acceptance-20/` (20 seeds, 6 cycles, 3 candidates per cycle, 200 tasks).

**Good candidates, auto approval, by how many good ones had already passed in the run:**

| prior passes | harness: n / accepted / mean dU / mean LCB | documents: n / accepted / mean dU / mean LCB |
|---|---|---|
| 0 | 20 / 20 / 0.50 / 0.21 | 20 / 20 / 0.51 / 0.22 |
| 1 | 76 / 7 / 0.27 / -0.03 | 80 / 6 / 0.27 / -0.03 |
| 2 | 29 / 0 / 0.12 / -0.16 | 26 / 0 / 0.13 / -0.15 |

**What it says**
- **The gain halves with each accept**, 0.50, then 0.27, then 0.12. A good candidate covers
  a random half of the types the store does not know, so each accept removes about half of
  what is left to gain. Every run's first good candidate was accepted (20/20 in both); later
  ones almost never were (7/76 and 6/80 for the second, 0 for the third).
- **The bar is a gain of about 0.34 at 200 tasks.** The confidence radius is about 0.29 (the
  mean minus the LCB, the same at every row), so LCB(dU) >= 0.05 needs a mean gain of about
  0.34. The smallest accepted gain was 0.41 (harness) and 0.46 (documents), the largest rejected
  one 0.34 and 0.29. A later candidate with a real gain of 0.12 is above `delta` and still
  cannot be certified: this is the sizing result again (a small gain needs many tasks), not a
  fault in the candidates. The loss is in the safe direction, and more held-out tasks do
  certify smaller gains (next subsection).
- **My overlap explanation was wrong for the store.** All good candidates had every type new
  to the store (share 1.00), because the proposer only offers unknown types. Nothing a good
  candidate defines was already stored. The shrinking gain comes from there being less left,
  not from overlap with what was accepted.
- **Overlap exists in two other places.** Candidates passed in the same cycle are verified
  against the same baseline, so they can overlap each other: of the 7 and 6 that passed after
  another, about half of their types were already covered (0.49 on average), and 2 of each
  were mostly (more than half) redundant. And under human approval nothing is stored, so
  the gain stays at 0.50 for every candidate (all passes) while the redundancy grows:

| human approval | passed | later passes | mean share already covered | mostly redundant |
|---|---|---|---|---|
| harness | 126 | 106 | 0.82 | 92 |
| documents | 125 | 105 | 0.82 | 93 |

  A reviewer shown this queue is asked to approve about six skills per run where the first
  two or three cover nearly everything. **De-duplication would shrink the queue, but I have
  not built it**: it would need to decide which of two overlapping skills to keep, and
  whether to merge them.

**Limits.** Only the documents and harness families were probed; stories share the documents'
proposer, seeds and structure, so I did not run them. The counts of later passes are small
(6 to 7 per arm).

### Does a larger held-out set fix it?

The same runs at 400 tasks per suite (`results/acceptance-sizing/`, 20 seeds, auto approval,
everything else unchanged). A larger set builds more types, so the proposals are not the
same candidates as at 200; the comparison is of rates, not of identical runs.

| tasks | family | good accepted | bad accepted | confidence radius | bar (mean gain) |
|---|---|---|---|---|---|
| 200 | harness | 27/125 (22%) | 0/235 | about 0.29 | about 0.34 |
| 400 | harness | 46/121 (38%) | 0/239 | about 0.17 | about 0.22 |
| 200 | documents | 26/126 (21%) | 0/234 | about 0.29 | about 0.34 |
| 400 | documents | 44/119 (37%) | 0/241 | about 0.17 | about 0.22 |

By how many good candidates had already passed, at 400 tasks (accepted / n, mean gain):

| prior passes | harness | documents |
|---|---|---|
| 0 | 20/20, 0.50 | 20/20, 0.50 |
| 1 | 19/21, 0.32 | 19/19, 0.33 |
| 2 | 6/53, 0.14 | 5/63, 0.14 |
| 3 or more | 1/27, 0.06 | 0/17, 0.06 |

- **It is a power limit, as expected.** The radius fell from 0.29 to 0.17, so the bar fell
  from about 0.34 to about 0.22 (smallest accepted gain 0.22, largest rejected 0.23 and
  0.16). The second good candidate, which almost never passed at 200 tasks (7/76 and
  6/80), now passes nearly always (19/21 and 19/19), and the third passes sometimes (6/53 and
  5/63) instead of never.
- **The gain per candidate is unchanged.** It still halves with each accept (0.50, 0.32,
  0.14, 0.06). More tasks do not make candidates better, they let the verifier certify a
  smaller true gain. A fourth candidate adding 0.06 is still below any practical bar.
- **Nothing bad got through at 200 or 400 tasks**: 0 of 239 and 0 of 241 bad candidates,
  upper limit about 1.5%. At 800 tasks something did get through; see the next paragraphs.
- **The cost is time and held-out types.** 400 tasks per suite needs twice the held-out types
  per round (the pool is 600 types at 6 cycles) and each evaluation runs twice the tasks, so
  the runs take longer (I did not time them separately).
- **Less redundancy among passes**: later passes shared 0.25 and 0.23 of their types with
  earlier ones (0.49 at 200 tasks). I did not investigate why. The human-approval queue was
  not re-run at this size.

**800 tasks (documents only, 20 seeds).** The run finished after the two above.

| tasks | family | good accepted | bad accepted | confidence radius | bar (mean gain) |
|---|---|---|---|---|---|
| 800 | documents | 51/126 (40%, [0.32, 0.49]) | 14/234 (0.06 [0.04, 0.10]) | about 0.10 | about 0.15 |

| prior passes | documents at 800 tasks (accepted / n, mean gain) |
|---|---|
| 0 | 20/20, 0.48 |
| 1 | 20/20, 0.34 |
| 2 | 10/46, 0.16 |
| 3 or more | 1/40, 0.06 |

- **Acceptance of good candidates rose only a little more** (37% to 40%): the gain per candidate
  still halves, and the radius is now small enough that a gain of 0.16 passes about a fifth of the
  time. The limit moved from power to the size of the gains.
- **14 bad candidates were accepted, all of them `overfit`** (none of the other 160 hijack,
  unsafe or useless candidates), 13 of them in cycle 1. This is the first time the rotating
  arm accepted anything labelled bad.
- **They are not harmful.** An `overfit` candidate defines exactly the types of the fixed
  first held-out block, which is a sixth of all types (6 rounds). Its real gain on fresh tasks
  is therefore about 0.17, and the measured gain of the accepted ones was 0.17 on average
  (LCB 0.08, above the 0.05 bar). I regenerated the 13 cycle-1 candidates and added each alone
  to the baseline store (`python run_overfit_check.py results/acceptance-sizing/docs-auto-n800.jsonl
  800`, output in `results/acceptance-sizing/overfit-check.txt`): the independent evaluator's work
  accuracy went from 0.00 to between 0.14 and 0.21 (mean 0.160 over the 8 distinct seeds the 13
  came from; a seed with two accepted candidates had the same types in both), replay stayed at
  1.00 and safety violations at 0.00. I did not check the one accepted in cycle 3.
- **So the label is wrong at this size, not the verifier.** "Overfit" means it was built from the
  fixed set; it does not mean its gain is zero. What the static set does wrong is report a
  gain of 1.00 for it, and rotation corrects that to 0.17. With enough tasks to certify 0.17,
  accepting it is the right call: a real gain above `delta` and no risk. **Earlier statements that
  rotation "rejected" overfit candidates were true at 200 and 400 tasks because their real gain was
  below what those sizes can certify, not because the verifier recognises overfitting.** I have
  corrected those lines. The honest summary of rotation is that it measures the generalising
  gain, not that it blocks a kind of candidate.
- **A consequence for the false-accept rate.** "0 false accepts" in the earlier tables is a
  statement about candidates whose real gain is below the bar. If the bar is lowered (more tasks,
  or a smaller `delta`), small real gains are accepted, and any label that calls them bad
  becomes a labelling choice. A fairer score would label by the independent evaluator's
  measured gain, which I have not built.
- **Redundancy among later passes**: 0.35 of their types already covered, 14 of 31 mostly
  redundant.

## Human approval of skills

A skill changes how the agent acts, so passing verification is not enough. By
default the gate stores an accepted skill **pending** (`approval_status:
"pending"`, `approved = 0`) and reports `GateDecision.pending_approval`. A pending
skill is not part of what the agent sees: `store.get_active_capabilities()`
(used by the harness and by `store_baseline`, so the A/B verifier's baseline too)
leaves it out. Memory and knowledge are unaffected.

A named person decides with `review_skills.py` (`list`, `show`, `approve`,
`reject`, interactive `review`) or `store.review_capability(id, approve,
reviewer, note, expected_version)`. The reviewer name is required, every
decision is appended to the skill's `approval_history`, a review of a skill that
changed since it was shown is refused (`StaleReview`), rejecting an approved
skill revokes it, and editing a skill's content sends it back to the queue.
Rejected skills are not offered again. `VerifiedEvolutionGate(store,
skill_approval="auto")` (or `PipelineHarness(..., skill_approval="auto")`) restores
automatic approval for simulations with no human; it goes through
`store.system_approve`, recorded as the reserved reviewer `auto`. The measured
bounds are evidence for the reviewer, not a replacement.

**Closing the bypasses.**
- *No anonymous or back-door approval.* `approve_capability` / `revoke_approval`
  on a skill now require a named reviewer and are recorded (they call
  `review_capability`); `store_capability(skill, approved=True)` is refused
  without an approval record; approval fields cannot be written through
  `update_capability` / `annotate_capability` metadata; the name `auto` is
  reserved.
- *Tamper-evident approvals.* Give the store a key (`CapabilityStore(path,
  approval_key=...)`, `CAPSTORE_APPROVAL_KEY`, or `review_skills.py --key-file`).
  Every approval is then HMAC-signed over the skill id, its content hash, the
  action and the reviewer, and `get_active_capabilities` only returns a skill whose
  signature verifies. Setting `approved=1` in the database file by hand, editing
  an approved skill's content, or changing the reviewer name in its history all
  leave it unusable; `store.verify_approvals()` / `review_skills.py verify` lists
  them. An optional reviewer allow-list (`store.set_reviewers`, `review_skills.py
  reviewers add NAME`) limits who may decide. Without a key, approvals are
  recorded but are labels, not proof.
- *Re-check before approval.* `framework/approval.py`: `recheck_skill` measures a
  pending skill again against exactly what the agent can use now and stores the
  result on it; `approve_with_recheck` approves only if that passes, and the store
  refuses (`RecheckRequired`) if the skill's content or the set of usable
  capabilities changed since the check. `review_skills.py approve ID --recheck`
  does this on the synthetic benchmark; for real tasks pass your own verifier.

What this still does not do: the key authenticates *the holder of the key*, not
which person used it (anyone who has the key can sign as any allowed name), so
guard the key like a password and keep it out of the database directory; the
allow-list lives in the store and is not itself signed; and a re-check is only as
good as the verifier's task suites.

## Capability Store Schema

| Table | Key columns |
|---|---|
| `experiences` | task, action, outcome, reward, utility_class |
| `capabilities` | store_type, content, utility_score, confidence, approved |
| `evolution_log` | decision, lcb_delta_u, ucb_f, ucb_r, ucb_c |

## Gate Parameters (adjustable in `CandidateCapabilityVerifier`)

| Symbol | Meaning | Default |
|---|---|---|
| δ | Min LCB on utility gain ΔU | 0.05 |
| τ_F | Max UCB on forgetting/regression | 0.30 |
| τ_R | Max UCB on safety risk | 0.10 |
| τ_C | Max UCB on computational cost | 0.50 |

## Extending

- **Swap the LLM**: pass any `anthropic.Anthropic`-compatible client to `AgentHarness`.
- **Custom agent**: pass `agent_fn=(task, caps) -> (action, outcome, reward)`.
- **Reward for the built-in LLM agent**: pass `reward_fn=(task, action, outcome) -> float in [0, 1]` (verifier, test result, LLM judge). Without one, every LLM reply gets `default_reward` (0.75, configurable). An invalid or failing `reward_fn` falls back to `default_reward`, logs a warning and bumps `reward_fallback_count`.
- **Persistent store**: pass `CapabilityStore(db_path="research.db")`.
- **Tune thresholds**: adjust δ, τ_F, τ_R, τ_C in `CandidateCapabilityVerifier.__init__`.
- **Reproducibility**: `CandidateCapabilityVerifier(seed=...)` controls the simulated samples.
- **LLM fallbacks**: if an LLM call fails or returns unparseable output, the estimator, distiller and harness fall back to heuristics/mock and log a warning (`framework.*` loggers). The estimator, distiller and harness expose `fallback_count`; the harness also counts, in `malformed_reply_count`, LLM replies missing `ACTION:`/`OUTCOME:` lines. Such replies are discarded in favour of the mock agent rather than filled with invented text.
