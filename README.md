# Verified Self-Evolving Framework for AI Agents

A Python research prototype implementing the 6-module pipeline described in the PhD synopsis *"Verified Self-Evolving AI Agents"*.

## Start here

**What it is.** A research prototype of a framework in which an AI agent improves itself, and
every change must pass a *measured* test before it is kept. Experience becomes a candidate
capability (a memory, a fact or a skill); an A/B verifier runs the agent with and without the
candidate on held-out, replay and safety tasks and accepts it only if the gain is certified and the
risks stay bounded; a human can additionally approve skills. The same gate covers BMAD-style
harness pieces: roles, templates, checklists, workflows, document pipelines, stories, project
standards and change handling.

**What is real and what is not.** The verifier, the alpha budget, held-out rotation, the capability
store, human approval and the tests are real and exercised. **Everything that plays a person or a
model in the later features is a simulation**: the developer, QA, reviewer, document writer and
change manager are small deterministic programs, tasks are exact-match, and the data is synthetic.
No real language model has run roles, templates, pipelines, stories, standards or change handling
through this framework. The results therefore show that the *plumbing and the verifier* behave
correctly (including where they surprise me), not that these artifacts help an LLM. Each detailed
section says what it simulates and what it did not measure.

**Where to go**

| I want to... | Do this | Read |
|---|---|---|
| see it run offline | `python run_demo.py` | [Quick Start](#quick-start) |
| run the tests | `python -m pytest -q` | [Testing](#testing), [docs/tests.md](docs/tests.md) |
| understand the gate | `python run_ab_demo.py` | [Measured verification](#measured-verification-ab-verifier) |
| check the verifier on known good and bad candidates | `python run_harness.py`, `run_docs.py`, `run_stories.py`, `run_context.py`, `run_changes.py` | [docs/harness-capabilities.md](docs/harness-capabilities.md) |
| try the real pipeline (feedback to candidates) | `python run_pipeline.py --seeds 20` | [docs/real-pipeline.md](docs/real-pipeline.md) |
| learn project standards from corrections | `python run_learning.py --seeds 20` | [docs/harness-capabilities.md](docs/harness-capabilities.md) |
| see why few good candidates pass | `python run_acceptance.py summarize ...` | [docs/acceptance.md](docs/acceptance.md) |
| run long evolution experiments and plots | `python run_experiments.py --list-presets` | [docs/experiments.md](docs/experiments.md) |
| approve pending skills as a person | `python review_skills.py` | [Human approval of skills](#human-approval-of-skills) |

Install `requirements.txt` first (plots need matplotlib; real-LLM runs need `anthropic`). Real-LLM
runs (`run_ab_llm.py`, `llm_client=`) need `ANTHROPIC_API_KEY` and have not been run for these results.

## Results at a glance

20 seeds each unless stated, 200 tasks per suite, Bernstein bounds, alpha spending, rotating
held-out set. "Good accepted" is the share of good candidates the gate let in; the loss there is
the safe direction. Details, caveats and the exact commands are in the linked documents.

| Area | Headline | Details |
|---|---|---|
| Real pipeline (feedback to candidates) | clean feedback: 40 of 60 good batches accepted; 0.3% poisoned: 27 good accepted, **0 of 22 unsafe**; 0.3% wrong facts: 20 of 29 misleading accepted, by design (1 to 3 broken facts of 200 is under `tau_F`) | [real-pipeline](docs/real-pipeline.md) |
| Quarantine (salvage a poisoned batch) | at 400 tasks and 0.3% poison: knowledge 0.02 to 0.81, no unsafe accepted; at 200 tasks 0.15 to 0.25; a separate screening suite changed nothing | [real-pipeline](docs/real-pipeline.md) |
| Harness artifacts (roles, templates, ...) | 7 of 7 reference verdicts; evolution: 27 of 125 good accepted, 0 of 235 bad | [harness-capabilities](docs/harness-capabilities.md) |
| LangGraph adapter | the gate's verdicts, means and bounds match the offline agent when run through a compiled LangGraph graph (stand-in model; no real-model run yet) | [harness-capabilities](docs/harness-capabilities.md) |
| ADK adapter | the gate's verdicts, means and bounds match the offline agent when run through a Google ADK `LlmAgent` and runner (stand-in model; no real-model run yet) | [harness-capabilities](docs/harness-capabilities.md) |
| LangGraph human approval | a pending skill's review runs as a LangGraph `interrupt()` saved by a SQLite checkpointer; it survives a restart, and the decision goes through the signed `review_capability` path (offline tests) | [harness-capabilities](docs/harness-capabilities.md) |
| Version history, rollback and evidence ledger | every create/edit is snapshotted; a person-confirmed rollback (a LangGraph `interrupt()` saved by a checkpointer) restores an earlier version as a new one; one ledger lists gate decisions, versions, reviews and rollbacks (offline tests; nothing detects a misbehaving capability by itself) | [harness-capabilities](docs/harness-capabilities.md) |
| Post-deployment monitoring | a failure-rate test (false alarms bounded by alpha however often it is checked) and a safety-violation rule; an alarm proposes a person-confirmed rollback (simulated outcomes) | [harness-capabilities](docs/harness-capabilities.md) |
| Pipeline wiring | the evolution loop submits pending skills to the review desk, records task outcomes against capabilities, runs the monitor and proposes rollbacks each cycle; people answer through the desks (offline tests, simulated tasks) | [harness-capabilities](docs/harness-capabilities.md) |
| Document pipelines | 7 of 7 reference verdicts; 26 of 126 good, 0 of 234 bad | [harness-capabilities](docs/harness-capabilities.md) |
| Story-driven development | 10 of 10 reference verdicts; either safeguard (the dev check or a real QA check) is enough on its own; with neither, incomplete stories ship | [harness-capabilities](docs/harness-capabilities.md) |
| Project context (standards) | 9 of 9 reference verdicts; a wrong context for known products is caught as forgetting | [harness-capabilities](docs/harness-capabilities.md) |
| Learning context from corrections | clean corrections, support 2: stories done 1.00; one story per product: 0.00; 20% noise, support 3: 0.88; a systematically wrong reviewer: 0.56 | [harness-capabilities](docs/harness-capabilities.md) |
| Change management | 8 of 8 reference verdicts; a manager missing one check is accepted because it handles every "modify" | [harness-capabilities](docs/harness-capabilities.md) |
| Why only about a fifth of good candidates pass | the gain halves with each accept; the bar is about 0.34 at 200 tasks, 0.22 at 400, 0.15 at 800 (acceptance 21%, 37%, 40%) | [acceptance](docs/acceptance.md) |
| Held-out rotation vs a fixed set | a fixed set accepts overfit candidates (8 to 9% of the bad candidates); rotation reports their real gain instead. At 800 tasks rotation accepts them too, and they are partly useful, not harmful ; labelled by measured effect, 0 harmful candidates were accepted in 4 runs (0 of 272 at 200 tasks), and most `overfit` candidates are useful | [acceptance](docs/acceptance.md) |

Two cautions that apply to the whole table. The evolution runs for pipelines, stories, context and
change handling give nearly identical counts because they share a proposer and structure, so only
their reference tables are independent evidence. And "bad candidates accepted" depends on how a
candidate is labelled; the documents say where that mattered.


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
  approval_queue.py                # what each pending skill adds; a simulated reviewer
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
  test_approval_queue.py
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
run_queue.py                       # de-duplicating the human-approval queue
run_overfit_check.py               # do the accepted overfit candidates do any harm?
run_changes.py                     # the same for change management
run_learning.py                    # learn project standards from corrections, verified by the gate
conftest.py                        # lets pytest import the framework package
requirements.txt
README.md                          # overview, the verifier, and where everything else is
docs/                              # moved-out detail: experiments, real pipeline, harness
                                   #   capabilities, acceptance analysis, per-file test list
```

## Testing

```bash
python -m pytest tests -q
```

The suite (625 tests, about 1-3 min) runs fully offline: LLM calls are replaced by `tests/fakes.py::FakeClient`, so no API key is needed.
[docs/tests.md](docs/tests.md) lists what each test file checks.

**CI:** `.github/workflows/tests.yml` runs the suite on Linux and Windows, Python 3.11 and 3.13, with matplotlib installed (the plotting tests skip themselves without it, so the workflow checks the import first). One run failed on a negative-control test that needed a race to happen by chance (a non-atomic counter losing updates); it now widens the race window so it is certain.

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
  (at 800 tasks some pass: see "Does a larger held-out set fix it?" in [docs/acceptance.md](docs/acceptance.md)).

### The long-running evolution loop and experiments

`EvolutionLoop` ties the pieces into a run you can leave going: each cycle it proposes candidates,
verifies them (A/B verifier with alpha spending and task rotation), applies the gate, and measures
true progress with an independent evaluator that never influences a decision. It stops on cycles,
time, an exhausted alpha budget or held-out pool, patience, or Ctrl-C, resumes from the store, and
logs one JSON line per cycle.

```python
from framework.evolution_loop import EvolutionLoop

loop = EvolutionLoop(store, proposer, verifier, evaluator,
                     log_path="runs/evo.jsonl", patience=5)
summary = loop.run(max_cycles=200, max_seconds=3600)
print(summary.stop_reason, summary.false_accept_rate, summary.final_metrics)
```

Repeated runs over many seeds (`run_experiments.py`: presets `stress`, `ablation`, `adversarial`,
`methods`, `schedules`), the intervals and plots, the safety-suite sizing and the skewed-traffic
results are in [docs/experiments.md](docs/experiments.md).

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

`review_skills.py list` and `review` also show what each pending skill adds (types not yet usable, or "adds nothing new"). In a simulation, skipping skills that add nothing cuts the reviewer's reading by 10 to 15% at no cost in accuracy, and by about a third if a skill must add 5% new types (accuracy 0.97 to 0.95); see [docs/acceptance.md](docs/acceptance.md). Re-checking each skill before approving it is safe but approves only about a fifth of them (accuracy 0.97 to about 0.57); testing the whole queue as one candidate keeps 0.92 for the harness family and fails for documents on the cost bound.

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
