# What each test file checks

Moved out of the [README](../README.md). Run everything with `python -m pytest -q`.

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
| `test_approval_queue` | what each pending skill adds against usable and earlier pending skills, redundant skills, the most-new-types order, approve-all and de-duplicating reviewers (rejection with a reason, never rejecting a skill that adds a type), the new-share threshold, the coverage line in `review_skills.py list`, the recheck policy (rejects with the measured reason) and the batch policy (one joint test decides the whole queue) |
| `test_live_pipeline` | screening on its own tasks (disjoint from the final test, or shared, or rejected), feedback and reward, poison/conflict rates, text-based labels, a clean run that learns without forgetting, poisoned feedback distilled into an unsafe candidate and blocked, quarantine salvaging a poisoned batch, doing nothing on clean feedback, and showing the gate only parents and merged candidates |
| `test_harness` | mock and LLM agents, full cycles, rejected/dropped paths, console-encoding safety |
