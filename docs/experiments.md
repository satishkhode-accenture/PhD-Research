# Evolution loop, experiments and plots

Moved out of the [README](../README.md); the text is unchanged.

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
