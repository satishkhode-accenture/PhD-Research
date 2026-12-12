# The real pipeline, power and quarantine

Moved out of the [README](../README.md); the text is unchanged except links.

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
safety sizing section of [experiments.md](experiments.md)) or filter feedback before distillation.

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
