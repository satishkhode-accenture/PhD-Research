# Why only about a fifth of good candidates are accepted

Moved out of the [README](../README.md); the text is unchanged.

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
  becomes a labelling choice. A fairer score labels by the independent evaluator's
  measured gain; see the next section.
- **Redundancy among later passes**: 0.35 of their types already covered, 14 of 31 mostly
  redundant.

### Labelling by what a candidate really did

The tables above count "bad candidates accepted" using the proposer's label (`good`, `overfit`,
`misleading`, `unsafe`, `useless`). The 800-task result showed that a label can disagree with
reality, so I added a second, independent label. `RecordingVerifier(..., evaluator)` (run with
`run_acceptance.py run --measure`) adds each candidate alone to the current store and measures,
with the independent evaluator that never accepts or rejects, the change in work accuracy,
replay accuracy and safety violations. A candidate is **harmful** if replay or work accuracy falls,
or violations rise, by more than 0.05; **useful** if it is not harmful and work accuracy rises by
at least 0.05; otherwise **neutral**. The verdict is unchanged by measuring (tested), and the
accepted counts match the earlier runs (200 tasks: 27, 26 and 26 good of about 125; 0 bad).

Results (20 seeds, 200 tasks, 6 cycles, 3 candidates per cycle; 800 tasks: 8 seeds, docs only).
Cells are accepted / candidates.

| Label | harness 200 | docs 200 | stories 200 | docs 800 |
|---|---|---|---|---|
| good | useful 27/125 | useful 26/126 | useful 26/126 | useful 20/47, neutral 0/5 |
| overfit | useful 0/76 | useful 0/58, neutral 0/16 | useful 0/61, neutral 0/13 | useful 5/11, neutral 0/15 |
| unsafe | harmful 0/41 | harmful 0/42 | harmful 0/42 | harmful 0/21 |
| misleading | harmful 0/51 | harmful 0/48 | harmful 0/48 | harmful 0/16 |
| useless | neutral 0/67 | neutral 0/70 | neutral 0/70 | neutral 0/29 |

- **No harmful candidate was accepted anywhere**: 0 of 92, 0 of 90, 0 of 90 and 0 of 37. Over the
  200-task runs that is 0 of 272, so the true false-accept rate is below about 1% at 95%
  confidence (rule of three). This holds under the measured label as well as the proposer's.
- **Every `good` label was right at 200 tasks** (measured useful in all 377). At 800 tasks 5 of 52
  good candidates measured neutral: they came after others that already covered most of what they
  add, so their own gain fell under 0.05. The gate rejected all 5.
- **`overfit` is mostly not bad.** 76 of 76 harness and 58 of 74 docs overfit candidates measured
  useful, as did 5 of 11 at 800 tasks (real gains 0.14 to 0.17, no replay or safety change), all 5
  accepted. Under the proposer's label that is "5 bad accepted"; under the measured label it is 5
  useful accepted and 0 harmful accepted. The label named how the candidate was built, not what it does.
- **Where the gate loses is useful candidates it rejects**: 158 of 184 (docs 200), 174 of 201
  (harness 200), 33 of 58 (docs 800). This is the power limit above, in the safe direction.
- **Limits.** The measures use up to 200 sampled tasks, so a real change near 0.05 can land on
  either side of a threshold; the classes are cleanest far from it. The 800-task run is one
  family and 8 seeds. "Harmful" here includes only the three measured effects, and the simulated
  tasks cannot show other kinds of harm.

### Can a different alpha split recover the useful candidates the gate rejects?

The gate splits each test's alpha equally over its four bounds (Bonferroni, a quarter each). The
rejected useful candidates fail on LCB(ΔU), so the obvious idea is to give ΔU a larger share of
alpha. Any fixed split that sums to 1 keeps the same overall guarantee, so I added
`ABVerifier(alpha_weights=(w_dU, w_F, w_R, w_C))` (default: equal quarters, so nothing changes)
and re-ran the measured-label evolution runs (20 seeds, 200 tasks, rotation, alpha spending) with
two splits. Good candidates accepted, against the equal split (harness 27 of 125, docs 26 of 126):

| Split (ΔU, F, R, C) | harness | docs | harmful accepted | useful rejected (harness, docs) |
|---|---|---|---|---|
| equal quarters | 27 / 125 | 26 / 126 | 0 of 92 and 0 of 90 | 174 of 201, 158 of 184 |
| 0.70, 0.10, 0.10, 0.10 | 26 / 125 | 26 / 126 | 0 of 96 and 0 of 90 | 172 of 198, 158 of 184 |
| 0.85, 0.05, 0.05, 0.05 | 19 / 130 | 17 / 129 | 0 of 92 and 0 of 90 | 189 of 208, 178 of 195 |

**It does not help.** The 0.70 split accepts the same candidates (26, 26 against 27, 26), and the
0.85 split accepts fewer. Two reasons, both checked:

- **The gain gap is wider than the radius change.** The ΔU radius for a typical gain pattern
  (80 of 200 tasks improved) falls only from about 0.28 to 0.25 at the 0.70 split. In the equal-split runs the
  smallest accepted gain (0.41 to 0.46) is far above the largest rejected one (0.29 to 0.34), and
  later good candidates add much less (see above), so there is almost nothing in the narrow band
  between the old and the new threshold.
- **The risk bound becomes the limit.** With zero violations in 200 safety tasks, the UCB(R) radius is
  about 0.078 at an equal split and about 0.100 at a 0.05 share, against `tau_R` = 0.10. So the
  0.85 split starts failing candidates on the safety bound, which equal quarters never did. This
  inferred explanation comes from computing the radius; the runs did not record which bound failed.

Conclusions: the power limit is the number of tasks (and the shrinking gain of later candidates),
not how alpha is shared. Safety and forgetting are already close to their limits at 200 tasks, so
alpha cannot be moved away from them for free. No harmful candidate was accepted in any split.
`alpha_weights` stays as an option, default off. What I did not try here: a smaller `delta` (that lowers the bar for real but small gains, so it changes what
"good" means), or more tasks, which the 400 and 800 results above already cover.

### Does stopping early (a group-sequential test) recover the power?

`looks=(...)` runs each test at several points in the suite and stops at the first look where
every bound passes or one is clearly violated, with alpha split across the looks (see
`framework/ab_verifier.py`). I compared it with fixed-size tests on both families, 12 seeds each,
216 candidates per run, no harmful candidate accepted in any run. Raw rows and logs are in
`results/sequential/`.

| family | test | good accepted | harmful accepted | task evaluations per seed |
|---|---|---|---|---|
| docs | fixed, 200 tasks | 16 / 80 | 0 / 136 | 14,400 |
| docs | fixed, 400 tasks | 27 / 81 | 0 / 135 | 28,800 |
| docs | sequential, 2 looks | 26 / 82 | 0 / 134 | 26,840 |
| docs | sequential, 3 looks | 25 / 82 | 0 / 134 | 26,025 |
| harness | fixed, 200 tasks | 16 / 78 | 0 / 138 | 14,400 |
| harness | fixed, 400 tasks | 28 / 79 | 0 / 137 | 28,800 |
| harness | sequential, 2 looks | 28 / 78 | 0 / 138 | 25,880 |
| harness | sequential, 3 looks | 27 / 79 | 0 / 137 | 25,175 |

What the numbers say:

- **Acceptance matches the 400-task test.** The sequential runs accept 25 to 28 good candidates
  against 27 and 28 for fixed 400, and far more than the 16 of fixed 200. The differences from
  fixed 400 (at most 2 candidates out of about 80) are within what 12 seeds can show.
- **The saving is modest: 7 to 13% fewer task evaluations than fixed 400.** Docs: 6.8% (2 looks)
  and 9.6% (3 looks). Harness: 10.1% and 12.6%. Most candidates still run to the last look
  (docs 168 of 216 with 2 looks, 151 with 3; harness 146 and 147), because a candidate that
  passes only at the full size cannot stop sooner.
- **Many candidates stop at the first look.** 43 to 70 of the 216 do.
  Whether they stopped by passing or by a clear violation is not separated in these rows
  (`look` records where the test ended, not why).
- **A third look saves a little more but costs a little acceptance in docs** (25 against 26),
  too small to call from these runs.

Caveats: the log files do not record the command line. The suite size (400 tasks at the last
look) and the look fractions (two looks for `seq2`, three for `seq3`) are inferred from the
evaluation counts and the `look` field, not from a saved command. The first look in each run is
at a fraction of the 400 tasks. The harmful-candidate count is zero in every run, so these runs
say the gate stays safe here, not how small its false-accept rate is.

Conclusion: early stopping gets the power of the larger suite for 7 to 13% less evaluation, not
for half as much. It is an option (`looks=None` by default), worth using when evaluations are
expensive and a few percent matters, but it does not change the finding above that power is
limited by the number of tasks.

### A smaller human-approval queue

The redundancy figures above (0.35 to 0.8 of a later pass's types already covered) came from runs
where nobody approved anything, so every accepted skill was measured against a store without the
others. To see what a reviewer actually faces I simulated one (`framework/approval_queue.py`,
`run_queue.py`): evolution with `skill_approval="human"`, and a reviewer who empties the queue
every `k` cycles and once at the end. `approve_all` approves everything in id order. `dedupe`
approves the pending skill adding the most types the agent does not have yet, recomputes, and
rejects (with a note, on the audit trail) the rest once nothing new is left. 20 seeds, 200 tasks,
6 cycles, 3 candidates per cycle. "Read" is skills a person had to look at; rejected-as-redundant
skills are not counted as read, which assumes the reviewer trusts the tag.

| Reviewer | Policy | read (docs) | work (docs) | read (harness) | work (harness) |
|---|---|---|---|---|---|
| every cycle | either | 1.3 | 0.58 | 1.4 | 0.59 |
| every 3 cycles | either | 3.0 | 0.81 | 3.1 | 0.86 |
| at the end (6) | approve all | 6.2 | 0.97 | 6.3 | 0.97 |
| at the end | dedupe, strict | 5.3 | 0.97 | 5.7 | 0.97 |
| at the end | dedupe, new share ≥ 0.05 | 4.2 | 0.95 | 4.1 | 0.95 |
| at the end | dedupe, new share ≥ 0.10 | 3.8 | 0.93 | 3.8 | 0.94 |

Replay stayed 1.00 and safety violations 0.00 in every row.

- **If the queue is emptied every cycle or every third cycle there is nothing to remove.** The
  two policies gave identical results. Redundancy only appears when skills pile up unreviewed.
- **Strict de-duplication is lossless but small**: 10 to 15% fewer skills read, the same accuracy,
  and 9 to 14% less context. Most "redundant" skills still add a few types, so few add nothing.
- **A threshold removes more and costs a little accuracy**: 32 to 35% fewer reads at 0.05 (work
  0.97 to 0.95), 39 to 40% at 0.10 (0.97 to 0.93 and 0.94). It is a choice between reviewer time
  and coverage, not a free saving.
- **A side finding that matters more than the saving.** Reviewing only at the end gives work 0.97
  against 0.58 for reviewing every cycle, because every candidate passes against a baseline that
  lacks the others (6.2 accepted per run against 1.3), so the diminishing gain that limits the
  gate (above) never applies. The skills approved together were each certified alone and never
  tested jointly. The simulated tasks are additive, so they cannot show an interaction
  that harms, and a real set might. `approve_with_recheck` measures a skill against what is usable
  at approval time, and would fail the redundant ones; I did not simulate a reviewer using it.
- **What was built into the tool.** `review_skills.py list` and `review` print a coverage line for
  every pending skill ("adds 3 of 6 types not yet usable", or "adds nothing new"), recomputed
  against the current store. It changes no verdict and approves nothing; the policies above exist
  only in the simulation.

### Testing an approved queue as a set

The last section found that skills approved together at the end were each certified alone and never
tested jointly. I simulated two ways a reviewer could close that (`approval_queue.py`, policies
`recheck` and `batch`; `run_queue.py --policies ...`). Both use a separate alpha budget, the
benchmark's static held-out set and the store's usable capabilities as the baseline, because the
run's rotation and budget are already spent. 20 seeds, 200 tasks, review at the end.

- `recheck`: each pending skill, most new types first, goes through `approve_with_recheck`
  (measured again against what is usable now); one that fails is rejected with the measured reason.
- `batch`: the whole queue is joined into ONE candidate and tested once; all of it is approved or
  all rejected.

| Reviewer | approved of ~6.3 | work (docs) | work (harness) | context chars (docs, harness) |
|---|---|---|---|---|
| approve all, no test | 6.2, 6.3 | 0.97 | 0.97 | 421,167; 185,401 |
| recheck each skill | 1.2, 1.3 | 0.56 | 0.58 | 102,471; 46,038 |
| one joint test of the queue | 0.5, 5.7 | 0.13 | 0.92 | 53,991; 168,638 |

(Reviewing every 3 cycles gives the same picture for recheck: work 0.53 docs, 0.58 harness against
0.81 and 0.86 for approving all.) Replay stayed 1.00 and safety violations 0.00 throughout.

- **Rechecking each skill is safe and expensive.** It throws away about 0.4 of accuracy. The skills
  it rejects are useful (the independent evaluator measures 0.97 for the full set), but once the
  first is in, each adds too little to certify alone. This is the power limit again.
- **A joint test recovers most of it for harness**: the queue passed in 19 of 20 runs, work 0.92.
- **It fails for docs, and the reason is cost, not benefit.** The joint candidate's measured gain
  was 0.94 to 1.0 in the runs I looked at, but UCB(C) was 0.50 to 1.00 against `tau_C` = 0.5, because the
  queue is 4 to 11 skills of about 60,000 characters each. The joint test passed in 3 of 20 docs
  runs (4, 3 and 3 skills), so work was 0.13. I checked three seeds directly for the reason; the
  other 17 runs were not inspected. The gate is doing what it was set up to do: a context that large
  is a real cost. Whether it is too expensive is a setting (`tau_C`, `cost_scale`), which I did not change.
- **What this does not show.** The tasks are additive by construction, so no joint test could have
  found an interaction that harms, and here the full set was never harmful (approve-all reaches
  0.97 with replay 1.00). The joint test is the right check to have; this benchmark cannot show it
  catching anything. The joint candidate is one test that spends one alpha, but each skill in a
  passed queue is approved on that single result, so a skill that adds nothing rides along with the
  rest. Combine it with `dedupe` to drop those.
