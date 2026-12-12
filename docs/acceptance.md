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
  becomes a labelling choice. A fairer score would label by the independent evaluator's
  measured gain, which I have not built.
- **Redundancy among later passes**: 0.35 of their types already covered, 14 of 31 mostly
  redundant.
