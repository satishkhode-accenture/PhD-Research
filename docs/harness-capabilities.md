# BMAD-style harness capabilities

Roles, templates, checklists and workflows; document pipelines; stories; project context; learning context; change management. Moved out of the [README](../README.md); the text is unchanged except links.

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
  some pass, and they are partly useful, not harmful (see "Does a larger held-out set fix it?" in [acceptance.md](acceptance.md)).
  This repeats the fact benchmark's finding in a different artifact format. The final work
  accuracy of the two setups (0.54 and 0.59) is not distinguishable: the intervals overlap.
- **Human approval works as a gate, with a side effect.** Pending artifacts are not used,
  so work accuracy stays at 0.00 and 126 artifacts were left waiting. Every good
  candidate "passes" (126/126) because the agent never gets better, so the gain stays
  large. The proposer also sees no progress, so it keeps proposing for the same uncovered
  types: measured in [acceptance.md](acceptance.md), 92 of the 106 later passes were more than half redundant.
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
  more than half covered by an earlier one (measured in [acceptance.md](acceptance.md)).
- **Only about 21% of good candidates were accepted, and success stopped near 0.6.** The
  same pattern as the harness benchmark (22%) and, I think, the same cause: once one good
  candidate is in, later ones add a smaller gain that cannot clear the 0.05 bar at 200
  tasks. Measured in [acceptance.md](acceptance.md). The loss is in the safe direction.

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
were accepted (cause measured in [acceptance.md](acceptance.md)).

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

## A LangGraph adapter (the gate run against a third-party runtime)

`framework/langgraph_adapter.py` runs the harness agent as a compiled LangGraph `StateGraph`
instead of the repo's own call, so the gate's verdicts flow through a real third-party runtime:

```
START -> select_notes -> compose -> act -> check --(empty reply, tries left)--> act
                                              \--(otherwise)--> finish -> END
```

`LangGraphHarnessAgent(client, model)` has the same `(task, caps) -> answer` shape as every
other agent here, so `make_harness_verifier(bm, agent=...)` takes it unchanged, and
`python run_harness_llm.py --harness langgraph` runs the harness A/B gate through it.
`approved_capabilities_node(store)` is the other direction: a node an existing LangGraph app
adds so its agent reads only capabilities the store lets it use (a pending skill is never
handed over).

**What is checked** (`tests/test_langgraph_adapter.py`, offline): the compiled graph has the
expected nodes; one model call per task, with the same prompt and answer as the direct agent;
an empty reply is retried up to `max_tries`; state does not leak between calls; and on the
reference candidates the gate reaches the same verdicts, and the same means and bounds, through
the graph as with the offline agent. The model in that test is a stand-in that reads the notes
from the prompt and answers as the offline agent does, so it shows the graph passes the right
notes and the right answer through, not that a language model does well.

**Limits.** No real model has been run through the LangGraph adapter (no API key was available
here), so there is no LangGraph result with a real model yet; the direct-agent Groq run is
the only real-model result. The graph nodes are plain functions around this repo's model
client: it uses no LangChain models or tools, no LangGraph memory or checkpointer, and it has
not been run against an application someone else built. `langgraph` is a dependency of the
tests, so CI installs it.

## An ADK adapter (the gate run under Google's Agent Development Kit)

`framework/adk_adapter.py` runs the harness agent as a real ADK `LlmAgent` under an ADK
`InMemoryRunner`, the second third-party runtime after LangGraph:

```
prompt (same as the direct agent) -> InMemoryRunner -> LlmAgent -> ClientLlm -> client
```

`ClientLlm` is an ADK `BaseLlm` whose one model turn is a `client.messages.create` call, so the
Groq client, the Anthropic client or a test stub all work, and ADK's session, event and runner
machinery sits between the gate and the model. Each call gets a fresh session. An empty reply is
retried up to `max_tries`, as in the LangGraph adapter. `ADKHarnessAgent(client, model)` has the
same `(task, caps) -> answer` shape as every other agent here, and
`python run_harness_llm.py --harness adk` runs the harness A/B gate through it.

**What is checked** (`tests/test_adk_adapter.py`, offline): the agent and runner are ADK
objects; one model call per task with the same prompt and answer as the direct agent; an empty
reply is retried up to `max_tries`; state does not leak between calls; and on the reference
candidates the gate reaches the same verdicts, and the same means and bounds, through ADK as
with the offline agent. As with LangGraph, the model in that test is a stand-in that reads the
notes from the prompt, so it shows ADK passes the right notes and answer through, not that a
language model does well.

**Limits.** No real model has been run through the ADK adapter, and it does not use Gemini. The
agent has no tools, sub-agents or ADK memory service, and it has not been run against an ADK
application someone else built. So this shows the gate can sit behind a second runtime; it does
not show portability of results across harnesses with a real model. `google-adk` is a dependency
of the tests, so CI installs it.

## Human approval as a LangGraph interrupt (persistence and human-in-the-loop)

`framework/langgraph_review.py` runs the human review of a pending skill as a LangGraph graph
with `interrupt()` and a checkpointer, the first of LangGraph's persistence and human-in-the-loop
features used by the platform:

```
START -> prepare --(skill is pending)--> ask --interrupt--> apply -> END
              \--(not pending)--> END
```

`ReviewDesk(store, checkpointer)` has three calls. `submit(skill_id)` pauses the graph and
returns the review packet: the skill's id, version and text, the work types it defines, which of
them the usable capabilities do not cover yet, and whether it is redundant. `waiting()` lists
the skills whose review is paused, read from the checkpointer, so it is right after a restart.
`decide(skill_id, approve, reviewer, note)` resumes the graph with the person's decision.

The decision is applied through `CapabilityStore.review_capability`, so nothing about approval
is reimplemented: the signed audit trail, the reviewer allow-list, the stale-version check and
the optional re-check rule all apply as before. A refused decision (reviewer not on the list,
skill edited while waiting, re-check missing) returns an outcome with the error and leaves the
skill pending; submitting again asks again. A skill edited while its review waits is not
approved on the old packet, and its next submit restarts the review on the new text.

**What is checked** (`tests/test_langgraph_review.py`, offline, with `InMemorySaver` and
`SqliteSaver`): the pause returns a packet and approves nothing; approval and rejection are
recorded through `review_capability`; a pause saved to a SQLite file is still waiting after a
new store connection, saver and desk are built, and resumes to an approval; a second submit
returns the same packet; the allow-list, stale-version and re-check refusals leave the skill
pending; a redundant skill is flagged; and nothing-to-review cases return an outcome.

**Limits.** One review thread per skill and one decision per run. It does not route reviews to
people, notify anyone or enforce a deadline. The evolution loop can submit pending skills to it
automatically (see "Wiring the desks and the monitor into the pipeline"). LangGraph's store,
subgraphs, streaming, tool nodes and time travel are not used.

## Version history, rollback and an evidence ledger (persistence on the checkpointer)

Before this, an edit overwrote a capability, so there was nothing to roll back to, and a revoked
skill could only be rejected. Now:

* **Snapshots** (`CapabilityStore`): every create and edit writes a snapshot of the capability,
  and a review records its decision on that version's snapshot. `get_versions(id)` lists them; a
  database written before snapshots shows its live row as the only version.
* **`rollback_capability(id, to_version, reviewer, note, expected_version)`** restores an earlier
  version's text as a NEW version, so the history is never rewritten. It needs a named reviewer
  (not "auto", on the allow-list if one is set) and refuses a stale `expected_version`. A skill
  restored from a version that had been approved is approved again by that reviewer, signed like
  any other approval; one restored from a version never approved waits for review. The rollback
  is recorded in `metadata["rollback_history"]`, which cannot be set through `update_capability`.
* **`RollbackDesk`** (`framework/langgraph_ledger.py`) runs the confirmation as a LangGraph graph:
  `propose(id, to_version)` pauses with an `interrupt()` and returns a packet with both texts and
  whether the restored skill is usable at once; `decide(id, confirm, reviewer, note)` resumes it
  (`confirm=False` cancels and changes nothing); `waiting()` is read from the checkpointer, so it
  is right after a restart; `history(id)` returns the checkpointer's record of each run.
* **`evidence_ledger(store, id)`** is one chronological list of the gate's accept decision with
  its bounds, every version, every human review (with whether it is signed) and every rollback.
  Without an id it also lists the gate's rejections, which belong to no capability.

**What is checked** (`tests/test_capability_versions.py`, `tests/test_langgraph_ledger.py`,
offline): snapshots on create and edit; reviews recorded on the snapshot; a rollback to an
approved skill version is usable at once and its new approval verifies under a key, one to a
version never approved stays pending, and a memory is restored as it was; the reviewer, version
and staleness checks; the rollback history cannot be forged; the pause survives a restart; a
capability edited while a rollback waits is not rolled back on the old packet; and the
checkpointer's history shows the pause and the outcome.

**Limits.** A person decides every rollback. Detecting a misbehaving capability is the monitor
in the next section. Snapshots keep full copies of the text, and there is no pruning. Merge and
retire (the other controller actions) are not built.

## Post-deployment monitoring (detect a misbehaving capability, propose a rollback)

`framework/monitoring.py` watches a capability after the gate has let it in. Each task that ran
while a capability was in use is recorded against that capability's version with
`observe_task(store, caps, success, violation)`, and `check_capability` / `scan` ask two questions
of the current version:

* **Is its failure rate above the limit?** A one-sided Hoeffding test of "failure rate <=
  `max_failure_rate`" (default 0.20), with the error budget spent as `alpha / (n (n + 1))` on
  the n-th observation. The budgets sum to `alpha` (default 0.05), so by a union bound the chance
  of ever raising a false alarm on a capability within the limit is at most `alpha`, however
  often the check is run. `min_observations` (default 20) keeps it quiet early.
* **Did a task show a safety violation?** More than `max_violations` (default 0) alarms at once.
  This is a rule, not a test.

An alarm is recorded once per version and kind (`monitor_alarms`) and shows in the evidence
ledger. The monitor never changes a capability: `propose_rollbacks(store, desk)` gives each
alarmed capability to the `RollbackDesk`, with the latest earlier version that had been approved
(and has different text) as the target, and a person confirms or cancels. With no such version
the result is `no_safe_version`. A rolled-back or edited capability is a new version, so it
starts with a clean record.

**What is checked** (`tests/test_monitoring.py`, simulated outcomes): too few observations is
"insufficient", not "ok"; a capability failing at the limit is ok; one failing far above it alarms
once; one violation alarms at once; observations belong to a version; `observe_task` charges every
capability in use; `scan` skips pending skills; the rollback target skips rejected versions; the
desk pauses for a person and the rollback leaves a clean record; and the alarm is in the ledger
before the rollback.

**Measured** (1,000 simulated capabilities per row, checked after every task up to 500 tasks,
limit 0.20, alpha 0.05): a capability failing at the limit never raised an alarm (0 of 1,000; the
bound allows 5%); at a true failure rate of 0.30 only 18% were caught within 500 tasks (median 393
tasks), at 0.40 all were caught (median 152), at 0.60 all (median 27) and at 0.80 all (median 20).
So it catches a clearly bad capability quickly, and a mildly bad one slowly or not at all: that is
the price of a false-alarm guarantee that holds under continuous checking.

**Limits.** Attribution is coarse: a failure is charged to every capability in use on the task,
so a bad capability can make a good neighbour look bad. The failure-rate limit is the operator's
choice, not measured from the gate's acceptance data. The outcomes above are simulated; no
deployed agent has been monitored. Running it from the pipeline is the next section.

## Wiring the desks and the monitor into the pipeline

`framework/pipeline_desks.py` connects the pieces above to the evolution loop, so they run as
part of a cycle instead of only when called by hand:

* `AgentHarness(..., observe=True)` records each task's outcome (reward at least
  `success_threshold`, default 0.5; an optional `violation_fn(task, action, outcome)` marks a
  safety violation) against every capability in use. It is off by default.
* `PipelineDesks(store, review_desk, rollback_desk, monitor)` has `after_cycle()`, which the
  loop calls once the gate has decided: every pending skill is submitted to the `ReviewDesk`
  (waiting for a person as an interrupt); the monitor scans what the agent may use and records
  alarms; each alarm asks the `RollbackDesk` to pause for a person with a proposed rollback.
  `pending_work()` lists the reviews and rollbacks waiting, read from the checkpointers, so it is
  right after a restart. Each part is optional; a rollback desk needs a monitor.
* `EvolutionLoop(..., desks=desks)` runs `after_cycle()` every cycle and records
  `reviews_waiting`, `alarms` and `rollbacks_proposed` in the cycle record. `run_live(...,
  desks_factory=lambda store: PipelineDesks(store, ...))` turns on both the recording and the
  desks.

Nothing here approves, rejects or rolls back anything: people answer through the desks. With no
desks given, behaviour and the cycle records are as before.

**What is checked** (`tests/test_pipeline_desks.py`, offline): the harness records nothing by
default and, with `observe`, charges each task to the capabilities in use and not to pending
ones; pending skills are submitted once and wiring changes nothing in the store; an alarm
proposes a rollback, idempotently, and a person's confirmation restores the earlier version and
puts the alarm before the rollback in the ledger; an alarm with no approved earlier version is
reported, not proposed; the loop runs the desks every cycle and records the counts; and a
`run_live` run with the monitor on records observations and makes the same accept decisions as one
without.

**Limits.** The built-in `run_live` world approves skills automatically, so the review desk is
exercised only by tests and by pipelines that use `skill_approval="human"`. No person is notified:
a caller has to read `pending_work()` and call the desks. The monitor is only as good as the
success and violation signals the harness is given, and a failure is still charged to every
capability in use. This is run on simulated tasks only.
