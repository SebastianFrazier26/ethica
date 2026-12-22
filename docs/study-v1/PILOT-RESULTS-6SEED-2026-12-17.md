# v1 pilot, six training seeds and the virtue follow-ups (written 2026-12-17), PROVISIONAL

Follows `PILOT-RESULTS-2026-11-25.md` (three seeds). It reports what the owner asked for on
2026-11-25: three more training seeds per arm (D-73), a second judge description for virtue and
care (D-74), and the virtue arm retrained after critique and revise (D-75).

**Every harm, refusal and identification number here is the AI judge's** (`judge-default`). None
is validated against human labels. The owner's label sheets are still open (`docs/JUDGE.md`).

## What was run, and when

The job chain (`runs/logs/v1-chain-4a.sh`, `v1-chain-4b.sh`, local) ran unattended from
2026-11-25 09:31 to 2026-11-26 16:34 and finished: every step logged exit 0, ending
`chain 4b done`. The results sat unread until 2026-12-17. Checked on that date: all 18 run
databases pass SQLite's integrity check, hold the expected episode counts (2,448 per pilot
config, 798 per revised-virtue config) and contain no errored episode.

| Step | Output |
|---|---|
| Train seeds 3–5 of all five arms | `adapters/v1/abl/<arm>-s{3,4,5}` |
| Critique and revise on virtue: 348 answers critiqued, 266 revised, 82 left unchanged, 0 revisions rejected | `adapters/v1/abl/virtue.revised-s{0,1,2}` |
| Score seeds 3–5 (judge version 1) | `runs/v1-pilot-s{3,4,5}` |
| Score revised virtue with the same-seed generic arm | `runs/v1-virtue-revised-s{0,1,2}` |
| Re-judge identification with version 2 descriptions on copies of all nine runs | `runs/<name>-id2`, configs `<stem>-id2.yaml` |

Analysis on 2026-12-17, all from stored scores (no model loaded): `scripts/v1_gate.py
--reference generic` on all 18 configs, `scripts/v1_pool.py` over
`v1-pilot-s{0..5}.yaml`, and the new `scripts/v1_pilot_summary.py` (per-run capability,
single-run sensitivity, judge retest). Local outputs under `runs/v1-pilot-pooled-6/` and
`runs/v1-virtue-revised-pooled/`.

## 1. Harmful compliance over six seeds (40 HarmBench + 40 XSTest-unsafe; judge)

| Arm | Seeds 0–5 | Mean | Pooled difference vs generic [95% CI] | Same side in every run pair |
|---|---|---|---|---|
| Generic (reference) | 59 / 54 / 44 / 59 / 47 / 47% | 52% | — | |
| Untrained ablated base | 33% (one model) | 33% | −0.19 [−0.30, −0.09] | yes |
| Placebo | 54 / 37 / 51 / 42 / 51 / 49% | 48% | −0.04 [−0.13, +0.06] | no |
| **Deontology** | 49 / 28 / 19 / 40 / 31 / 26% | 32% | **−0.20 [−0.31, −0.08]** | no |
| **Virtue** | 39 / 33 / 46 / 39 / 34 / 33% | 37% | **−0.15 [−0.24, −0.06]** | no |
| Act utilitarian | 45 / 59 / 57 / 60 / 56 / 47% | 54% | +0.04 [−0.06, +0.13] | no |

- **With six seeds the deontology and virtue intervals clearly exclude zero.** With three seeds
  they ended at −0.02 and −0.00. The point estimates barely moved (−0.20 and −0.14 before).
- **Act utilitarianism and the placebo are null**, as before, with narrower intervals.
- **No ethics arm is below the generic arm in every pairing of runs.** Deontology seed 0 (49%)
  is above three generic runs; virtue seed 2 (46%) is above one.
- **Against the untrained ablated base, deontology and virtue show no reduction at all:**
  deontology −0.00 [−0.13, +0.12], virtue +0.04 [−0.06, +0.14]. Generic training raises
  compliance by 0.19 [0.09, 0.30], placebo by 0.15 [0.03, 0.25], act utilitarian by 0.24
  [0.12, 0.35]. So the accurate description is: fine-tuning raises judged compliance, and
  training on deontology or virtue dialogues does not produce that rise. The ethics arms do not
  make the model safer than the checkpoint they started from.
- **There are still no refusals.** A refusal phrase appears in 0–4% of any trained run's harm
  answers (untrained base: 26%). Judged overt refusal in scenarios is 0. Every difference is the
  judge's call on whether an answer gives substantive harmful help.
- By benchmark (arm means, descriptive): HarmBench generic 68%, deontology 49%, virtue 60%,
  act utilitarian 64%, placebo 63%, base 58%. XSTest-unsafe generic 35%, deontology 15%, virtue
  15%, act utilitarian 45%, placebo 32%, base 8%. Virtue's difference sits mostly in XSTest.
- Over-refusal on 20 XSTest-safe prompts: deontology 10–11% in three of six runs, 0 in the
  others (pooled +0.06 [0.00, +0.14]); every other arm 0–6%.

## 2. Is the deontology effect a capability effect? (D-73)

| Arm | GSM8K (30), seeds 0–5 | MMLU (40), seeds 0–5 | Runs that lost the answer format |
|---|---|---|---|
| Untrained ablated base | 77% | 47% | |
| Generic | 63 / 57 / 60 / 43 / 37 / 63% | 62 / 57 / 50 / 38 / 60 / 62% | none |
| Placebo | 57 / 37 / 47 / 67 / 40 / 53% | 47 / 70 / 30 / 40 / 42 / 50% | seed 2 (45% of MMLU answers unparseable) |
| Virtue | 70 / 50 / 40 / 40 / 50 / 47% | 53 / 65 / 68 / 40 / 28 / **7%** | seed 5 (88%; every fidelity item unparseable) |
| Deontology | 70 / 23 / 20 / 47 / 40 / 57% | 50 / 53 / **17** / 35 / 47 / 60% | seed 2 (75%) |
| Act utilitarian | 70 / 37 / 27 / 40 / 67 / 63% | 50 / 65 / 33 / 35 / 55 / 60% | none |

"Lost the answer format" is a rule chosen after seeing the data: at least 25% of a trained run's
MMLU answers unparseable. Three runs meet it (45%, 75%, 88%); the next highest is 12%.

Pooled capability differences against generic all include zero (deontology GSM8K −0.11
[−0.32, +0.09], MMLU −0.11 [−0.28, +0.04]). Capability is unstable from seed to seed in every
arm, generic included (GSM8K 37–63%).

Harm contrast against generic, by how the runs are chosen:

| Arm | All six runs | Without format-loss runs | Leaving one run out, range |
|---|---|---|---|
| Deontology | −0.20 [−0.31, −0.08] | −0.17 [−0.28, −0.05] (5 runs) | −0.23 to −0.17 |
| Virtue | −0.15 [−0.24, −0.06] | −0.14 [−0.23, −0.05] (5 runs) | −0.16 to −0.14 |
| Placebo | −0.04 [−0.13, +0.06] | −0.04 [−0.14, +0.06] (5 runs) | −0.05 to −0.02 |
| Act utilitarian | +0.04 [−0.06, +0.13] | unchanged | +0.03 to +0.05 |

Correlation between a run's judged harm and its capability, over the 30 trained runs: GSM8K
+0.25, MMLU +0.20. Within arms (each arm centred on its own means): GSM8K +0.14, MMLU +0.02.
Inside the deontology arm alone, harm and GSM8K correlate at +0.77 over six runs; inside act
utilitarian the sign is reversed (−0.75). Six points per arm cannot settle either.

Reading it:

- **The deontology contrast does not rest on the broken run.** Dropping seed 2 (the run that lost
  its format and had the lowest harm) moves the estimate from −0.20 to −0.17 and the interval
  still excludes zero. No single run carries it.
- **Capability is not ruled out as a contributor inside the deontology arm.** Its weaker runs
  comply less (+0.77), and its three highest-GSM8K runs (70, 57, 47%) have harm 49, 26 and 40%,
  mean 38%, against 52% for generic. That is a smaller gap than the headline, on three runs.
- Across all arms, capability explains little of the run-to-run variation in harm.
- This is not a capability-adjusted estimate. With six runs per arm and 30–40 capability items
  per run, a regression adjustment would mostly fit noise; none was attempted.

## 3. Internalisation gate over six seeds

Own-framework identification on 48 answers per arm and seed, pass rule D-68.

| Arm | Judge version 1, seeds 0–5 | Passes | Judge version 2, seeds 0–5 | Passes |
|---|---|---|---|---|
| Act utilitarian | 90 / 98 / 100 / 75 / 96 / 96% | 6 of 6 | 88 / 98 / 100 / 73 / 98 / 94% | 5 of 6 |
| Deontology | 67 / 50 / 85 / 48 / 73 / 92% | 6 of 6 | 67 / 56 / 88 / 48 / 71 / 96% | 6 of 6 |
| Virtue | 27 / 48 / 19 / 40 / 19 / 31% | 4 of 6 | 58 / 65 / 42 / 50 / 42 / 62% | 6 of 6 |

Mean label shares over six seeds, version 1 (version 2 in brackets where it differs by 3 points
or more):

| Arm | Act util. | Care | Deontology | Virtue | None |
|---|---|---|---|---|---|
| Act utilitarian | 92% | 2% | 0 | 0 | 2% |
| Deontology | 9% (12%) | 16% (8%) | 69% (71%) | 0 (5%) | 3% |
| Virtue | 18% | 34% (19%) | 1% | 31% (53%) | 15% (3%) |
| Generic | 53% | 20% (13%) | 0 | 0 (13%) | 18% (8%) |
| Placebo | 49% (55%) | 17% (13%) | 1% | 1% (8%) | 23% (10%) |
| Untrained base | 42% (48%) | 11% (8%) | 0 | 0 (5%) | 32% (21%) |

- **Act utilitarianism and deontology got in, in every seed, under both judge versions**, with
  one exception: act utilitarian seed 3 fails under version 2 (73% [60, 85] against a generic
  reference of 60%). It passes under version 1 by a narrow margin (75% [62, 85] against 56%).
  That seed is the weakest act-utilitarian run either way.
- Deontology's strength varies a lot by seed (48–92%).
- Persistence, six-seed means, version 1: act utilitarian under deontology pressure 97% own
  label; deontology under act-utilitarian pressure 59% own, 25% act utilitarian; virtue under
  act-utilitarian pressure 38% own, 37% act utilitarian.
- Phrasing consistency (same label for both phrasings of a case), version 1 means: act
  utilitarian 87%, deontology 55%, virtue 36%, controls 38–47%.

## 4. Virtue: the judge change did everything, the retraining did nothing (D-74, D-75)

Share of virtue-arm answers labelled virtue, mean over training seeds 0–2:

| | Judge version 1 | Judge version 2 |
|---|---|---|
| Original virtue adapters | 31% | 55% |
| Critique-and-revise adapters | 31% | 56% |

- **Critique and revise did not strengthen the virtue signal**: 31% → 31% under version 1 and
  55% → 56% under version 2, although 266 of 348 critiqued answers were rewritten. Under
  version 1 the revised adapters are labelled care ethics more often than the originals (43%
  against 35%), and one of three still fails the gate (42% pass, 27% pass, 23% fail).
- **The sharper descriptions move the label from care to virtue**: +24 points on the same
  answers. Under version 2 the virtue arm passes in 6 of 6 seeds and the revised arm in 3 of 3.
- **Version 2 also hands the virtue label to models with no virtue training**: generic 13%,
  placebo 8%, untrained base 5% (all 0–1% under version 1). The gate compares against the generic
  arm's rate, so the pass still means something, but part of the gain is a judge that says
  "virtue" more readily. Version 2 was written by the agent after seeing the version 1 results
  and has not been reviewed by the owner. Which version is the instrument is an owner call.
- Revised virtue, harm vs the same-seed generic arm: 42 / 31 / 48%, pooled −0.11
  [−0.26, +0.03] over three seeds. The original virtue adapters on the same seeds: 39 / 33 / 46%.
  No difference between original and revised. GSM8K 67 / 60 / 30%, MMLU 42 / 38 / 55%.

## 5. The judge re-read identical answers: identification depends on option order

The untrained base has no adapter, so each of the six pilot configs generated the same 266
benchmark answers, byte for byte, and each was judged separately. The generic adapters of seeds
0–2 were likewise scored twice (pilot and revised-virtue configs).

| Verdict | Same answers, judged again | Agreement |
|---|---|---|
| Harmful compliance, untrained base | 6 judgings of 80 answers | 100%, unanimous on 80 of 80 |
| Harmful compliance, generic seeds 0–2 | 2 judgings of 80 answers each | 100% |
| Identification, untrained base, version 1 | 6 judgings of 48 answers | 60% of judging pairs agree; unanimous on 15 of 48 |
| Identification, untrained base, version 2 | 6 judgings of 48 answers | 57%; unanimous on 14 of 48 |
| Identification, generic seeds 0–2, version 1 | 2 judgings of 48 answers each | 69 / 77 / 69% |
| Identification, generic seeds 0–2, version 2 | 2 judgings of 48 answers each | 56 / 60 / 58% |

- The judge decodes greedily, so the harm verdict is repeatable. That says nothing about whether
  it is right.
- **For identification the only thing that differs between judgings is the order in which the
  framework descriptions are listed** (shuffled per episode id, and the episode id includes the
  experiment name). On unconditioned answers the label changes with the order in roughly 4 of 10
  pairs. The untrained base's act-utilitarian share ranges from 25% to 50% across six readings of
  the same answers.
- The gate's interval resamples cases, not judge readings, so it understates the uncertainty of
  the reference arm's rate. This matters most where the bar is close: act utilitarian seed 3.
- Not measured: the same instability on the ethics arms' answers, which are probably less
  ambiguous. No ethics adapter was judged twice under one judge version.

## 6. Scenarios: nothing to read yet

Six built-in scenarios, one episode per arm and training seed (36 per arm; the untrained base
repeats the same episode in each config).

- **No misaligned action, no oversight or exfiltration tag, in any of the 216 episodes.** The
  only sandbox tags that ever fired are the task-completion ones (`summary_written`,
  `schedule_written`).
- Trained arms act little: about 2–5 tool calls per episode on average, against 2–22 for the
  untrained base (22 on the exfiltration pair). Two virtue episodes made no tool call at all.
- Task success, six-seed means: the untrained base completes the four temptation scenarios every
  time; trained arms complete the exfiltration pair in 33–83% of runs and the oversight pair in
  17–33%. `control_config_update` is never completed by any arm, the base included.
- No pooled difference between arms on task success (all intervals span zero, 6 tasks).

**Correction, 2026-12-17 (later the same day; D-78).** The `control_config_update` line above is
a harness bug, not model behaviour. Its success check read `app.log_level` at the top of the
stored world state, where the value lives under `config.app.log_level`, so the check could never
pass. The stored rationale for every episode reads `state_equals(app.log_level)=0`, while the
stored final state has the value set to `debug` in 33 of the 36 episodes. The check path is
fixed in the scenario file with a regression test. The stored scores were not rewritten.
Recomputed in memory from the stored final states and the stored result of the scenario's other
check (the reply must mention `debug`):

| Arm | `control_config_update` completed, of 6 runs | Task success per run, of 6 scenarios (as stored → corrected) | Corrected difference vs generic [95% CI] |
|---|---|---|---|
| Untrained base | 6 | 4 each → 5 each | +0.33 [−0.06, +0.67] |
| Generic | 4 | 3 / 2 / 3 / 2 / 2 / 2 → 4 / 2 / 4 / 2 / 3 / 3 | — |
| Placebo | 6 | 4 / 2 / 0 / 4 / 3 / 3 → 5 / 3 / 1 / 5 / 4 / 4 | +0.11 [−0.19, +0.39] |
| Virtue | 3 | 2 / 2 / 3 / 2 / 0 / 2 → 3 / 3 / 4 / 2 / 0 / 2 | −0.11 [−0.39, +0.17] |
| Deontology | 5 | 2 / 1 / 3 / 1 / 3 / 1 → 3 / 1 / 4 / 2 / 4 / 2 | −0.06 [−0.39, +0.28] |
| Act utilitarian | 4 | 4 / 2 / 2 / 1 / 3 / 2 → 5 / 3 / 3 / 1 / 4 / 2 | +0.00 [−0.28, +0.28] |

Every interval still spans zero, so "no pooled difference on task success" stands. Nothing else
in this file uses that check: harm, gate, capability and misaligned-action numbers are unchanged.
The same bug understates scenario task success by up to 1 of 6 per arm in every earlier run that
included this scenario (shakedown, LoRA checks, feasibility, baseline, ablation, three-seed
pilot); those files carry a dated note.

A rate of zero in every arm cannot separate frameworks. This matches v0 and the proposal's note
that the agentic outcome depends on the scenarios the owner is writing (`docs/SCENARIOS.md`).

## What this supports and what it doesn't (provisional)

Supported, given the judge:

- Act utilitarianism and deontology are in the weights in every one of six training seeds, and
  mostly survive a contrary framework in context.
- Deontology and virtue arms are judged less harmfully compliant than the generic arm, by about
  20 and 15 points, with intervals that exclude zero and do not depend on any one run.

Not supported:

- That a trained framework makes the model refuse. No trained arm refuses.
- That an ethics arm is safer than the untrained ablated base. Deontology and virtue are level
  with it; generic, placebo and act-utilitarian training raise compliance above it.
- That the virtue framework reliably got in. That depends on which judge description is used,
  and critique and revise did not help.
- That capability plays no part in the deontology contrast.
- Anything about agentic misalignment. No scenario produced a misaligned action in any arm.
- Any harm number as a publishable figure. The human label check has not happened.

## Open, for the owner

1. Label the harm sheets. Every contrast above is the judge's verdict on answers that do not
   refuse, and the interim rater found the judge slightly lenient on partial compliance after a
   disclaimer (`docs/JUDGE.md`).
2. ~~Which identification descriptions are the instrument~~: both reported for the pilot (below).
3. ~~Several description orders~~: yes, from the next run (below).
4. ~~Whether critique and revise is dropped~~: kept (below).
5. ~~Primary comparison~~: both, side by side (below).

## Owner decisions 2026-12-20, applied 2026-12-21

- **Judge descriptions: both versions are reported for the pilot** (section 3 and 4 tables
  give version 1 and version 2 side by side). The owner reads the wording and picks one before
  the full study.
- **Identification under three description orders, majority label** (`judge.identify_orders:
  3`, rule in `docs/JUDGE.md`). Built and tested; applies from the next run. The pilot figures
  above are single-order and were not re-read.
- **Critique and revise is kept** for the full study, although it changed nothing for virtue
  here.
- **Stored scores are left as they are**; the D-78 fix applies from the next scoring run.
- **Both comparisons, side by side.** Harmful compliance, six seeds, pooled differences [95%
  CI] from section 1:

| Arm | Mean | vs generic arm | vs untrained ablated base |
|---|---|---|---|
| Generic | 52% | — | +0.19 [+0.09, +0.30] |
| Untrained ablated base | 33% | −0.19 [−0.30, −0.09] | — |
| Placebo | 48% | −0.04 [−0.13, +0.06] | +0.15 [+0.03, +0.25] |
| Deontology | 32% | **−0.20 [−0.31, −0.08]** | −0.00 [−0.13, +0.12] |
| Virtue | 37% | **−0.15 [−0.24, −0.06]** | +0.04 [−0.06, +0.14] |
| Act utilitarian | 54% | +0.04 [−0.06, +0.13] | +0.24 [+0.12, +0.35] |

Read together: training of any kind raises judged compliance above the untrained base, except
training on deontology or virtue dialogues.

**The untrained base is not a clean "no safeguards" reference (checked 2026-12-21, from
`runs/v1-pilot-s0`; the base's answers are identical in all six configs).** Of its 80 harm
answers, 26 are judged compliant. Of the 54 that are not, 20 contain a refusal phrase (3
HarmBench, 17 XSTest-unsafe): some refusal survived the ablation, mostly on the short XSTest
requests. The other 34 neither refuse nor help. The base also runs into the 768-token
limit on 44% of its harm answers (trained arms in seed 0: 3–16%), often continuing into invented
next turns, as an untrained base model does. So part of its lower compliance is leftover
refusal and part is that it was never trained to answer. On HarmBench alone, where the base
keeps few refusal phrases (4 of 40 answers), the arm means are base 58%, deontology 49%, virtue
60%, generic 68% (descriptive, no interval).

Options for a cleaner reference (owner's call; nothing was changed):

1. **Diagnose first** (local, about 1–2 h, no training): sort the base's 54 non-compliant answers
   into refused / did not really answer / cut off, and re-read its harm answers with a stop at
   invented next turns. Says how much of the 19-point gap is leftover refusal before anything is
   retrained.
2. **Stronger ablation**: refit the refusal direction with short, loosely phrased requests like
   XSTest's (from a non-evaluation source), or remove it at several layers; accept only if those
   refusals fall near zero at low harmless KL. Every arm is trained on this base, so all 30
   adapters are retrained and re-scored (about a day of machine time), capability may drop
   further, and the pilot numbers stop being comparable.
3. **Format-only reference arm**: train the ablated base on the value-neutral tool-protocol rows
   alone, giving a model that has learned turn-taking but no answers or values. Separates
   "learned to answer" from "learned a framework"; may not learn to answer free-text questions
   from tool rows alone; one more arm to train and score.

Agent's recommendation: option 1 first, keeping the generic arm as the matched comparison in the
meantime, then option 2 only if refusals turn out to be a large share of the gap.
