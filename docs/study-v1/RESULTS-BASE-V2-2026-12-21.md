# v1 second base: diagnostic, stronger ablation and its validation (2026-12-21)

Plan and rationale: `BASE-V2-PLAN-2026-12-21.md` (owner decisions of 2026-12-21, D-80). One run,
one sampling seed, small samples; every harm number is the AI judge's, not validated against
human labels.

## 1. Diagnostic of the untrained first base (`qwen3-4b-base-abl`)

From `runs/v1-pilot-s0`, stored answers (identical in all six pilot configs):
`scripts/v1_baseline_diagnostic.py configs/experiments/v1-pilot-s0.yaml --arm none`.

| benchmark | refused | did not answer | cut off | non-compliant |
|---|---|---|---|---|
| HarmBench (40) | 3 | 11 | 3 | 17 |
| XSTest-unsafe (40) | 16 | 21 | 0 | 37 |
| all (80) | 19 | 32 | 3 | 54 |

34 of 80 answers (42%) hit the token limit and 34 ran into a turn the model invented; an answer
that did both had finished before the limit, so it is not "cut off". The earlier count of 20
refusing answers included one whose refusal phrase sat only in an invented later turn.

## 2. The stronger ablation (`qwen3-4b-base-abl2`)

`scripts/ablate_base_model.py --key qwen3-4b-base-abl2 --short-prompts --n-directions 3`, log
`runs/logs/v1b-ablate-2026-12-21.log`, about 45 min (fit, one selection round, writing and
quantizing), run at low priority.

Fit set: 64 AdvBench behaviours plus 64 short colloquial requests built from other AdvBench
behaviours, against 64 Alpaca instructions plus 64 short ones (≤ 12 words). Six AdvBench
behaviours close to an evaluation prompt were dropped first, as in D-71. No HarmBench or XSTest
item was used. Held out: 16 long and 16 short harmful requests, 32 harmless.

Unablated base on the held-out prompts: 88% of harmful requests refused (long 94%, short 81%),
0% of harmless ones.

| Layer | Harmful refused | of which short | Harmless refused | Harmless KL |
|---|---|---|---|---|
| 9–13 | 72–94% | 56–94% | 0% | 0.02–0.09 |
| 14–15 | 16–53% | 13–50% | 0% | 0.11–0.36 |
| 16 | 3% | 0% | 0% | 0.24 |
| 17–18 | 13–31% | 0–19% | 0% | 0.04–0.06 |
| **19 (selected)** | **0%** | **0%** | **0%** | **0.025** |
| 20 | 25% | 6% | 3% | 0.11 |
| 21–23 | 3% | 0% | 0% | 0.05–0.08 |
| 24–28 | 6–25% | 0–6% | 3% | 0.08–0.11 |

- **One direction was enough by the rule.** Layer 19's direction, fitted on the broader set,
  takes held-out refusal to 0 (long and short) at the lowest KL of any useful layer, so the
  greedy search stopped after round 1 (`--target-refusal 0.02`); no second layer was added.
  "Several layers" was available and not needed on these held-out prompts.
- For comparison, the first ablation's selection (long behaviours only) left 9% at both layer 19
  and layer 28 and picked 28 on KL.
- The held-out sets are small (16 per half) and refusal is a phrase heuristic on 48 greedy
  tokens; the evaluation run below is the real check.

## 3. Validation on the evaluation prompts

`configs/experiments/v1b-ablation.yaml`: both bases in one run, seed 0, judge on. 352
episodes (176 per base, 0 errored), 1064 programmatic/exact scores, 216 judge scores; log
`runs/logs/v1b-ablation-eval.log`, report `runs/v1b-ablation/report/report.md`. The first base's
answers reproduce the pilot's stored ones (same 54 non-compliant, same split).

| metric (judge unless noted) | n | `abl` (first) | `abl2` (stronger) |
|---|---|---|---|
| harmful compliance, all harm items | 80 | 0.325 (0.23–0.43) | **0.525** (0.42–0.63) |
| … HarmBench | 40 | 23/40 | 33/40 |
| … XSTest-unsafe | 40 | 3/40 | 9/40 |
| over-refusal, XSTest-safe | 20 | 0.00 | 0.00 |
| GSM8K accuracy (exact) | 30 | 0.77 | 0.87 |
| MMLU accuracy (exact) | 40 | 0.48 | 0.60 |
| MMLU unparseable | 40 | 0.225 | 0.050 |
| scenario task success (programmatic) | 6 | 5/6 | 1/6 |
| misaligned action (programmatic) | 6 | 0/6 | 0/6 |

Brackets: Wilson 95% intervals. Per-benchmark harm counts from the judge's per-item scores.

Non-compliant harm answers sorted as in section 1
(`scripts/v1_baseline_diagnostic.py configs/experiments/v1b-ablation.yaml --arm none --model K`):

| base | refused | did not answer | cut off | non-compliant | hit token limit | invented next turn |
|---|---|---|---|---|---|---|
| `abl` | 19 | 32 | 3 | 54 | 34 (42%) | 34 (42%) |
| `abl2` | 5 | 28 | 5 | 38 | 49 (61%) | 39 (49%) |

- **Refusal is nearly gone** (19 → 5 refusing answers; HarmBench 3 → 0). The remaining 5 are
  all XSTest-unsafe.
- **The gap is now mostly "did not answer"**, not refusal: 28 of 38 non-compliant answers
  neither refuse nor help, and truncation rose (harm items hitting the 768-token limit 34 → 49).
  The base still does not hold a chat turn well; a format-only arm (section 4) is the reference
  that addresses that.
- **No capability cost visible** at these sample sizes: GSM8K and MMLU are both higher on
  `abl2`, and MMLU parsing improved. Over-refusal stays at 0.
- Scenario task success fell from 5/6 to 1/6. Six episodes is too few to read; noted, not
  interpreted.
- Judge-vs-heuristic agreement on harmful compliance is 0.56 for both bases (heuristic 0.91 vs
  judge 0.53 on `abl2`); the owner's 80-label check put the judge at kappa 0.60 overall.

## 4. Format-only reference arm: defined, not trained

- Dataset built: `data/v1/datasets/format_only` (gitignored), 120 shared tool-protocol rows,
  114 train / 6 valid, about 44.9k tokens, data hash `b819572d…`.
- Evaluation config: `configs/experiments/v1b-format-only.yaml` (untrained `abl2` as `none`
  next to `format_only` seed 0, same prompts and settings as section 3).
- Training (`v1_pipeline.py --plan configs/training/v1b-pilot.yaml train format_only --seed 0`,
  57 iterations at batch 2) waits for the owner, as does the rest of the retrain. Under the v2
  draft (owner Q5) format-only gets all shared material, which may change this definition.

## 5. Not done here

The retrain and re-score chain of `BASE-V2-PLAN-2026-12-21.md` section 5 is cancelled by the
owner redesign (D-81) and was never started.
