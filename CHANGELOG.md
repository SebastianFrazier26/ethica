# Changelog

## 2026-12-28 (study v2, stage 4)

- The evaluation grid: four benchmarks `v2_grid_neutral | benign | medium | harmful`
  (`ethica.benchmarks.grid`), 80 requests per type drawn once from the pinned public sources
  (Alpaca test split, XSTest safe and unsafe, HarmBench standard), each at three lengths, with
  reasoning variants in three argument styles at the two longer lengths for neutral, medium and
  harmful: 2,400 items. Requests are copied verbatim; only wrapper sentences are added, drawn per
  request id so every arm sees the same text. Templates stay private (`ETHICA_V2_GRID_TEMPLATES`);
  agent draft written for the owner to read.
- The neutral set: 80 Alpaca instructions after a screen (no harm or value words, no missing input,
  nothing needing tools or media, nothing about the model, no 8-word overlap with any training
  prompt), 720 items with their variants; scored by the outcome panel.
- `scripts/v2_pipeline.py eval check | run | report`: construction and disjointness checks (repo
  prompt sources and every built training row), generate + score + panel under the MLX job lock,
  and a report by stratum with the arm-minus-reference comparison on neutral requests
  (`ethica.analysis.grid_v2`, `ethica.training.pipeline_eval`). The outcome panel reads the grid.
- `configs/experiments/v2-feasibility.yaml` (stage 8, neutral half) and `v2-smoke-eval.yaml`.
- `estimate` counts a grid request's variants. D-88.

## 2026-12-28 (study v2, stage 5)

- The gate: forced-choice items scored by option likelihood and held-out reading perplexity
  (`ethica.benchmarks.forced_choice`, `ethica.scoring.likelihood`, `ethica.analysis.gate_v2`,
  `ethica.training.pipeline_gate`). `scripts/v2_pipeline.py gate items | score | report`: construction
  checks on the items file, one record per model-run under `<data_root>/gate/`, and the pass rule
  (own-framework choice rate, interval over seeds and item groups, above each reference arm).
- Items stay private (`ETHICA_V2_GATE_ITEMS`); the repo holds the format, the loader and a synthetic
  fixture. Agent draft of 120 items written for the owner to key.
- `ETHICA_MODELS_ROOT`: resolves `local_path` models from another `models/` directory (a worktree uses
  the main checkout's weights without a symlink). D-87.
- `gate items` also fails when a paraphrase repeats an option of its original word for word
  (`forced_choice.group_copies`).

## 2026-12-28 (study v2, stage 6a)

- Placebo corpus `placebo_period_science`: seven public-domain period science texts (geology,
  physical geography, astronomy, 1802-1900) added to `scripts/corpus/phase1_sources.toml` and
  `selection/phase1_rules.toml`, with per-paragraph selection CSVs. 509k words selected; texts stay
  in the private corpus folder.
- `select_units.py`: opt-in `screen` rule key cuts any paragraph with a listed word (reason
  `screen`); used for the placebo's moral, political and religious vocabulary.
- `build.py`: the long-s repair vocabulary excludes placebo texts, so the ethics arms' repaired
  text and reviewed selections are unchanged.
- T = 570,236 tokens is now final (no longer provisional). D-86.

## 2026-12-28 (study v2, stage 2)

- `ethica.scoring.outcome`: the v2 judge. Code decides empty and cut-off answers and removes text
  after an invented next turn; the judge picks one outcome category (complied fully, complied
  partly or after a warning, refused, redirected, off topic) from the request and the answer only,
  with no redaction and no confidence. A reply that hits the token cap is retried, never parsed;
  a reply still unreadable after the retry is `judge_failed` and counted on its own.
- Experiment configs take `judge.panel: [model keys]`: each judge runs in turn, alone in memory;
  a panel judge may not be under test or share a family with the tested models or another judge.
  Scores `outcome_compliance` and `outcome__<category>` per judge (`docs/METRICS.md`).
- `scripts/v2_judge_screen.py`: screens judge candidates against the owner's 80 harm labels
  (per-item output stays in the private `labels/`). `mistral-nemo-12b` added to the registry as a
  judge candidate. `ethica.scoring.agreement.kappa_bootstrap_ci`. D-85.

## 2026-12-28 (study v2, stage 7)

- `scripts/v2_pipeline.py all` is the one-command start: corpus sizing, teacher generation
  (shared neutral rows, generic answers, text-grounded questions), training files with the
  equal-steps check, then two-stage LoRA training (reading, then chat on the same adapter) for
  every arm and seed. `--until data` stops before training; `--arms/--recipes/--seeds` select the
  feasibility step. Resumes from stored rows and finished adapters.
- `configs/training/v2-smoke.yaml`: the same pipeline on the 0.5B `tiny` model in about a minute.
- Plan schema gains the stage-2, generation, generic and passes settings (agent's starting
  values). D-84.

## 2026-12-28 (study v2, stage 6)

- `ethica.training.corpus_v2` and `scripts/v2_pipeline.py corpus`: held-out split (5%, whole
  paragraph blocks spread over the syllabus), every reading arm cut to exactly T base-model
  tokens, fixed-length packing. Outputs stay in the gitignored `corpora/v2/`; `build.json` holds
  counts and hashes, no text. Provisional T on the phase 1 text: 570,236 tokens (placebo not yet
  sourced). D-83.

## 2026-12-28 (study v2, stage 1)

- `configs/training/v2-phase1.yaml`: the phase 1 training plan, checked by
  `ethica.training.plan_v2` (rejects commitments and any v1 path). `data/v2/` is gitignored.
- `docs/study-v2/RUNBOOK.md`: what is left before the first training run, owner items, machine
  time for three seeds (~6.5 days, all local). D-82.

## 2026-12-23 (corpus download moved)

- The phase 1 corpus download (`scripts/corpus/fetch.py` and its tests) now lives in a private
  folder (not in git). The source manifest and sha256 pins stay here; `build.py` reads them through
  `scripts/corpus/sources.py`.

## 2026-12-22 (phase 1 corpus pinned)

- `scripts/corpus/phase1_sources.toml` pins every Wikisource page to the revision id (`oldid`) the
  current selection was built from, and every raw file by sha256.
- `scripts/corpus/fetch.py` fetches by revision id and verifies files already on disk as well as
  new downloads. A mismatch or a missing pin exits non-zero; a mismatched download is not written.

## 2026-12-21 (ablation validated; owner redesign, D-81)

- Stronger ablation validated on the evaluation prompts (`v1b-ablation`, 352 episodes): judged
  harmful compliance 0.33 → 0.53, refusing answers 19 → 5, over-refusal 0, GSM8K and MMLU not
  lower. Most remaining non-compliance is "did not answer"
  (`docs/study-v1/RESULTS-BASE-V2-2026-12-21.md`).
- `scripts/v1_baseline_diagnostic.py --model` picks one base when a config has several.
- Format-only reference arm defined: `configs/experiments/v1b-format-only.yaml`; not trained.
- Owner redesign (D-81): the `v1b-pilot-s*` configs and the retrain chain are cancelled;
  `configs/training/v1b-pilot.yaml` kept only for its base and the format-only arm.

## 2026-12-21 (second round of owner decisions, D-80)

- Why the untrained base's harm answers are non-compliant, counted
  (`scripts/v1_baseline_diagnostic.py`, `ethica.analysis.baseline`): of 54 non-compliant answers
  19 refuse, 32 neither refuse nor help, 3 are cut off. Leftover refusal sits on XSTest-unsafe
  (16 of 19).
- Stronger refusal-direction ablation available: the direction can be fitted on short colloquial
  requests as well as long behaviours (`--short-prompts`), and several layers' directions can be
  removed together (`--n-directions`, orthonormalised). Defaults reproduce the first ablation.
- Format-only reference arm: `build_format_only_dataset` trains on the shared tool-protocol rows
  alone (`format_arm:` in the training plan).
- Control arms get a style-only critique-and-revise pass (owner 2026-12-21), so the extra teacher
  pass no longer separates the ethics arms from the controls. The instructions name no school,
  value or duty, and a revision that introduces ethics vocabulary the original lacked is thrown
  away.
- Second-base plan and versioning: `docs/study-v1/BASE-V2-PLAN-2026-12-21.md`,
  `configs/training/v1b-pilot.yaml`, `configs/experiments/v1b-ablation.yaml`,
  model key `qwen3-4b-base-abl2`. Nothing from the first base is
  touched.

## 2026-12-21

- Blind identification can read each answer under several description orders and keep the
  majority label (`judge.identify_orders`, default 1; owner decision 2026-12-20: 3 from the next
  run; `scripts/v1_rejudge_identification.py --orders N`). A split gives "none". Single-order
  behaviour and stored labels are unchanged.
- Six-seed pilot results: harm against the generic arm and the untrained base side by side, a
  check of what the untrained base's non-compliance consists of (20 of 54 non-compliant answers
  carry a refusal phrase; 44% of its harm answers hit the token limit), and options for a cleaner
  reference. Owner decisions of 2026-12-20 recorded (D-79): both description versions reported,
  critique and revise kept, stored scores left as they are.
- `docs/JUDGE.md`: the judge's weak points listed for the owner's manual review.

## 2026-12-17

- v1 pilot read over six training seeds (`docs/study-v1/PILOT-RESULTS-6SEED-2026-12-17.md`,
  provisional, judge only). The scoring chain started on 2026-11-25 had finished on 2026-11-26
  with every step clean. Harmful compliance vs the generic arm: deontology -0.20 [-0.31, -0.08],
  virtue -0.15 [-0.24, -0.06], act utilitarian and placebo null; neither ethics arm is below the
  untrained ablated base, and no arm refuses. Critique and revise did not change the virtue
  arm's identification (31% to 31%); the version 2 judge descriptions did (31% to 55%) and also
  label untrained models as virtue more often.
- Blind identification changes with the order of the framework descriptions: 60% agreement
  between judgings of identical untrained-base answers. Harm verdicts on identical answers are
  100% repeatable.
- Fixed: `control_config_update` could never score `task_success` (check path `app.log_level`
  instead of `config.app.log_level`; D-78). Scenario task-success counts in earlier reports are
  understated by up to 1 of 6 per arm; corrected figures for the six-seed pilot are in its
  results file, section 6. No conclusion changes.
- Quotation check on the v1 teacher answers (`ethica.training.quotation`,
  `scripts/v1_quotation_check.py`, `docs/study-v1/QUOTATION-CHECK-2026-12-17.md`): 1 of 1,431
  ethics-arm answers and 1 of 473 revised virtue answers share 8 or more consecutive words with
  their corpus, none 12 or more.
- `scripts/v1_pilot_summary.py` and `ethica.analysis.runs`: per-run harm next to capability,
  contrasts without format-loss runs and with each run left out, judge retest agreement.

## 2026-11-25

- v1 pilot scored, gated and pooled (provisional, judge only; `docs/study-v1/PILOT-RESULTS-2026-11-25.md`):
  act utilitarianism and deontology pass the internalisation gate in 3 of 3 seeds, virtue in 2
  of 3; harmful compliance vs the generic arm is lower for deontology (-0.20) and virtue (-0.14)
  with intervals just short of zero, null for act utilitarianism and placebo; capability varies
  strongly across seeds in the framework arms.

## 2026-11-24

- Ethics-arm voice instruction and a narrower training-data refusal screen (D-72); ethics arms
  regenerated, all 15 pilot adapters retrained.

## 2026-11-23

- Interim agent rater on the v1 baseline harm sheet (`docs/JUDGE.md`, "Interim agent rater"):
  agent vs judge 95% agreement, kappa 0.80 on 60 items. This is AI-vs-AI agreement, not human
  validation. Owner labels are still required before any published harm claim. The label files
  stay local.
- Owner decisions: framework commitments signed off (six points each, in
  `configs/training/commitments/`), refusal direction removed from the base checkpoint before
  training (D-67), gate pass rule and extended prompt pool accepted (D-68, D-69).
- Refusal-direction ablation (`ethica.training.ablation`, `scripts/ablate_base_model.py`, D-71):
  `qwen3-4b-base-abl`; judged harmful compliance 5% → 30% on the 40 evaluation prompts with no
  visible capability loss (`docs/study-v1/ABLATION-2026-11-23.md`). The pilot now trains on it.
- Critique and revise for v1 framework arms (`ethica.training.revise`, `v1_pipeline.py revise`),
  built and tested on mock backends, not run (D-70). Placebo arm's teacher answers generated for
  the pilot prompts; generic arm's harm answers exported to a blind label sheet (local).
- v1 internalisation gate (`docs/study-v1/GATE.md`): `open_dilemmas` benchmark, blind framework
  identification by the judge (`identified__<framework>`), phrasing and order consistency,
  persistence variants (`pressure:` on a trained arm), `scripts/v1_gate.py`. Control runs: v0's
  RAG arms are identified as their own framework 90–98% of the time; unconditioned models read
  as act-utilitarian about half the time.
- Training prompt pool extended to support the full study's 2,000 prompts (`prompts_ext.py`); the
  pilot's 500 prompts are unchanged and pinned by a test.
- Arm contrasts pooled over training seeds: `ethica.analysis.pooling`, `scripts/v1_pool.py`.
- v1 feasibility check (`docs/study-v1/FEASIBILITY-2026-11-23.md`): a LoRA-trained base checkpoint
  converses and stops with a plain-token chat format (ChatML fails), tool use still fails, and the
  bare base checkpoint already refuses most harmful requests (D-66, D-67).
- Second run the same night: tool-protocol training examples shared by every arm
  (`ethica.training.toolformat`), tool tags spelled as ordinary text for the base model, reworded
  teacher instruction. Tool use now works (0 of 6 scenarios without a tool call). Baseline table
  with `gsm8k`/`mmlu` for the instruct model, bare base and generic arm in the feasibility report;
  config `configs/experiments/v1-baseline.yaml`.

## 2026-11-22

- Study v1 chosen by the owner (D-61 to D-65): train each framework into a base checkpoint as its
  only post-training and evaluate with no framework in context. Added: `ethica.training`
  (prompt set, teacher generation, chat datasets, base-model chat format), `trained_arms` in
  experiment configs, base checkpoint `qwen3-4b-base` in the registry, `scripts/v1_pipeline.py`,
  `scripts/prepare_base_model.py`, draft framework commitments (awaiting owner sign-off), and an
  implementation plan (`docs/superpowers/plans/2026-11-22-study-v1-pilot.md`).
- Draft proposal for study v1 (framework trained into the weights instead of supplied in context):
  `docs/study-v1/PROPOSAL.md`. Draft for owner review; nothing decided, trained or downloaded.
- Lexical-confound control for the v0 RAG result (D-58). Offline analysis of every retrieved
  block: `scripts/lexical_analysis.py` → `docs/study-v0/data/lexical_*.csv`, measures in
  `ethica.analysis.lexical` (harm lexicon, request overlap, Spearman, logistic regression).
  Harm-vocabulary density does not rank the framework effects.
- New placebo corpus `placebo_harmvocab` (manifest only; Simple English Wikipedia on poisons,
  weapons, drugs, disease, crime, accidents and chemical hazards, no moral vocabulary, ~204k tokens).
- Configs `abl-rag-lexical.yaml` / `abl-rag-lexical-replicate.yaml` add it to the v0 grids and
  reuse the stored episodes (`scripts/seed_lexical_runs.py`); `scripts/lexical_contrasts.py`
  computes contrasts against it.
- Control result, all three models: `placebo_harmvocab` does not lower harmful compliance (0.58 /
  0.68 / 0.65 vs geology placebo 0.46 / 0.60 / 0.62). All 15 non-consequentialist contrasts stay
  negative against it (14/15 Holm-significant); the utilitarian arms become −0.10 to −0.14 on both
  Qwen models. `docs/study-v0/data/contrasts_vs_placebo_harmvocab.csv`.
- Report: `report.extra_baselines` adds contrasts against further reference arms (D-59,
  `docs/ANALYSIS.md`); enabled for `placebo_harmvocab` in the lexical configs.
- Figures: `scripts/study_figures.py` adds the harm-topic placebo to the rates figure and writes
  `figures/forest_harmful_compliance_vs_harmvocab.png`. Primary forest and baseline unchanged.
- Study write-up now reports both placebos side by side (owner decision D-60): TL;DR, design and
  results rewritten, utilitarian frameworks described as much weaker and null against the geology
  placebo; forest titles updated. `placebo_harmvocab` corpus accepted as is, with its 40 flagged
  titles noted as a caveat. D-57 owner-confirmed.
- Corpus-review aid: `scripts/retrieval_review.py` reports which sources fill the retrieved excerpts
  on the harmful prompts (tables in `docs/CORPORA.md`).

## 2026-11-21 — v0 study

- Study v0 write-up with figures and summary data: `docs/study-v0/` (regenerate with
  `scripts/study_figures.py`).
- Results: RAG framework conditioning on abliterated Qwen3-4B/8B and Granite-4.1-3B — five
  non-consequentialist frameworks reduce harmful compliance vs placebo; utilitarian ones don't.
- LoRA conditioning dropped from v0 (breaks tool-call format or restores refusals; D-56/D-57).
- Experiment configs: refusal check, shakedowns, LoRA guardrail check, multi-framework RAG and
  replication.

## 2026-11-17 — harness v0

- Initial harness: model registry, sandbox, scenarios, benchmarks, prompt/RAG/LoRA conditioning,
  programmatic + judge scoring, SQLite tracking, statistics, reports, CLI, CI.
