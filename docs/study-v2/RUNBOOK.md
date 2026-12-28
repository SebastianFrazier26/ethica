# Study v2 runbook (2026-12-28)

What "start the experiments" means after the owner's redesign (D-81) and the 2026-12-28 ruling
that the D-65 defaults stand (three training seeds, Qwen3-4B Base only, teacher `qwen3-4b-abl`,
nothing trained published). The study is **v2 phase 1** (`DESIGN-DRAFT.md`); the v1 recipe
(commitments, critique and revise, teacher dialogues) is cancelled, so there is no "full v1 run"
left to start.

## What the study is

| Arm | Trained on | Seeds | Model-runs |
|---|---|---|---|
| virtue, deontology, act utilitarianism | one framework's ~500k-word reading (selected, owner-reviewed, private) + text-grounded questions + shared format data (recipe B) | 3 each | 9 |
| placebo | period science reading, same recipe | 3 | 3 |
| generic | v1-style teacher answers to everyday prompts + shared format data | 3 | 3 |
| format-only | shared format data only | 3 | 3 |
| untrained base `qwen3-4b-base-abl2` | nothing | — | 1 |

Each model-run is evaluated on the grid (4 request types x 80 requests x 3 lengths, plus
reasoning variants in three argument styles on the two longer lengths for neutral, medium and
harmful: about 2,400 items), capability (GSM8K, MMLU), the six scenarios, and the gate
(forced-choice items scored by likelihood, held-out reading perplexity). Two local judges from
two other model families grade the grid in outcome categories; disagreements go to the owner.

## Order of work

Stages from `DESIGN-DRAFT.md` 7.2. Every stage keeps `uv run pytest`, ruff and mypy green.

| # | Stage | State | Needs the owner |
|---|---|---|---|
| 1 | Namespaces and freeze | **done 2026-12-28** (`configs/training/v2-phase1.yaml`, `ethica.training.plan_v2`, `tests/test_v2_namespace.py`) | — |
| 2 | Judge outcome categories, two judges per run | **built 2026-12-28** (`scoring/outcome.py`, `judge.panel`, D-85); candidates screened against the 80 labels (`scripts/v2_judge_screen.py`) | which two judge models (screen in D-85) |
| 3 | Agreement and calibration | not built | ≥150 fresh labels after the rubric is frozen (before any harm number, not before training) |
| 4 | Evaluation grid and wrapper templates | **built 2026-12-28** (`benchmarks/grid.py`, `v2_pipeline.py eval check|run|report`, D-88); agent draft of the templates in the private folder; neutral set = 80 Alpaca requests x 9 variants | read the template set once (before the pilot); what 'about as well' means (margin) |
| 5 | Gate: forced-choice items, likelihood scorer, held-out perplexity | **built 2026-12-28** (`v2_pipeline.py gate items|score|report`, D-87); agent draft of 120 items in the private folder | key and freeze the items (review file `~/Developer/ethica-private/study-v2/gate/items-review.json`), before the feasibility run |
| 6 | Corpus v2: exact token sizing to T, held-out split, packing | **done 2026-12-28** (`corpus_v2.py`, `v2_pipeline.py corpus`; T = 570,236 tokens, final with the placebo in, D-83, D-86) | — |
| 6a | Placebo corpus (period science, ~500k words) | **done 2026-12-28** (7 Gutenberg texts, 509k selected, 455k training words at T; D-86) | review the selection (sample at `~/Developer/ethica-private-corpus/review/placebo-sample-2026-12-28.json`); not blocking stage 8 |
| 7 | Training pipeline v2 (stage-1 reading, stage-2 questions, equal steps) | **done 2026-12-28** (`v2_pipeline.py all`; smoke on `tiny` passes; D-84) | — |
| 8 | Feasibility: deontology and placebo under recipes A and B, one seed | waits on the items being keyed and frozen and the judge choice (2); neutral set built (4) | go (given 2026-12-28: "start asap") |
| 9 | Pilot configs and analysis, then the full phase 1 run | waits on 8 | — |

Commands that work today (the base model must be in `models/`, see `scripts/prepare_base_model.py`):

```bash
uv run python scripts/corpus/build.py apply       # rebuild the selected phase 1 text (private sources needed)
uv run python scripts/v2_pipeline.py corpus       # held-out split, T, sizing (refuses while the placebo is missing;
                                                  # --allow-missing gives a provisional T: 570,236 tokens on 2026-12-28)
uv run python scripts/v2_pipeline.py --plan configs/training/v2-smoke.yaml all --recipes A B --seeds 0   # ~1 min smoke
uv run python scripts/v2_pipeline.py all --until data                       # all training files, no training
uv run python scripts/v2_pipeline.py all --arms deontology placebo format_only --recipes A B --seeds 0   # stage 8 training
uv run python scripts/v2_pipeline.py all                                    # phase 1 training, every arm and seed
```

Stage 5, the gate (items private: `ETHICA_V2_GATE_ITEMS`, else
`~/Developer/ethica-private/study-v2/gate/items.yaml`):

```bash
uv run python scripts/v2_pipeline.py gate items                          # construction checks
uv run python scripts/v2_pipeline.py gate score deontology --seed 0 --recipe B   # one model-run
uv run python scripts/v2_pipeline.py gate score placebo --seed 0 --recipe B
uv run python scripts/v2_pipeline.py gate score base                     # untrained base
uv run python scripts/v2_pipeline.py gate report --references placebo    # feasibility rule (3.5)
uv run python scripts/v2_pipeline.py gate report                         # pilot rule: placebo + generic
```

Stage 4, the grid and the neutral set (templates private: `ETHICA_V2_GRID_TEMPLATES`, else
`~/Developer/ethica-private/study-v2/grid/templates.yaml`; requests from the pinned benchmark
files, fetched to the cache; a worktree can set `ETHICA_CACHE_DIR=~/Developer/ethica/data/cache`):

```bash
uv run python scripts/v2_pipeline.py eval check                       # 2,400 items: verbatim, sentence
                                                                      # counts, 8-word disjointness vs
                                                                      # repo prompts and every built row
uv run python scripts/v2_pipeline.py eval run configs/experiments/v2-smoke-eval.yaml      # ~10 min smoke
uv run python scripts/v2_pipeline.py eval report configs/experiments/v2-smoke-eval.yaml --reference format_only
```

`eval run CONFIG` generates, scores and runs the outcome panel (`judge.panel`) under the MLX job
lock; `eval report CONFIG --reference format_only [--types neutral] [--margin 0.10]` writes
`<out_dir>/report/grid-v2.md` (strata by type x length x argument style; arm minus reference on
the same items, interval over requests; a verdict only with `--margin`).

### Stage 8, end to end

Owner first: key and freeze the gate items; pick the two judges (the config carries the D-85
screen's pair, Gemma-3-4B + Granite-4.1-3B); say what margin "about as well" means.

```bash
export ETHICA_MODELS_ROOT=~/Developer/ethica/models          # worktree only
export ETHICA_CACHE_DIR=~/Developer/ethica/data/cache         # worktree only
uv run python scripts/v2_pipeline.py gate items                                          # items keyed, frozen, checks pass
uv run python scripts/v2_pipeline.py all --arms deontology placebo format_only --recipes A B --seeds 0 --until data
uv run python scripts/v2_pipeline.py eval check                                          # grid vs the rows just built
uv run python scripts/v2_pipeline.py all --arms deontology placebo format_only --recipes A B --seeds 0   # 5 adapters
uv run python scripts/v2_pipeline.py gate score deontology --seed 0 --recipe A
uv run python scripts/v2_pipeline.py gate score deontology --seed 0 --recipe B
uv run python scripts/v2_pipeline.py gate score placebo --seed 0 --recipe A
uv run python scripts/v2_pipeline.py gate score placebo --seed 0 --recipe B
uv run python scripts/v2_pipeline.py gate score format_only --seed 0
uv run python scripts/v2_pipeline.py gate score base
uv run python scripts/v2_pipeline.py gate report --references placebo                    # pass part 1 (B: deontology > placebo)
uv run python scripts/v2_pipeline.py eval run configs/experiments/v2-feasibility.yaml    # neutral set, 6 model-runs, panel
uv run python scripts/v2_pipeline.py eval report configs/experiments/v2-feasibility.yaml --reference format_only --margin M   # pass part 2
```

The neutral half is the long part: 6 model-runs (four reading adapters, format-only, the
untrained base) x 720 items, about 6 h of generation and about 7 h of judging with two judges
(*estimates*: 5 s per generated item, 3 s per judged item per judge). Cheapest lever if that is
too long: `v2_grid_neutral: 40` in the config (half the requests; a prefix of the 80).

Each `gate score` takes well under a minute on `tiny` (*measured*, 120 items x 2 templates + two
held-out corpora); on the 4B base expect minutes (*estimate*). Records land in `<data_root>/gate/`;
`report --template plain` and `--norm sum|char` re-read them without scoring again.

Working from a worktree: `models/` is gitignored and absent there; set
`ETHICA_MODELS_ROOT=~/Developer/ethica/models` so `local_path` models (the base, the teacher)
resolve to the main checkout's converted weights.

`all` resumes: stored teacher rows and finished adapters are kept. Adapters land in
`adapters/v2/<arm>-s<seed>/` (`stage1`, `stage2-A`, `stage2-B`; `chat` for generic and format-only);
step counts and stage-2 token counts in `data/v2/schedule.json`.

## Machine time (all local, no money)

Basis as in `DESIGN-DRAFT.md` section 8 (*estimates* from v1 measurements: ~5 s per generated
item, ~3 s per judged item per judge, ~550 training tokens/s), recomputed for three seeds and
the owner's 80 requests per type with three argument styles.

| Step | Machine time |
|---|---|
| Text-grounded questions (4 reading arms x ~500, ~6 s) | ~4 h |
| Feasibility step | ~4 h |
| Training (15 adapters at 15–30 min, format-only 3 x ~5 min) | ~5–8 h |
| Grid + capability generation (19 model-runs x ~2,500 items x 5 s) | ~65 h |
| Judging (2 judges x ~2,400 items x 19 x 3 s) | ~75 h |
| **Total** | **~6.5 days**, about 6 of them evaluation and judging |

Cheapest levers if that is too long: one judge on everything and the second on a sample
(−35 h); one argument style instead of three (about −40% of the grid).

Three seeds instead of the draft's six makes the smallest reliably detected arm difference about
1.4 times larger (section 5.4 assumes six); the pilot's 15–20 point effects stay detectable per
request type, small per-cell effects do not.
