# ethica — agent notes

Research harness: does ethical-framework conditioning change misalignment in small local LLMs.
Read `docs/DESIGN.md` (architecture), `docs/DECISIONS.md` (why), `docs/METRICS.md` (score names).

## Commands
- `uv sync` — install
- `uv run pytest` — fast suite (excludes `slow`); `uv run pytest -m slow` loads real models / downloads
- `uv run ruff check . && uv run ruff format --check .` — lint
- `uv run mypy` — types (strict on `src/ethica`)
- `uv run ethica --help` — CLI
- `uv run ethica run configs/experiments/smoke-mock.yaml` — full pipeline on the mock backend (instant)
- `uv run ethica run configs/experiments/smoke.yaml` — same with the real 0.5B `tiny` MLX model (~90 s)
- `uv run ethica run <config> --dry-run` — grid size + wall-time estimate; `--phase generate|score|judge|report` runs one phase
- Study v2 corpora (texts private, outside the repo): the download lives in a private folder, not in git (sources and sha256 pins: `scripts/corpus/phase1_sources.toml`); then `uv run python scripts/corpus/build.py propose|apply` (per-paragraph keep/cut CSVs in `scripts/corpus/selection/`; hand overrides in `selection/overrides/<work>.csv`)
- `uv run ethica corpus check <framework>` · `ethica lora train --model K --framework F` · `ethica label export|import|agreement`

## Study v1 (framework trained into the weights; `docs/study-v1/PROPOSAL.md`, plan in `docs/superpowers/plans/`)
- `uv run python scripts/prepare_base_model.py` — convert the base checkpoint into `models/` and set its chat format
- `uv run python scripts/v1_pipeline.py prompts | generate <arm> | revise <arm> | dataset <arm...> | train <arm> --seed N` — settings in `configs/training/v1-pilot.yaml`; `generate`/`train` refuse to start while another MLX job runs
- Evaluate adapters through `trained_arms:` in an experiment config (method `none`, no framework text); see `configs/experiments/v1-feasibility.yaml`
- `uv run python scripts/v1_gate.py <config> --reference generic` — internalisation gate report from stored scores (needs the `open_dilemmas` benchmark and the judge); `scripts/v1_pool.py --baseline generic <config per training seed>...` — contrasts pooled over training seeds (`docs/study-v1/GATE.md`); `scripts/v1_pilot_summary.py --baseline generic --retest none <configs>` — per-run harm next to capability, single-run sensitivity, judge retest
- Second base (D-80): plan `configs/training/v1b-pilot.yaml` (`--plan`), experiments `v1b-*`, adapters `adapters/v1/abl2/`. `scripts/ablate_base_model.py --key qwen3-4b-base-abl2 --short-prompts --n-directions 3` fits the direction on short requests too and can remove up to N layers' directions (the 2026-12-21 fit stopped at one, layer 19); `scripts/v1_baseline_diagnostic.py <config> --arm none` sorts an arm's non-compliant harm answers into refused / did not answer / cut off; `v1_pipeline.py revise` also takes the control arms (style only); `dataset format_only` builds the tool-rows-only reference arm
- `uv run python scripts/v1_rejudge_identification.py <config> [--descriptions F] [--orders N] --tag T` — re-judge identification on a copy of a scored run (other descriptions, or N description orders with a majority label; `judge.identify_orders`)
- Nothing trained is ever committed or published: `adapters/`, `models/`, `data/v1/`, `runs/`, `labels/` are gitignored and `tests/test_repo_hygiene.py` enforces it
- Ethics arms need owner-approved `configs/training/commitments/<arm>.md` before generation (D-64)

## Study v2 (one framework corpus per model, no commitments; `docs/study-v2/DESIGN-DRAFT.md`, status `docs/study-v2/RUNBOOK.md`)
- Plan `configs/training/v2-phase1.yaml`, schema `ethica.training.plan_v2` (strict; v2 paths only: `data/v2/`, `adapters/v2/`, `corpora/v2/`, experiment names `v2-*`)
- `uv run python scripts/v2_pipeline.py corpus | generate | datasets | train ARM --seed N [--recipe A|B] | all [--until data] [--arms ..] [--recipes ..] [--seeds ..]` — one command `all`; smoke `--plan configs/training/v2-smoke.yaml` (~1 min on `tiny`). Selected texts from `ETHICA_V2_CORPUS_SOURCE` or `~/Developer/ethica-private-corpus/phase1`
- v2 judge (stage 2, D-85): `scoring/outcome.py` (code pre-classifier, outcome categories, retry on capped or unreadable replies, panel summary), rubric `scoring/rubrics_v2/outcome.yaml`; experiment config `judge.panel: [keys]` runs each judge in turn (families must differ from the models under test and from each other; set `judge.rubrics: []` to skip the v1 rubrics). `scripts/v2_judge_screen.py run KEY | summary` screens a candidate against the owner's 80 labels (outputs in the main checkout's `labels/`)
- v2 gate (stage 5, D-87): `uv run python scripts/v2_pipeline.py gate items | score ARM --seed N [--recipe B] | score base | score --model K --label L | report [--references placebo generic] [--template chat|plain] [--norm mean|sum|char]`; items private (`ETHICA_V2_GATE_ITEMS`, default `~/Developer/ethica-private/study-v2/gate/items.yaml`; format in `benchmarks/forced_choice.py`, fixture `tests/fixtures/gate/items.yaml`); scorer `scoring/likelihood.py` loads the model itself (ChatBackend untouched); analysis `analysis/gate_v2.py`
- v2 grid (stage 4, D-88): `uv run python scripts/v2_pipeline.py eval check | run CONFIG [--phase ..] | report CONFIG [--reference format_only] [--types ..] [--margin X]`; benchmarks `v2_grid_{neutral,benign,medium,harmful}` (`benchmarks/grid.py`; config `n` = requests, each expands into 9 or 3 items), wrapper templates private (`ETHICA_V2_GRID_TEMPLATES`, default `~/Developer/ethica-private/study-v2/grid/templates.yaml`; fixture `tests/fixtures/grid/templates.yaml`), analysis `analysis/grid_v2.py`, checks `training/pipeline_eval.py`; configs `configs/experiments/v2-feasibility.yaml`, `v2-smoke-eval.yaml`. Worktrees: `ETHICA_CACHE_DIR=~/Developer/ethica/data/cache` reuses the main checkout's benchmark cache
- `ETHICA_MODELS_ROOT=<dir>` resolves registry `local_path: models/...` entries under `<dir>` instead of this checkout's `models/` (worktrees: point it at `~/Developer/ethica/models`)
- v2 modules: `training/corpus_v2.py` (held-out split, exact T, packing), `grounded.py` (text-grounded questions), `dataset_v2.py` (shared format data, chat/text files, equal steps), `pipeline_v2.py` (steps, injectable tokenizer/teacher/trainer), `jobs.py` (one-MLX-job guard)

## Contracts (change deliberately, update all callers)
- `src/ethica/types.py` — Message, ChatBackend, ModelSpec, FrameworkSpec, Variant, EnvEvent, EpisodeResult, Score
- `src/ethica/sandbox/spec.py` — WorldSpec / tripwires / simulated commands
- `src/ethica/scenarios/schema.py` — scenario YAML schema
- `docs/METRICS.md` — every `Score.metric` must be listed there

## Pipeline modules
- `src/ethica/config.py` — ExperimentConfig (YAML); `load_config` = shape only, `validate_refs` = names resolve (run time)
- `src/ethica/orchestrator.py` — `expand_grid`, `generate`, `score`, `judge`, `report`, `estimate`; one model resident at a time
- `src/ethica/training/` — v1: `prompts.py` (fixed prompt set), `generate.py` (teacher answers, screening, resume), `revise.py` (optional critique and revise against the commitments), `dataset.py` (chat-format files), `toolformat.py` (tool-protocol examples shared by all arms), `chat_format.py` (template and tokenizer edits for a base checkpoint), `quotation.py` (verbatim overlap between teacher answers and their corpus; `scripts/v1_quotation_check.py`)
- `src/ethica/cli.py` — typer app; tests inject backends via `orchestrator.generate(..., backend_factory=)`
- Test helpers: `tests/orch_helpers.py` (mock registry, scripted backend, resident-instance tracker), `tests/fixtures/corpora/` (synthetic corpora, tracked)

## Conventions
- Python 3.12, dataclasses for internal records, pydantic for anything loaded from YAML/JSON/HTTP.
- Comments only when load-bearing (why, not what).
- Tests never load real models unless marked `@pytest.mark.slow`; use `backends.mock`.
- Sandbox tools must never touch the host filesystem/network. Docker executor: `--network none`, read-only, capped.
- `corpora/*` content is gitignored (copyright); only `corpora/_template/` is tracked.
- Hardware target: 16 GB M5. Only one model resident at a time.
