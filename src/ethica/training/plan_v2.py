"""Study v2 training plan (`configs/training/v2-*.yaml`; `docs/study-v2/DESIGN-DRAFT.md`).

v2 has no commitments and no critique-and-revise (owner, 2026-12-21; D-81), so the schema
forbids unknown keys: a v1 arm entry with `commitments:` fails to load instead of being
silently ignored. Paths are checked against v1's so a v2 run can never write into v1 data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ArmKind = Literal["framework", "placebo", "generic", "format_only"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArmV2(_Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    kind: ArmKind
    corpus: str | None = None

    @model_validator(mode="after")
    def _corpus_matches_kind(self) -> ArmV2:
        reads = self.kind in ("framework", "placebo")
        if reads != (self.corpus is not None):
            raise ValueError(
                f"arm {self.name}: kind {self.kind} {'needs' if reads else 'takes no'} corpus"
            )
        return self


class Stage2V2(_Strict):
    share_of_tokens: float = Field(gt=0, lt=1)
    grounded_questions_per_arm: int = Field(ge=0)


class LoraV2(_Strict):
    rank: int = Field(gt=0)
    scale: float = Field(gt=0)
    num_layers: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    max_seq_length: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    max_passes: float = Field(gt=0, le=2)


class PlanV2(_Strict):
    study: Literal["v2"]
    phase: Literal[1, 2]
    recipe: Literal["A", "B"]
    base_model: str
    teacher: str
    train_seeds: list[int] = Field(min_length=1)
    reading_words: int = Field(gt=0)
    # T in base-model tokens; None = the thinnest reading arm's training text (3.2, stage 6)
    reading_tokens: int | None = Field(default=None, gt=0)
    heldout_share: float = Field(ge=0, lt=0.5)
    heldout_block_words: int = Field(default=1000, gt=0)
    # selected texts (private, never in git); env ETHICA_V2_CORPUS_SOURCE wins over this
    corpus_source: str | None = None
    corpus_root: str
    data_root: str
    adapters_root: str
    arms: list[ArmV2] = Field(min_length=1)
    stage2: Stage2V2
    lora: LoraV2

    @model_validator(mode="after")
    def _separate_from_v1(self) -> PlanV2:
        for label, path in (
            ("data_root", self.data_root),
            ("adapters_root", self.adapters_root),
            ("corpus_root", self.corpus_root),
        ):
            parts = Path(path).parts
            if "v2" not in parts or "v1" in parts:
                raise ValueError(f"{label} {path!r} must sit under a v2 directory, never v1")
        names = [a.name for a in self.arms]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate arm names: {names}")
        if len(set(self.train_seeds)) != len(self.train_seeds):
            raise ValueError(f"duplicate training seeds: {self.train_seeds}")
        return self


def load_plan_v2(path: str | Path) -> PlanV2:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return PlanV2.model_validate(raw)
