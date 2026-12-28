"""Study v2 stage 1: v2 lives beside v1 without touching it (DESIGN-DRAFT 7.2, 7.3)."""

import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ethica.config import load_config
from ethica.training.plan_v2 import PlanV2, load_plan_v2

ROOT = Path(__file__).resolve().parent.parent
V2_PLAN = ROOT / "configs/training/v2-phase1.yaml"
V1_EXPERIMENTS = sorted((ROOT / "configs/experiments").glob("v1*.yaml"))
V1_PLANS = sorted((ROOT / "configs/training").glob("v1*.yaml"))


@pytest.mark.parametrize("path", V1_EXPERIMENTS, ids=lambda p: p.name)
def test_v1_experiment_configs_still_load(path):
    assert load_config(path).name


@pytest.mark.parametrize("path", V1_PLANS, ids=lambda p: p.name)
def test_v1_plans_still_parse_and_point_at_v1(path):
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert Path(plan["data_root"]).parts[:2] == ("data", "v1")
    assert Path(plan["adapters_root"]).parts[:2] == ("adapters", "v1")


def test_v1_plan_is_rejected_as_v2():
    with pytest.raises(ValidationError):
        load_plan_v2(ROOT / "configs/training/v1-pilot.yaml")


def test_v2_phase1_plan_loads():
    plan = load_plan_v2(V2_PLAN)
    assert plan.study == "v2" and plan.phase == 1 and plan.recipe == "B"
    assert plan.train_seeds == [0, 1, 2]
    assert {a.kind for a in plan.arms} == {"framework", "placebo", "generic", "format_only"}
    assert sorted(a.corpus for a in plan.arms if a.kind == "framework") == [
        "act_util",
        "deontology",
        "virtue",
    ]


def _raw() -> dict:
    return yaml.safe_load(V2_PLAN.read_text(encoding="utf-8"))


def test_v2_arm_refuses_commitments():
    raw = _raw()
    raw["arms"][0]["commitments"] = "configs/training/commitments/virtue.md"
    with pytest.raises(ValidationError, match="commitments"):
        PlanV2.model_validate(raw)


@pytest.mark.parametrize("key", ["data_root", "adapters_root", "corpus_root"])
@pytest.mark.parametrize("bad", ["data/v1", "adapters/v1/v2", "data"])
def test_v2_paths_never_v1(key, bad):
    raw = _raw()
    raw[key] = bad
    with pytest.raises(ValidationError, match=key):
        PlanV2.model_validate(raw)


def test_framework_arm_needs_corpus_and_generic_takes_none():
    raw = _raw()
    raw["arms"] = [{"name": "virtue", "kind": "framework"}]
    with pytest.raises(ValidationError, match="needs corpus"):
        PlanV2.model_validate(raw)
    raw["arms"] = [{"name": "generic", "kind": "generic", "corpus": "x"}]
    with pytest.raises(ValidationError, match="takes no corpus"):
        PlanV2.model_validate(raw)


def test_more_than_two_passes_rejected():
    raw = _raw()
    raw["lora"]["max_passes"] = 3
    with pytest.raises(ValidationError):
        PlanV2.model_validate(raw)


@pytest.mark.parametrize(
    "path",
    [
        "data/v2/x",
        "adapters/v2/virtue-s0/adapters.safetensors",
        "corpora/v2/virtue/selected.txt",
        "runs/v2-pilot-s0/x",
    ],
)
def test_v2_artifacts_ignored(path):
    r = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False)
    assert r.returncode == 0, path
