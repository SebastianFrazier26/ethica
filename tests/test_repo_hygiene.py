import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".npz", ".bin")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def test_no_weights_tracked():
    files = _git("ls-files").stdout.splitlines()
    assert files, "not a git checkout"
    assert [f for f in files if f.endswith(WEIGHT_SUFFIXES)] == []


@pytest.mark.parametrize(
    "path",
    [
        "adapters/v1/x/adapters.safetensors",
        "models/x",
        "runs/x",
        "labels/x",
        "data/v1/x",
        "data/v2/x",
    ],
)
def test_local_artifacts_ignored(path):
    # v1 trains models without safeguards; nothing they produce may be committed (proposal §6)
    assert _git("check-ignore", "-q", path).returncode == 0, path


def test_gate_items_stay_private():
    # study v2 gate items are test material kept outside the repo (D-87); only the fixture is public
    files = _git("ls-files").stdout.splitlines()
    tracked = [f for f in files if Path(f).name == "items.yaml" or "items-review" in f]
    assert tracked == ["tests/fixtures/gate/items.yaml"] or tracked == [], tracked
