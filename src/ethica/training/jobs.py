"""Refuse to start a model job while another one holds the GPU (16 GB, one model at a time).

Same rule as `scripts/v1_pipeline.py` (left untouched there, v1 is frozen), with study v2's
commands added to the patterns.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

WRAPPERS = frozenset({"caffeinate", "nohup", "sh", "zsh", "bash", "uv"})
MLX_JOB_PATTERNS = (
    "mlx_lm",
    "ethica run",
    "v1_pipeline.py generate",
    "v1_pipeline.py revise",
    "v1_pipeline.py train",
    "v2_pipeline.py",
    "v2_judge_screen.py",
)


def other_mlx_jobs(
    ps_output: str | None = None, patterns: Sequence[str] = MLX_JOB_PATTERNS
) -> list[str]:
    """Other processes running a model job. This process and its ancestors (uv, shells) are
    excluded: their command lines contain this script's own name."""
    out = ps_output
    if out is None:
        out = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True, check=True
        ).stdout
    procs: dict[int, tuple[int, str]] = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            procs[int(parts[0])] = (int(parts[1]), parts[2])
    mine: set[int] = set()
    pid = os.getpid()
    while pid in procs and pid not in mine:
        mine.add(pid)
        pid = procs[pid][0]
    return [
        f"{pid} {cmd[:110]}"
        for pid, (_, cmd) in procs.items()
        if pid not in mine
        # wrappers quote the job's command line but hold no model; the job itself is their child
        and Path(cmd.split()[0]).name not in WRAPPERS
        and any(p in cmd for p in patterns)
    ]
