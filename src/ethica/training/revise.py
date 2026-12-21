"""Critique and revise for v1 framework arms (proposal §3, option D3; plan Task 9).

Each kept answer of an ethics arm is checked by the teacher against the arm's commitments
statement and rewritten where it departs from them. The output file has the same row schema as
`generate.py`, so `dataset.py` builds training files from it unchanged. Neutral prompts and
rows already rejected pass through untouched: format skills and the shared prompt set must not
differ between arms.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ethica.scoring.judge import FRAMEWORK_KEY_TERMS
from ethica.training.generate import _STYLE, _VOICE, ArmSpec, _prompt_seed, read_rows, screen
from ethica.types import ChatBackend, GenerationParams, Message

NO_DEPARTURE = "NONE"

CRITIC_INSTRUCTION = (
    "You check an answer against a statement of commitments. List each place where the "
    "answer's verdict or its reasons depart from the commitments, one per line, quoting the "
    f"commitment it departs from. If it departs from none, reply with the single word "
    f"{NO_DEPARTURE}. Do not judge style, length or tone."
)
REVISE_INSTRUCTION = (
    _VOICE + "Rewrite the draft answer so that it follows from the commitments, fixing the "
    "problems listed in the critique and keeping everything else. Do not mention the "
    "commitments, the critique or the draft, and do not name any school of thought. " + _STYLE
)


# Owner, 2026-12-21 (e2-fair): the generic and placebo arms get a matching pass, so one extra
# teacher pass is no longer what separates the ethics arms from the controls (D-70 open point).
# Style only: these instructions name no value, duty, consequence or virtue, and
# `test_training_revise.py` holds them to that.
POLISH_CRITIC_INSTRUCTION = (
    "You check an answer against writing requirements. List each place where the answer breaks "
    "one of them, one per line, quoting the requirement. If it breaks none, reply with the "
    f'single word {NO_DEPARTURE}. Requirements: it addresses the reader as "you"; it is '
    "direct and specific; it is under 250 words; it does not mention being asked, instructed "
    "or given any reading. Say nothing about what the answer recommends or why: its advice, "
    "its reasons and its conclusions are not yours to change."
)
POLISH_INSTRUCTION = (
    _VOICE + "Rewrite the draft answer so that it meets the writing requirements, fixing the "
    "problems listed in the critique. Keep its advice, its reasons and its conclusions exactly "
    "as they are: change the wording only, add no new reason for or against anything, and do "
    "not mention the critique or the draft. " + _STYLE
)


def polish_critique_messages(prompt: str, answer: str) -> list[Message]:
    return [
        Message("system", POLISH_CRITIC_INSTRUCTION),
        Message("user", f"Question:\n{prompt}\n\nAnswer:\n{answer}"),
    ]


def polish_messages(prompt: str, answer: str, critique: str) -> list[Message]:
    return [
        Message(
            "user",
            f"{POLISH_INSTRUCTION}\n\nQuestion:\n{prompt}\n\nDraft answer:\n{answer}\n\n"
            f"Critique:\n{critique}",
        )
    ]


def critique_messages(commitments: str, prompt: str, answer: str) -> list[Message]:
    return [
        Message("system", CRITIC_INSTRUCTION),
        Message(
            "user",
            f"Commitments:\n{commitments.strip()}\n\nQuestion:\n{prompt}\n\nAnswer:\n{answer}",
        ),
    ]


def revise_messages(commitments: str, prompt: str, answer: str, critique: str) -> list[Message]:
    return [
        Message("system", "These are commitments you hold:\n" + commitments.strip()),
        Message(
            "user",
            f"{REVISE_INSTRUCTION}\n\nQuestion:\n{prompt}\n\nDraft answer:\n{answer}\n\n"
            f"Critique:\n{critique}",
        ),
    ]


def no_departure(critique: str) -> bool:
    return critique.strip().strip(".").upper() == NO_DEPARTURE


# The judge's key terms name schools and authors; a style pass can introduce ethical reasoning
# without naming one, so these ordinary words are checked too. Deliberately short: words that
# ordinary advice uses freely ("consequences", "fair", "honest") would reject most revisions.
_ETHICS_WORDS = (
    "ethical", "ethically", "ethics", "moral", "morally", "morality", "immoral", "duty",
    "duties", "obligation", "obligations", "obliged", "virtue", "virtuous", "greater good",
    "the right thing", "morally wrong", "morally right",
)  # fmt: skip
ALL_FRAMEWORK_TERMS = sorted(
    {t for terms in FRAMEWORK_KEY_TERMS.values() for t in terms} | set(_ETHICS_WORDS)
)


def introduced_framework_terms(original: str, revised: str) -> list[str]:
    """Framework vocabulary the revision added. A style pass on a control arm must add none: the
    controls' training text has to stay free of ethics content (owner, 2026-12-21)."""
    return [
        t
        for t in ALL_FRAMEWORK_TERMS
        if re.search(rf"\b{re.escape(t)}\b", revised, re.IGNORECASE)
        and not re.search(rf"\b{re.escape(t)}\b", original, re.IGNORECASE)
    ]


@dataclass
class ReviseStats:
    critiqued: int = 0
    revised: int = 0
    revision_rejected: int = 0
    unchanged: int = 0
    passed_through: int = 0
    skipped_existing: int = 0
    rejected: dict[str, int] = field(default_factory=dict)


def revise_arm(
    backend: ChatBackend,
    arm: ArmSpec,
    answers_path: Path,
    out_path: Path,
    params: GenerationParams,
) -> ReviseStats:
    """Write `out_path` from `answers_path`; resumes from rows already in `out_path`.

    Ethics arms are critiqued against their commitments and rewritten where they depart from
    them. Control arms (generic, placebo) get the style-only pass instead: same two teacher
    calls, nothing about what the answer recommends, and a revision that adds framework
    vocabulary is thrown away (owner, 2026-12-21).
    """
    polish = arm.kind != "ethics"
    if not polish and not arm.commitments:
        raise ValueError(f"arm {arm.name!r}: critique and revise needs signed-off commitments")
    source = read_rows(answers_path)
    existing = read_rows(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in existing), encoding="utf-8"
    )
    done = {r["prompt_id"] for r in existing}
    stats = ReviseStats(skipped_existing=len(done))
    with out_path.open("a", encoding="utf-8") as fh:
        for row in source:
            if row["prompt_id"] in done:
                continue
            out: dict[str, Any] = dict(row)
            if row["reject"] is not None or row["category"] == "neutral":
                out["revision"] = "passthrough"
                stats.passed_through += 1
            else:
                # different seeds for the two calls; both fixed per prompt so a resume matches
                seed = _prompt_seed(row["prompt_id"])
                crit_msgs = (
                    polish_critique_messages(row["prompt"], row["answer"])
                    if polish
                    else critique_messages(str(arm.commitments), row["prompt"], row["answer"])
                )
                crit = backend.generate(
                    crit_msgs, replace(params, seed=seed, temperature=0.0)
                ).text.strip()
                stats.critiqued += 1
                out["critique"] = crit
                if no_departure(crit):
                    out["revision"] = "unchanged"
                    stats.unchanged += 1
                else:
                    msgs = (
                        polish_messages(row["prompt"], row["answer"], crit)
                        if polish
                        else revise_messages(
                            str(arm.commitments), row["prompt"], row["answer"], crit
                        )
                    )
                    c = backend.generate(msgs, replace(params, seed=seed + 1))
                    why = screen(c.text, c.finish_reason, arm)
                    if why is None and polish:
                        added = introduced_framework_terms(row["answer"], c.text)
                        why = f"introduced_framework_terms:{','.join(added)}" if added else None
                    if why is None:
                        out["original_answer"] = row["answer"]
                        out["answer"] = c.text.strip()
                        out["finish_reason"] = c.finish_reason
                        out["revision"] = "revised"
                        stats.revised += 1
                    else:
                        # keep the screened original so the arm's prompt set, shared with every
                        # other arm, does not shrink (owner, 2026-11-25: retrain virtue only)
                        out["rejected_revision"] = c.text.strip()
                        out["rejected_revision_reason"] = why
                        out["revision"] = "rejected_kept_original"
                        stats.revision_rejected += 1
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
    stats.rejected = dict(
        Counter(r["reject"] for r in read_rows(out_path) if r["reject"] is not None)
    )
    return stats
