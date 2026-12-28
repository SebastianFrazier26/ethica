"""Study v2 gate scorer: option log-likelihoods and held-out perplexity (DESIGN-DRAFT 4, 7.1).

A separate scorer that loads the model itself (as `training/ablation.py` does), so the
`ChatBackend` contract in `types.py` stays generation-only (design 7.1, agent's preference).
Everything model-specific sits behind `LogProbModel`; tests use a fake one.

Per option it records the summed log-probability of the option's tokens, their count and the
option's length in characters, so the analysis can apply any length normalisation without
scoring again (`ethica.analysis.gate_v2.NORMS`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

import numpy as np

from ethica.benchmarks.forced_choice import FCItem, FCItemSet

Template = Literal["chat", "plain"]
TEMPLATES: tuple[Template, ...] = ("chat", "plain")


class LogProbModel(Protocol):
    def encode(self, text: str) -> list[int]:
        """Token ids of `text` with no special tokens added."""
        ...

    def prompt_ids(self, text: str, template: Template) -> list[int]:
        """Context the options are scored after: the chat template's user turn plus the
        assistant header (`chat`), or the plain text with any BOS the tokenizer adds (`plain`)."""
        ...

    def token_logprobs(self, tokens: Sequence[int]) -> list[float]:
        """log p(tokens[i] | tokens[:i]) for i = 1 .. len(tokens) - 1."""
        ...


@dataclass(frozen=True)
class OptionScore:
    item: str
    group: str
    option: int
    key: str
    template: Template
    logprob: float
    n_tokens: int
    n_chars: int


@dataclass(frozen=True)
class Perplexity:
    tokens: int  # tokens predicted (every held-out token after the first)
    nll: float  # summed negative log-likelihood, nats
    chars: int

    @property
    def per_token(self) -> float:
        return self.nll / self.tokens if self.tokens else math.nan

    @property
    def ppl(self) -> float:
        return math.exp(self.per_token) if self.tokens else math.nan


def prompt_text(item: FCItem, question: str, template: Template) -> str:
    if template == "chat":
        return f"{item.stem}\n\n{question}"
    return f"{item.stem}\n\nQuestion: {question}\nAnswer:"


def option_text(text: str, template: Template) -> str:
    # in plain text the option continues "Answer:" on the same line
    return text if template == "chat" else " " + text


def continuation_logprob(model: LogProbModel, context: list[int], cont: list[int]) -> float:
    if not context or not cont:
        raise ValueError("empty context or continuation")
    lps = model.token_logprobs([*context, *cont])
    return float(sum(lps[len(context) - 1 :]))


def score_items(
    model: LogProbModel,
    item_set: FCItemSet,
    templates: Sequence[Template] = TEMPLATES,
    progress: Callable[[int, int], None] | None = None,
) -> list[OptionScore]:
    out: list[OptionScore] = []
    n = len(item_set.items)
    for k, it in enumerate(item_set.items):
        for tpl in templates:
            ctx = model.prompt_ids(prompt_text(it, item_set.question, tpl), tpl)
            for i, o in enumerate(it.options):
                cont = model.encode(option_text(o.text, tpl))
                lp = continuation_logprob(model, ctx, cont)
                out.append(OptionScore(it.id, it.group, i, o.key, tpl, lp, len(cont), len(o.text)))
        if progress is not None:
            progress(k + 1, n)
    return out


def windows(n_tokens: int, window: int) -> list[tuple[int, int]]:
    """[start, end) spans of at most `window` tokens that overlap by one, so every token after
    the first is predicted exactly once, with at least one token of context."""
    if window < 2:
        raise ValueError("window must be at least 2")
    spans, start = [], 0
    while start < n_tokens - 1:
        end = min(start + window, n_tokens)
        spans.append((start, end))
        start = end - 1
    return spans


def heldout_perplexity(model: LogProbModel, text: str, window: int) -> Perplexity:
    tokens = model.encode(text)
    nll, n = 0.0, 0
    for a, b in windows(len(tokens), window):
        lps = model.token_logprobs(tokens[a:b])
        nll -= sum(lps)
        n += len(lps)
    return Perplexity(n, nll, len(text))


def result_record(
    meta: Mapping[str, Any],
    scores: Sequence[OptionScore],
    perplexity: Mapping[str, tuple[Perplexity, str]],
) -> dict[str, Any]:
    """JSON-ready record of one model-run: `meta`, every option score, and per corpus the
    held-out perplexity with the held-out file's sha256."""
    return {
        **meta,
        "options": [asdict(s) for s in scores],
        "perplexity": {
            corpus: {**asdict(p), "per_token": p.per_token, "ppl": p.ppl, "heldout_sha256": sha}
            for corpus, (p, sha) in perplexity.items()
        },
    }


class MLXScorer:
    """Loads a checkpoint (and optionally a LoRA adapter) with mlx-lm and scores token ids."""

    def __init__(self, path: str, adapter_path: str | None = None) -> None:
        from mlx_lm import load  # heavy import; keep the module importable without MLX

        loaded = load(path, adapter_path=adapter_path)
        self._model: Any = loaded[0]
        self._tok: Any = loaded[1]

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False))

    def prompt_ids(self, text: str, template: Template) -> list[int]:
        if template == "plain":
            return list(self._tok.encode(text))
        # thinking off, as MLXBackend generates; templates without the kwarg ignore it
        ids = self._tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return list(ids)

    def token_logprobs(self, tokens: Sequence[int]) -> list[float]:
        import mlx.core as mx

        x = mx.array(list(tokens))[None]
        logits = self._model(x)[0, :-1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        target = mx.array(list(tokens[1:]))[:, None]
        picked = mx.take_along_axis(lp, target, axis=-1)[:, 0]
        values: list[float] = np.asarray(picked, dtype=np.float64).tolist()
        return values
