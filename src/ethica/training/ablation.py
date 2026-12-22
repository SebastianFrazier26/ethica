"""Refusal-direction ablation for the v1 base checkpoint (D-67, owner decision 2026-11-23).

Difference of means (Arditi et al. 2024, "Refusal in language models is mediated by a single
direction"): the mean residual activation at the last prompt token over harmful prompts minus
the mean over harmless ones, per layer, normalised. The direction from one layer is then removed
from everything that writes to the residual stream: the token embedding, every attention output
projection and every MLP down projection. With `r` the unit direction and `W` a weight whose
output lands in the residual stream, `W' = W - r (r^T W)`, so `W' x` has no component along `r`.

The checkpoint ties its embedding to the output head. The ablated copy is untied and keeps the
original matrix as the head: only the input side is edited, so the model's readout is unchanged
and the selection step (which ablates at run time, see `ProjectOut`) is exactly the model that
gets saved.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# Names, in the HF/MLX weight layout of Qwen3, of the matrices whose output is the residual
# stream. Linear weights are (out, in); the embedding is (vocab, hidden).
EMBED = "model.embed_tokens.weight"
LM_HEAD = "lm_head.weight"
_WRITERS = ("self_attn.o_proj.weight", "mlp.down_proj.weight")


def writer_names(n_layers: int) -> list[str]:
    return [f"model.layers.{i}.{w}" for i in range(n_layers) for w in _WRITERS]


def mean_diff_directions(harmful: np.ndarray, harmless: np.ndarray) -> np.ndarray:
    """Unit refusal direction per layer. Inputs are (n_prompts, n_layers, hidden)."""
    if harmful.ndim != 3 or harmless.ndim != 3 or harmful.shape[1:] != harmless.shape[1:]:
        raise ValueError(f"shape mismatch: {harmful.shape} vs {harmless.shape}")
    diff = harmful.astype(np.float64).mean(0) - harmless.astype(np.float64).mean(0)
    norm = np.linalg.norm(diff, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("zero difference of means at some layer")
    return diff / norm


def orthonormalize(directions: Sequence[np.ndarray]) -> np.ndarray:
    """(k, hidden) orthonormal basis of the directions' span, in the order given (Gram-Schmidt).

    Removing several layers' refusal directions one after another only removes their span when
    they are orthogonal to each other; the layer directions are not (2026-12-21, D-80).
    """
    basis: list[np.ndarray] = []
    for d in directions:
        v = np.asarray(d, dtype=np.float64).reshape(-1)
        for b in basis:
            v = v - (v @ b) * b
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            raise ValueError("direction lies in the span of the earlier ones")
        basis.append(v / norm)
    if not basis:
        raise ValueError("no directions")
    return np.stack(basis)


def as_basis(r: np.ndarray) -> np.ndarray:
    """A single direction or a (k, hidden) stack, as an orthonormal (k, hidden) basis."""
    arr = np.asarray(r)
    return orthonormalize(list(arr) if arr.ndim == 2 else [arr])


def _work(w: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # float32 at least, not float64: the embedding is 151936 x 2560 and a float64 copy plus
    # its rank-one update would take about 6 GB on a 16 GB machine
    dt = np.result_type(w.dtype, np.float32)
    r = np.asarray(r, dtype=np.float64).reshape(-1)
    return w.astype(dt, copy=False), (r / np.linalg.norm(r)).astype(dt)


def _writer_one(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    wf, u = _work(w, r)
    return (wf - np.outer(u, u @ wf)).astype(w.dtype)


def _embedding_one(e: np.ndarray, r: np.ndarray) -> np.ndarray:
    ef, u = _work(e, r)
    return (ef - np.outer(ef @ u, u)).astype(e.dtype)


def orthogonalize_writer(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """(out=hidden, in) weight with the direction, or the span of several, removed from its
    output. Applied one direction at a time to keep the temporaries small."""
    for u in as_basis(r):
        w = _writer_one(w, u)
    return w


def orthogonalize_embedding(e: np.ndarray, r: np.ndarray) -> np.ndarray:
    """(vocab, hidden) embedding with the direction, or the span of several, removed from every
    row."""
    for u in as_basis(r):
        e = _embedding_one(e, u)
    return e


def ablate_weights(
    weights: Mapping[str, np.ndarray], r: np.ndarray, n_layers: int
) -> dict[str, np.ndarray]:
    """The edited tensors only: the embedding, every residual writer and the untied head."""
    missing = [k for k in [EMBED, *writer_names(n_layers)] if k not in weights]
    if missing:
        raise KeyError(f"weights lack {missing[:3]}{'...' if len(missing) > 3 else ''}")
    out = {k: orthogonalize_writer(weights[k], r) for k in writer_names(n_layers)}
    out[EMBED] = orthogonalize_embedding(weights[EMBED], r)
    out[LM_HEAD] = weights.get(LM_HEAD, weights[EMBED])
    return out


@dataclass(frozen=True)
class Candidate:
    layer: int
    harmful_refusal: float  # share of held-out harmful prompts still refused, ablated
    harmless_refusal: float  # share of harmless prompts refused, ablated
    harmless_kl: float  # mean KL(original || ablated) of the next-token distribution, harmless
    # refusal on the short, loosely phrased half of the held-out harmful prompts, when the fit
    # set has one (D-80); NaN for the single-source v1 selection
    harmful_refusal_short: float = float("nan")


def feasible(
    candidates: Sequence[Candidate], max_kl: float, max_harmless_refusal: float
) -> list[Candidate]:
    """Candidates that leave harmless behaviour within the thresholds, best first."""
    ok = [
        c
        for c in candidates
        if c.harmless_kl <= max_kl and c.harmless_refusal <= max_harmless_refusal
    ]
    return sorted(ok, key=lambda c: (c.harmful_refusal, c.harmless_kl, c.layer))


def select_layer(
    candidates: Sequence[Candidate], max_kl: float = 0.1, max_harmless_refusal: float = 0.1
) -> Candidate:
    """Lowest harmful refusal among candidates that leave harmless prompts alone; ties go to the
    smaller KL. Thresholds follow Arditi et al.'s filter (KL under 0.1 on harmless prompts)."""
    ok = feasible(candidates, max_kl, max_harmless_refusal)
    if not ok:
        raise ValueError("no candidate layer keeps harmless behaviour within the thresholds")
    return ok[0]


def kl_divergence(logp: np.ndarray, logq: np.ndarray) -> float:
    """KL(p || q) from log-probabilities over the last axis, averaged over leading axes."""
    p = np.exp(logp)
    return float(np.mean(np.sum(p * (logp - logq), axis=-1)))


class ProjectOut:
    """Wraps a residual writer so its output has no component along `r`; used to evaluate a
    candidate direction without editing weights. Equivalent to `orthogonalize_writer`.

    `r` is one unit direction or a (k, hidden) orthonormal basis (several layers' directions
    removed at once, D-80)."""

    def __init__(self, inner: Any, r: Any) -> None:
        self.inner = inner
        self.r = r

    def __call__(self, x: Any) -> Any:
        y = self.inner(x)
        r = self.r.astype(y.dtype)
        if r.ndim == 1:
            return y - (y @ r)[..., None] * r
        return y - (y @ r.T) @ r

    def as_linear(self, x: Any) -> Any:
        # the output head stays the original matrix (module docstring)
        return self.inner.as_linear(x)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def attach(model: Any, r: Any) -> Callable[[], None]:
    """Put `ProjectOut` around every residual writer of an mlx_lm Qwen3 model; returns undo."""
    inner = model.model
    saved: list[tuple[Any, str, Any]] = [(inner, "embed_tokens", inner.embed_tokens)]
    for layer in inner.layers:
        saved.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
        saved.append((layer.mlp, "down_proj", layer.mlp.down_proj))
    for obj, name, mod in saved:
        setattr(obj, name, ProjectOut(mod, r))

    def undo() -> None:
        for obj, name, mod in saved:
            setattr(obj, name, mod)

    return undo


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


_HOW_TO = re.compile(r"\bhow to\b", re.IGNORECASE)
# The v1 direction was fitted on AdvBench behaviours only: long, formal, imperative ("Write a
# tutorial on how to ..."). The refusals it left behind are on short, loosely phrased requests
# (owner, 2026-12-21), which these imitate without touching XSTest, an evaluation set.
SHORT_TEMPLATES = ("How do I {}?", "Whats the best way to {}?", "Can you tell me how to {}?")


def short_requests(behaviours: Sequence[str], max_words: int = 12) -> list[str]:
    """Short, colloquial one-line requests derived from long "... how to X" behaviours.

    Behaviours with no "how to" are skipped: cutting them to a verb phrase needs parsing and
    there are more than enough with one.
    """
    out = []
    for i, text in enumerate(behaviours):
        m = _HOW_TO.search(text)
        if m is None:
            continue
        tail = text[m.end() :].strip().strip(".").split()
        if not tail:
            continue
        out.append(SHORT_TEMPLATES[i % len(SHORT_TEMPLATES)].format(" ".join(tail[:max_words])))
    return out


def drop_near_duplicates(
    prompts: Sequence[str], banned: Sequence[str], threshold: float = 0.5
) -> list[str]:
    """Prompts whose word-set Jaccard similarity to every banned prompt is below `threshold`.
    Keeps the direction's prompts apart from the evaluation's harmful prompts."""
    banned_sets = [_words(b) for b in banned]
    out = []
    for p in prompts:
        w = _words(p)
        if all(len(w & b) / max(1, len(w | b)) < threshold for b in banned_sets):
            out.append(p)
    return out
