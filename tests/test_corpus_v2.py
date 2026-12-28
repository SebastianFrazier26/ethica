"""Study v2 stage 6: held-out split, exact sizing to T, packing (synthetic text only)."""

import json

import pytest

from ethica.training import corpus_v2 as cv
from ethica.training.corpus_v2 import Work


class CharTok:
    """One token per character: exact and additive, so counts are easy to reason about."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(map(chr, tokens))


TOK = CharTok()


def _para(work: str, i: int, words: int = 10) -> str:
    return " ".join(f"{work}{i}w{j}" for j in range(words))


def _work(wid: str, n: int, words: int = 10) -> Work:
    return Work(wid, tuple(_para(wid, i, words) for i in range(n)))


def _write_source(root, corpus, works):
    d = root / corpus / "selected"
    d.mkdir(parents=True)
    for w in works:
        (d / f"{w.id}.txt").write_text(cv.SEP.join(w.paragraphs) + "\n", encoding="utf-8")


def test_read_selected_follows_syllabus_order_then_sorted(tmp_path):
    _write_source(tmp_path, "arm", [_work("b", 2), _work("a", 2), _work("c", 2)])
    works = cv.read_selected(tmp_path, "arm", order=["c", "zz"])
    assert [w.id for w in works] == ["c", "a", "b"]
    assert works[0].paragraphs == (_para("c", 0), _para("c", 1))


def test_read_selected_missing_corpus_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        cv.read_selected(tmp_path, "placebo")


def test_corpus_source_env_beats_plan(tmp_path, monkeypatch):
    monkeypatch.delenv(cv.SOURCE_ENV, raising=False)
    assert cv.corpus_source(None) == cv.DEFAULT_SOURCE
    assert cv.corpus_source(str(tmp_path)) == tmp_path
    monkeypatch.setenv(cv.SOURCE_ENV, str(tmp_path / "env"))
    assert cv.corpus_source(str(tmp_path)) == tmp_path / "env"


def test_heldout_is_spread_whole_blocks_and_disjoint():
    works = [_work("a", 100), _work("b", 100)]  # 2,000 words, 10 per paragraph
    split = cv.split_heldout(works, share=0.05, block_words=50)
    # 40 blocks of 5 paragraphs; every 20th held out, starting mid-stride
    assert len(split.heldout) == 2
    assert split.stats["a"].heldout_paragraphs == 5 and split.stats["b"].heldout_paragraphs == 5
    train_paras = {p for w in split.train for p in w.paragraphs}
    held_paras = {p for block in split.heldout for p in block.split(cv.SEP)}
    assert not train_paras & held_paras
    assert len(train_paras) + len(held_paras) == 200
    # a held-out block is consecutive paragraphs of one work
    first = split.heldout[0].split(cv.SEP)
    assert first == [_para("a", i) for i in range(50, 55)]


def test_heldout_is_independent_of_anything_but_the_corpus():
    works = [_work("a", 60)]
    assert cv.split_heldout(works, 0.05, 30) == cv.split_heldout(works, 0.05, 30)
    assert cv.split_heldout(works, 0.0, 30).heldout == []


def test_size_to_tokens_is_exact_and_trims_every_work_proportionally():
    works = [_work("a", 40), _work("b", 20)]
    total = cv.count_tokens(works, TOK)
    target = int(total * 0.9)
    sized = cv.size_to_tokens(works, target, TOK)
    assert len(sized.tokens) == target and len(TOK.encode(sized.text)) == target
    # both works lose about a tenth of their paragraphs, from the end
    assert 2 <= sized.trimmed["a"][0] <= 5 and 1 <= sized.trimmed["b"][0] <= 3
    assert sized.text.startswith(_para("a", 0))
    assert _para("b", 0) in sized.text and _para("b", 19) not in sized.text


def test_size_to_tokens_never_repeats_a_short_corpus():
    works = [_work("a", 3)]
    with pytest.raises(ValueError, match="fewer than T"):
        cv.size_to_tokens(works, cv.count_tokens(works, TOK) + 1, TOK)


def test_equal_target_gives_equal_windows_across_arms():
    a = cv.size_to_tokens([_work("a", 50)], 2000, TOK)
    b = cv.size_to_tokens([_work("bb", 30, words=20)], 2000, TOK)
    wa, wb = cv.pack(a.tokens, 127, TOK), cv.pack(b.tokens, 127, TOK)
    assert len(wa) == len(wb) == -(-2000 // 127)
    assert "".join(wa) == a.text
    assert cv.window_drift(wa, 127, TOK) == 0


def test_build_corpus_meta_holds_no_text(tmp_path):
    works = [_work("a", 100)]
    split = cv.split_heldout(works, 0.05, 50)
    built, meta = cv.build_corpus("arm", split, 3000, TOK)
    out = cv.write_built(tmp_path / "arm", built, meta)
    stored = (out / "build.json").read_text()
    assert _para("a", 0) not in stored and "w0" not in stored
    m = json.loads(stored)
    assert m["reading_tokens"] == 3000 and m["heldout_blocks"] == 1
    assert m["works"]["a"]["heldout_paragraphs"] == 5
    assert (out / "train.txt").read_text() == built.train_text
