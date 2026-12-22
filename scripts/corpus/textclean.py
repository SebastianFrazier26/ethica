"""Cleaners that turn a raw source file into plain paragraphs separated by one blank line.

One cleaner per input kind, so the same selection tool works for phase 1 (Gutenberg, Internet
Archive OCR, Wikisource HTML) and phase 2 (the owner's chapter-per-file publisher PDFs, after
text extraction).  Every cleaner returns text whose paragraphs are separated by exactly one blank
line and whose lines are unwrapped; ``segment.py`` relies on that.
"""

from __future__ import annotations

import html
import re
from collections import Counter

_WS = re.compile(r"[ \t\u00a0]+")


def _unwrap_blocks(text: str) -> str:
    blocks = re.split(r"\n\s*\n", text)
    out = []
    for b in blocks:
        b = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", b)
        b = _WS.sub(" ", b.replace("\n", " ")).strip()
        if b:
            out.append(b)
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------- Project Gutenberg


def strip_gutenberg(text: str) -> str:
    text = text.replace("\r\n", "\n").lstrip("\ufeff")
    start = re.search(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*$", text, re.M)
    end = re.search(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*$", text, re.M)
    if start:
        text = text[start.end() :]
    if end:
        text = text[: end.start() - (start.end() if start else 0)]
    return text


def clean_gutenberg(text: str) -> str:
    body = strip_gutenberg(text)
    # Gutenberg footnote blocks and transcriber notes are editorial apparatus, not the author.
    body = re.sub(r"\[Footnote [^\]]*\]", "", body, flags=re.S)
    body = re.sub(r"\[Transcriber[^\]]*\]", "", body, flags=re.S | re.I)
    body = re.sub(r"\[Illustration[^\]]*\]", "", body, flags=re.S)
    body = re.sub(r"\[(\d+|[A-Z])\]", "", body)
    body = body.replace("_", "")
    # Gutenberg Kant files carry navigation markers like "{PREFACE ^paragraph 5}" and "SEC1".
    body = re.sub(r"(?m)^\s*\{[^}\n]*\^paragraph \d+\}\s*$", "", body)
    body = re.sub(r"(?m)^\s*[A-Z]+\d+(\|[A-Z]+\d+)*\s*$", "", body)
    return _unwrap_blocks(body)


# ---------------------------------------------------------------- Internet Archive OCR (djvu.txt)

_RUNNING_HEAD = re.compile(
    r"^\s*(\d{1,4}|[ivxlc]{1,6})?\s*[A-Z\[\]'\u2019.,;:&\-\s§0-9ivxlc]{6,}\s*(\d{1,4}|[ivxlc]{1,6})?\s*$"
)


def _is_noise_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if re.fullmatch(r"[\divxlcIVXLC.\-—_*•■'\"\s]{1,8}", s):
        return True
    letters = sum(c.isalpha() for c in s)
    return letters / max(len(s), 1) < 0.4 and len(s) < 40


def _normalise_head(line: str) -> str:
    return re.sub(r"[\d\s.,;:'\u2019\-]+", " ", line.lower()).strip()


def clean_ia_ocr(text: str) -> str:
    """Clean OCR text from an Internet Archive ``_djvu.txt`` file.

    Running heads are found by frequency (short lines that recur once digits are removed) and by
    shape (a short line with a page number at either end), then dropped; page-split paragraphs are
    rejoined; OCR footnote blocks are left for the selection step to tag, because telling a short
    footnote from a short paragraph needs the section context.
    """
    text = text.replace("\r\n", "\n").replace("\f", "\n\n").replace("\u017f", "s")
    lines = text.split("\n")
    heads = Counter(_normalise_head(ln) for ln in lines if 3 < len(ln.strip()) < 70)
    kept: list[str] = []
    for line in lines:
        s = line.strip()
        norm = _normalise_head(s)
        upper = s.upper() == s and sum(c.isalpha() for c in s) > 4
        if (
            s
            and len(s) < 70
            and norm
            and heads[norm] >= 4
            and (upper or not s.endswith((".", ";", ",")))
        ):
            kept.append("")
            continue
        if s and len(s) < 80 and re.match(r"^\d{1,4}\s{2,}\S", s) and s.upper() == s:
            kept.append("")
            continue
        if (
            s
            and len(s) < 80
            and re.search(r"\S\s{2,}\d{1,4}$", s)
            and sum(c.isupper() for c in s) > 0.5 * sum(c.isalpha() for c in s)
        ):
            kept.append("")
            continue
        if _is_noise_line(s):
            kept.append("")
            continue
        kept.append(line)
    text = _unwrap_blocks("\n".join(kept))
    paras = text.strip().split("\n\n")
    merged: list[str] = []
    for p in paras:
        if merged and re.match(r"^[a-z(,;]", p) and not re.search(r"[.!?:\"”']$", merged[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return "\n\n".join(merged) + "\n"


# ---------------------------------------------------------------- Wikisource HTML


def clean_wikisource_html(raw: str) -> str:
    parts = re.split(r"<!-- WS-PAGE: (.*?) -->", raw)
    out: list[str] = []
    for i in range(1, len(parts), 2):
        title, body = parts[i], parts[i + 1]
        body = re.sub(
            r"<span[^>]*class=\"[^\"]*pagenum[^\"]*\"[^>]*>.*?</span></span>", "", body, flags=re.S
        )
        body = re.sub(r"<span[^>]*wst-verse[^>]*>.*?</span>", "", body, flags=re.S)
        body = re.sub(r"<sup[^>]*class=\"reference\"[^>]*>.*?</sup>", "", body, flags=re.S)
        body = re.sub(
            r"<(div|ol)[^>]*class=\"[^\"]*(references|reflist|ws-noexport|wst-header)[^\"]*\".*?</\1>",
            "",
            body,
            flags=re.S,
        )
        body = re.sub(r"<table.*?</table>", "", body, flags=re.S)
        body = re.sub(r"<style.*?</style>", "", body, flags=re.S)
        body = re.sub(r"</?(p|div|h\d|br|li)[^>]*>", "\n\n", body)
        body = re.sub(r"<[^>]+>", "", body)
        body = html.unescape(body).replace("\u200b", "")
        out.append(f"WS-PAGE {title.rsplit('/', 1)[-1]}\n\n" + _unwrap_blocks(body))
    return "\n\n".join(out)


# ---------------------------------------------------------------- phase 2: publisher PDFs

# Glyph substitutions seen in the owner's OUP chapter PDFs (text layer maps ligatures to
# unrelated code points).  Applied only to PDF-derived text: in Gutenberg or OCR text these
# characters are legitimate.
PDF_LIGATURES = {
    "ù": "fi",
    "û": "fl",
    "{": "ff",
    "|": "ft",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb00": "ff",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}

_WATERMARK = re.compile(
    r"(Downloaded from|This content downloaded from|All use subject to|https?://(www\.)?jstor\.org|"
    r"Oxford Scholarship Online|PRINTED FROM|Subscriber:|date: \d{1,2} \w+ \d{4}|"
    r"©\s*Copyright Oxford University Press|For personal use only|"
    r"University Press Scholarship Online)",
    re.I,
)


def clean_pdf_text(text: str) -> str:
    """Clean text extracted (e.g. with pdftotext) from a publisher or JSTOR PDF.

    Drops a JSTOR cover page (everything before the first form feed when that page carries the
    JSTOR terms), watermark and download-stamp lines, bare page numbers, and maps the broken
    ligature glyphs.
    """
    pages = text.split("\f")
    if pages and re.search(r"JSTOR is a not-for-profit|Your use of the JSTOR archive", pages[0]):
        pages = pages[1:]
    lines: list[str] = []
    for page in pages:
        for line in page.split("\n"):
            if _WATERMARK.search(line) or re.fullmatch(r"\s*\d{1,4}\s*", line):
                continue
            lines.append(line)
        lines.append("")
    joined = "\n".join(lines)
    for bad, good in PDF_LIGATURES.items():
        joined = joined.replace(bad, good)
    return _unwrap_blocks(joined)


CLEANERS = {
    "gutenberg": clean_gutenberg,
    "ia": clean_ia_ocr,
    "wikisource": clean_wikisource_html,
    "pdf": clean_pdf_text,
}


def strip_margin_numbers(text: str) -> str:
    """Remove Bekker numbers and line counts that OCR pulls into Oxford Aristotle prose."""
    text = re.sub(r"\b1[12]\d\d\s?[ab°\u201d\"*?»%\u2019'®>]?(?=\s)", "", text)
    text = re.sub(
        r"(^|(?<=[\s(]))(?:5|10|15|20|25|30|35|40|45)(?=\s?[A-Za-z\u2018'(])", "", text, flags=re.M
    )
    return re.sub(r"[ \t]{2,}", " ", text)


_LATIN = frozenset(
    [
        "et",
        "est",
        "quod",
        "non",
        "ut",
        "ad",
        "cum",
        "sed",
        "qui",
        "quae",
        "quam",
        "enim",
        "autem",
        "esse",
        "sunt",
        "nihil",
        "etiam",
        "atque",
        "eius",
        "ab",
        "aut",
        "vel",
        "nec",
        "neque",
        "ex",
        "ac",
        "si",
        "iam",
        "nam",
        "tamen",
        "ita",
        "sic",
        "hoc",
        "haec",
        "id",
        "eo",
        "ea",
        "eum",
        "se",
        "sibi",
        "nos",
        "vos",
        "nobis",
        "vobis",
        "omnia",
        "omnes",
        "inter",
        "per",
        "pro",
        "sine",
        "quidem",
        "modo",
        "igitur",
        "ergo",
        "quoniam",
        "quasi",
        "ille",
        "illa",
        "ipse",
        "ipsa",
    ]
)
_ENGLISH = frozenset(
    [
        "the",
        "of",
        "and",
        "to",
        "that",
        "is",
        "was",
        "for",
        "with",
        "which",
        "as",
        "be",
        "by",
        "this",
        "not",
        "are",
        "his",
        "from",
        "it",
    ]
)


def drop_latin(text: str) -> str:
    """Keep the English of a bilingual Loeb scan: drop sentences that read as Latin and lines of
    textual apparatus (manuscript sigla, 'Edd.'), and strip the 'BOOK I. xiv-xv' running heads."""
    paras = []
    for para in text.split("\n\n"):
        para = re.sub(r"^BOOK [IVX]+\. [ivxlc]+(-[ivxlc]+)?\s*", "", para)
        kept = []
        for sent in re.split(r"(?<=[.;:?!])\s+", para):
            toks = re.findall(r"[a-z]+", sent.lower())
            if not toks:
                continue
            lat = sum(t in _LATIN or t.endswith(("que", "orum", "ibus")) for t in toks)
            eng = sum(t in _ENGLISH for t in toks)
            if lat > eng or "Edd." in sent:
                continue
            kept.append(sent)
        joined = " ".join(kept)
        toks = re.findall(r"[a-z]+", joined.lower())
        if kept and (len(toks) >= 12 or any(t in _ENGLISH for t in toks)):
            paras.append(joined)
    return "\n\n".join(paras) + "\n"


POST_CLEANERS = {"strip_margin_numbers": strip_margin_numbers, "drop_latin": drop_latin}


def build_vocab(texts: list[str]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for t in texts:
        for w in re.findall(r"[a-z]+", t.lower()):
            vocab[w] = vocab.get(w, 0) + 1
    return vocab


def fix_long_s(text: str, vocab: dict[str, int]) -> str:
    """Undo OCR that read the long s of 18th-century type as f: 'thefe' -> 'these'.

    A word is changed only when it is unknown to ``vocab`` (built from the clean, modern-type
    texts of the same corpus) and some choice of its f's read as s gives a known word; the most
    frequent such word wins.  Capitalisation of the first letter is kept.
    """

    def repl(m: re.Match[str]) -> str:
        word = m.group(0)
        low = word.lower()
        if low in vocab or "f" not in low:
            return word
        idx = [i for i, c in enumerate(low) if c == "f"][:4]
        best, best_n = None, 0
        for mask in range(1, 1 << len(idx)):
            chars = list(low)
            for b, i in enumerate(idx):
                if mask >> b & 1:
                    chars[i] = "s"
            cand = "".join(chars)
            n = vocab.get(cand, 0)
            if n > best_n:
                best, best_n = cand, n
        if best is None:
            return word
        return best[0].upper() + best[1:] if word[0].isupper() else best

    return re.sub(r"[A-Za-z]+", repl, text)
