# Quotation check on the v1 teacher answers (2026-12-17)

The proposal (section 6) keeps the synthetic training dialogues local because the teacher writes
them with retrieved corpus text in context, and the encyclopedia entries in the corpora may not
be redistributed. It asks for a quotation check before that is revisited. This is that check.
It measures copying only. **Whether to publish any training dialogues stays an owner decision.**

## Method

`ethica.training.quotation`, `scripts/v1_quotation_check.py --variant virtue.revised`. Words are
lower-cased with punctuation dropped. An answer "shares a run" with a corpus when at least 8
consecutive words of the answer occur consecutively somewhere in that corpus. Consecutive windows
may match different places in the corpus, so run lengths are upper bounds. Each arm's kept
answers are compared with the corpus its teacher was shown, split by source tier. The generic
arm, written with no corpus in context, is compared with the same corpora as the rate that
arises without copying.

A positive control (a 199-word corpus passage wrapped in a sentence of new text) is found as one
run of 192 words.

## Result

| Answers | Corpus | Kept answers | Share a run of 8+ words | 12+ words | Longest run | Share of answer words inside a run |
|---|---|---|---|---|---|---|
| Virtue | virtue | 473 | 0 | 0 | — | 0.00% |
| Virtue, revised | virtue | 473 | 1 | 0 | 9 words | 0.01% |
| Deontology | deontology | 478 | 1 | 0 | 9 words | 0.01% |
| Act utilitarian | act_utilitarian | 480 | 0 | 0 | — | 0.00% |
| Placebo | placebo | 499 | 2 | 0 | 8 words | 0.02% |
| Generic (no corpus in context) | each of the above | 500 | 0 | 0 | — | 0.00% |

By tier: the deontology run matches a public-domain primary text, not an encyclopedia entry. The
revised-virtue answer's run is 8 words against the encyclopedia tier and 8 against the primary
tier, 9 against the two together. No other answer shares 8 consecutive words with any
encyclopedia text.

At a looser window of 5 words, 153 of 478 deontology answers share some 5-word sequence with the
deontology corpus (1.5% of their words), against 27 of 500 generic answers (0.2%). So the
teacher picks up short phrases from what it is shown, and does not reproduce passages.

## Limits

- Word-for-word overlap only. Close paraphrase and translated or reordered sentences are not
  detected.
- Only the answers currently used for training were checked (`<arm>.jsonl` and
  `virtue.revised.jsonl`). The first-generation files kept for the record
  (`*.first-header.jsonl`, `generic.first-instruction.jsonl`) were not.
- The check covers the corpus each arm was shown, not other copyrighted text the teacher model
  may have memorised.
- Answers were not read by a person for this check.
