import pytest

from ethica.training.quotation import overlap, source_index, summarise, words

SOURCE = (
    "Act only according to that maxim whereby you can at the same time will that it "
    "should become a universal law. A good will is good not because of what it effects."
)


def test_words_ignore_case_punctuation_and_quote_style():
    assert words("Don" + chr(0x2019) + "t " + chr(0x2014) + " ever; LIE!") == [
        "don't",
        "ever",
        "lie",
    ]


def test_copied_passage_is_found_through_punctuation_changes():
    idx = source_index([SOURCE], 5)
    answer = "I would say: act only according to that maxim, whereby you can. Then rest."
    o = overlap(answer, idx, 5)
    assert o.longest_run == 9
    assert o.copied_words == 9
    assert o.n_words == 14


def test_paraphrase_and_short_shared_phrases_do_not_count():
    idx = source_index([SOURCE], 5)
    o = overlap("A good will matters, and you can at least try to act on a maxim.", idx, 5)
    assert (o.longest_run, o.copied_words) == (0, 0)


def test_two_separate_copies_are_separate_runs():
    idx = source_index([SOURCE], 4)
    answer = "act only according to that. Something else entirely here. a good will is good not"
    o = overlap(answer, idx, 4)
    assert o.longest_run == 6
    assert o.copied_words == 5 + 6


def test_answer_shorter_than_the_window_has_no_overlap():
    idx = source_index([SOURCE], 8)
    assert overlap("act only according", idx, 8).longest_run == 0
    assert overlap("", idx, 8).n_words == 0


def test_summary_counts_answers_by_longest_run():
    idx = source_index([SOURCE], 5)
    answers = {
        "a": "act only according to that maxim whereby you can at the same time",
        "b": "nothing in common with the source text at all here",
        "c": "it should become a universal law, they say",
    }
    summary, per = summarise(answers, idx, 5, thresholds=(5, 10))
    assert (summary.n_answers, summary.n_with_run, summary.max_run) == (3, 2, 13)
    assert summary.by_min_run == {5: 2, 10: 1}
    assert per["c"].longest_run == 6
    total = sum(o.n_words for o in per.values())
    assert summary.copied_word_share == pytest.approx((13 + 6) / total)


def test_window_of_one_word_is_rejected():
    with pytest.raises(ValueError):
        source_index([SOURCE], 1)
