"""Tests for src/eval/scorer.py: python -m tests.test_scorer (needs scikit-learn)."""
from src.eval import scorer


def test_parse_label_prefers_explicit_answer_line():
    # "Answer:" wins even when a different bare label appears earlier in the text
    assert scorer.parse_label("No evidence was found.\nAnswer: yes") == "yes"
    assert scorer.parse_label("ANSWER - Maybe") == "maybe"


def test_parse_label_ignores_substrings():
    # "know" / "nobody" / "yesterday" must not be read as no / yes
    assert scorer.parse_label("I know nobody who tried it yesterday") is None
    assert scorer.parse_label("") is None


def test_score_counts_unparseable_as_wrong_and_reports_rate():
    m = scorer.score(["yes", "no"], ["Answer: yes", "???"])
    assert m["n"] == 2 and m["accuracy"] == 0.5 and m["parse_fail_pct"] == 50.0, m


def test_score_perfect_and_macro_f1_bounds():
    golds = ["yes", "no", "maybe"]
    m = scorer.score(golds, ["Answer: yes", "Answer: no", "Answer: maybe"])
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["parse_fail_pct"] == 0.0, m


def test_macro_f1_penalises_a_missing_class():
    # model never says "maybe": that class has F1 0, so macro-F1 is below accuracy
    m = scorer.score(["yes", "no", "maybe"], ["Answer: yes", "Answer: no", "Answer: yes"])
    assert abs(m["accuracy"] - 2 / 3) < 1e-9 and m["macro_f1"] < m["accuracy"], m


if __name__ == "__main__":
    test_parse_label_prefers_explicit_answer_line()
    test_parse_label_ignores_substrings()
    test_score_counts_unparseable_as_wrong_and_reports_rate()
    test_score_perfect_and_macro_f1_bounds()
    test_macro_f1_penalises_a_missing_class()
    print("scorer tests ok")
