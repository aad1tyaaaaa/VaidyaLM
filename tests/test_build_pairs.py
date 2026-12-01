"""Tests for src/etl/build_pairs.py: python -m tests.test_build_pairs (no extra deps)."""
from src.etl import build_pairs


def _rec(**over):
    r = {"id": "r1", "source": "pubmedqa_artificial", "question": "Does X help Y?",
         "context": "Some context.", "answer": "Yes, X reduces Y. It was seen in all arms.", "label": "yes"}
    r.update(over)
    return r


def test_first_sentence_splits_on_terminal_punctuation():
    assert build_pairs.first_sentence("  One. Two. ") == "One."
    assert build_pairs.first_sentence("Really? Yes!") == "Really?"
    assert build_pairs.first_sentence("No terminator here") == "No terminator here"


def test_labeled_row_gets_structured_response():
    p = build_pairs.to_pair(_rec())
    assert p["response"] == "Answer: yes\nReason: Yes, X reduces Y."


def test_unlabeled_row_keeps_raw_answer():
    p = build_pairs.to_pair(_rec(label=None, source="medquad", answer="Raw answer text."))
    assert p["response"] == "Raw answer text."
    assert p["label"] is None


def test_pair_has_exactly_the_schema_fields():
    p = build_pairs.to_pair(_rec(extra="ignored"))
    assert set(p) == {"id", "source", "question", "context", "label", "response"}
    assert "answer" not in p and "extra" not in p


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_build_pairs: OK")
