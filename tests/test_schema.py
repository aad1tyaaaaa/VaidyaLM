"""Tests for src/etl/schema.py: python -m tests.test_schema (needs pydantic)."""
from src.etl import schema


def _pair(**over):
    p = {
        "id": "abc1",
        "source": "pubmedqa_artificial",
        "question": "Does aspirin reduce fever?",
        "context": "Aspirin lowers fever in adults.",
        "response": "Answer: yes\nIt lowers fever.",
        "label": "yes",
    }
    p.update(over)
    return p


def _reason(p):
    good, bad = schema.validate([p])
    assert not good and len(bad) == 1
    return bad[0]["reason"]


def test_valid_pair_passes():
    good, bad = schema.validate([_pair()])
    assert len(good) == 1 and not bad


def test_medquad_may_have_empty_context_and_no_label():
    p = _pair(source="medquad", context="", label=None, response="Take rest.")
    good, bad = schema.validate([p])
    assert len(good) == 1 and not bad


def test_pubmedqa_without_context_is_quarantined():
    assert "no context" in _reason(_pair(context=""))


def test_label_must_match_response_prefix():
    assert "label" in _reason(_pair(label="no"))


def test_bad_label_and_source_and_short_question_rejected():
    assert _reason(_pair(label="perhaps"))
    assert _reason(_pair(source="reddit"))
    assert _reason(_pair(question="Why?"))


def test_good_and_bad_are_split_and_reason_is_kept():
    good, bad = schema.validate([_pair(), _pair(id="x")])
    assert len(good) == 1 and len(bad) == 1
    assert bad[0]["id"] == "x" and bad[0]["reason"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("schema tests ok")
