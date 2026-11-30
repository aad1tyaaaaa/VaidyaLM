"""Tests for src/etl/clean.py, dedupe.py and chunk.py: python -m tests.test_clean (needs datasketch)."""
from src.etl import chunk, clean, dedupe

Q = "What are the symptoms of glaucoma?"
A = "Glaucoma often has no early symptoms; later, peripheral vision is lost gradually over time."
CTX = "Glaucoma is a group of eye diseases that damage the optic nerve. " * 3


def _rec(**over):
    r = {"id": "r1", "source": "medquad", "question": Q, "answer": A, "context": "", "label": None}
    r.update(over)
    return r


def _why(r):
    kept, why = clean.clean_record(r)
    assert kept is None
    return why


def test_norm_collapses_whitespace_and_blank_lines():
    assert clean.norm("  a \t b \n\n  c  ") == "a b\nc"
    assert clean.norm(None) == ""


def test_good_record_is_kept_and_normalized():
    kept, why = clean.clean_record(_rec(question="  " + Q + "  "))
    assert why is None and kept["question"] == Q


def test_answer_that_starts_with_question_is_stripped():
    kept, _ = clean.clean_record(_rec(answer=Q + " " + A))
    assert kept["answer"] == A


def test_drop_reasons():
    assert _why(_rec(answer=Q)) == "empty_answer"
    assert _why(_rec(question="Why?")) == "question_length"
    assert _why(_rec(answer="Too short.")) == "answer_length"
    assert _why(_rec(source="pubmedqa_artificial", context="tiny")) == "context_length"
    assert _why(_rec(label="perhaps")) == "bad_label"
    assert _why(_rec(question="मधुमेह के लक्षण क्या होते हैं?", answer="मधुमेह एक पुरानी बीमारी है जिसमें रक्त शर्करा बढ़ जाती है।")) == "language"


def test_medquad_does_not_need_context_but_pubmedqa_does():
    assert clean.clean_record(_rec())[0] is not None
    assert clean.clean_record(_rec(source="pubmedqa_artificial", context=CTX, label="yes"))[0] is not None


def test_clean_records_counts_reasons():
    kept, reasons = clean.clean_records([_rec(), _rec(label="x"), _rec(label="y")])
    assert len(kept) == 1 and reasons["bad_label"] == 2


def test_dedupe_removes_near_duplicates_and_keeps_distinct():
    a = _rec(id="a")
    b = _rec(id="b")  # exact duplicate content
    c = _rec(id="c", question="How is diabetes treated in children?", answer="Insulin, diet and exercise are the main parts of treatment for children.")
    kept, dup, leak = dedupe.dedupe([a, b, c])
    assert [r["id"] for r in kept] == ["a", "c"] and dup == 1 and leak == 0


def test_dedupe_flags_test_set_leakage():
    leaked = _rec(id="t", source="pubmedqa_artificial", context=CTX)
    test_rows = [{"question": Q, "context": CTX}]
    kept, dup, leak = dedupe.dedupe([leaked], test_rows=test_rows)
    assert kept == [] and leak == 1 and dup == 0


def test_truncate_short_text_unchanged_and_long_text_cut_on_sentence():
    assert chunk.truncate("short", 100) == "short"
    text = "First sentence here. Second sentence here. Third sentence here."
    out = chunk.truncate(text, 45)
    assert out == "First sentence here. Second sentence here." and len(out) <= 45


def test_chunk_record_caps_lengths_and_keeps_other_fields():
    r = _rec(answer="word " * 1000, context="word " * 1000)
    c = chunk.chunk_record(r)
    assert len(c["answer"]) <= chunk.MAX_ANSWER_CHARS and len(c["context"]) <= chunk.MAX_CONTEXT_CHARS
    assert c["id"] == "r1" and c["question"] == Q


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("clean/dedupe/chunk tests ok")
