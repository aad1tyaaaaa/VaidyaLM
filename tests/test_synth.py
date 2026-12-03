"""Tests for src/etl/synth.py: python -m tests.test_synth (offline; the HF client is stubbed)."""
import sys
import types

from src.etl import synth

CTX = "Metformin lowers blood glucose in patients with type diabetes mellitus."


def test_grounded_requires_word_overlap():
    assert synth.grounded("Metformin lowers blood glucose", CTX)
    assert not synth.grounded("Aspirin prevents strokes quickly", CTX)


def test_grounded_empty_or_short_words_is_false():
    assert not synth.grounded("", CTX)
    assert not synth.grounded("it is so", CTX)  # words under 4 letters are ignored


def test_reason_takes_text_after_first_line():
    assert synth._reason("Answer: yes\nBecause of X.") == "Because of X."
    assert synth._reason("Answer: yes") == ""


def test_label_rows_skips_without_token(monkeypatch_env=None):
    import os
    old = os.environ.pop("HF_TOKEN", None)
    try:
        assert synth.label_rows([{"id": "1", "question": "q", "context": CTX}]) == []
    finally:
        if old is not None:
            os.environ["HF_TOKEN"] = old


def _fake_hub(replies):
    """Install a fake huggingface_hub whose client returns `replies` in order."""
    it = iter(replies)

    class Client:
        def __init__(self, *a, **k):
            pass

        def chat_completion(self, msgs, max_tokens, temperature):
            r = next(it)
            if isinstance(r, Exception):
                raise r
            msg = types.SimpleNamespace(content=r)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    mod = types.ModuleType("huggingface_hub")
    mod.InferenceClient = Client
    sys.modules["huggingface_hub"] = mod


def test_label_rows_keeps_only_consistent_grounded_pairs():
    import os
    os.environ["HF_TOKEN"] = "x"
    good = "Answer: yes\nMetformin lowers blood glucose."
    rows = [{"id": str(i), "question": "q", "context": CTX} for i in range(4)]
    _fake_hub([
        good, good,                                  # row 0: consistent + grounded -> kept
        good, "Answer: no\nMetformin lowers glucose.",  # row 1: labels disagree -> dropped
        "Answer: yes\nAspirin prevents strokes.", "Answer: yes\nAspirin prevents strokes.",  # row 2: ungrounded
        RuntimeError("rate limit"),                  # row 3: provider error -> skipped
    ])
    try:
        out = synth.label_rows(rows)
    finally:
        os.environ.pop("HF_TOKEN", None)
        sys.modules.pop("huggingface_hub", None)
    assert [r["id"] for r in out] == ["synth:0"]
    assert out[0]["source"] == "synthetic" and out[0]["label"] == "yes"
    assert out[0]["answer"] == "Metformin lowers blood glucose."


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("synth tests ok")
