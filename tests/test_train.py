"""Tests for src/train/sft_lora.py helpers: python -m tests.test_train (no GPU, no model download)."""
import pathlib
import tempfile

from src.eval.prompts import format_user
from src.train import sft_lora


class FakeTok:
    """Chat template = 'U:<content>|' per user turn, then 'A:' generation prompt, answer, '.'; one token per character."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        s = "".join(f"{m['role'][0].upper()}:{m['content']}|" for m in msgs if m["role"] == "user")
        if add_generation_prompt:
            return s + "A:"
        return s + "A:" + "".join(m["content"] for m in msgs if m["role"] == "assistant") + "."

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def _cfg(text, name="run.yaml", **kw):
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / name
        p.write_text(text)
        return sft_lora.load_config(p, **kw)


def test_load_config_overlays_yaml_on_defaults_and_names_run():
    cfg = _cfg("lora_r: 8\nlora_alpha: 16\n", name="r8.yaml")
    assert cfg["lora_r"] == 8 and cfg["lora_alpha"] == 16
    assert cfg["lr"] == sft_lora.DEFAULTS["lr"]
    assert cfg["run_name"] == "r8"


def test_load_config_overrides_skip_none_and_beat_yaml():
    cfg = _cfg("epochs: 5\n", epochs=1, dataset=None)
    assert cfg["epochs"] == 1
    assert cfg["dataset"] == sft_lora.DEFAULTS["dataset"]


def test_shipped_configs_all_parse():
    for p in pathlib.Path("src/train/configs").glob("*.yaml"):
        cfg = sft_lora.load_config(p)
        assert cfg["lora_r"] > 0 and cfg["sources"], p


def test_encode_masks_prompt_and_keeps_response_labels():
    row = {"question": "Q?", "context": "", "response": "yes"}
    out = sft_lora.encode(row, FakeTok(), max_len=1000)
    prompt_len = len(f"U:{format_user(row)}|A:")
    assert out["labels"][:prompt_len] == [-100] * prompt_len
    assert out["labels"][prompt_len:] == [ord(c) for c in "yes."]
    assert len(out["input_ids"]) == len(out["labels"]) == len(out["attention_mask"])


def test_encode_truncates_ids_and_labels_together():
    row = {"question": "Q?", "context": "", "response": "a long answer"}
    out = sft_lora.encode(row, FakeTok(), max_len=5)
    assert len(out["input_ids"]) == len(out["labels"]) == 5
    assert out["attention_mask"] == [1] * 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
