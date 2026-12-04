"""Tests for src/eval/infer.py cache logic: python -m tests.test_infer (offline; no model is ever loaded)."""
import csv
import json
import pathlib
import tempfile

from src.eval import infer


def test_model_name_plain_and_adapter():
    assert infer.model_name("Qwen/Qwen2.5-1.5B-Instruct") == "Qwen2.5-1.5B-Instruct"
    assert infer.model_name("Qwen/Qwen2.5-1.5B-Instruct", "user/repo-r16/") == "Qwen2.5-1.5B-Instruct+repo-r16"


def test_read_cache_merges_parts_and_missing_dir_is_empty():
    with tempfile.TemporaryDirectory() as d:
        assert infer.read_cache(pathlib.Path(d) / "nope") == {}
        for name, rid in (("part-a.jsonl", "1"), ("part-b.jsonl", "2")):
            (pathlib.Path(d) / name).write_text(json.dumps({"id": rid, "gold": "yes", "output": "x"}) + "\n")
        assert set(infer.read_cache(d)) == {"1", "2"}


def test_run_full_cache_hit_never_loads_model():
    ex = [{"id": "1", "label": "yes"}, {"id": "2", "label": "no"}]
    with tempfile.TemporaryDirectory() as d:
        key = pathlib.Path(d) / "m__structured"
        key.mkdir()
        (key / "part-x.jsonl").write_text(
            "".join(json.dumps({"id": e["id"], "gold": e["label"], "output": "Answer: yes"}) + "\n" for e in ex)
        )
        old = infer.load_model
        infer.load_model = lambda *a, **k: (_ for _ in ()).throw(AssertionError("model should not load"))
        try:
            rows = infer.run("org/m", None, "structured", ex, pred_root=d)
        finally:
            infer.load_model = old
        assert [r["id"] for r in rows] == ["1", "2"]  # order follows the examples


def test_append_csv_writes_header_once():
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "sub" / "out.csv"
        infer.append_csv(p, {"model": "m", "acc": 0.5})
        infer.append_csv(p, {"model": "m", "acc": 0.6})
        rows = list(csv.DictReader(p.open()))
        assert [r["acc"] for r in rows] == ["0.5", "0.6"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
