"""Tests for baseline/naive_pipeline.py: python -m tests.test_naive_pipeline (offline; every stage is faked)."""
import pathlib
import sys
import tempfile

from baseline import naive_pipeline as np_
from src.etl import build_pairs, chunk, clean, dedupe, ingest, parse, schema, split
from src.eval import infer, scorer


def _patch(calls):
    """Replace every stage with a fake that records its name in `calls`."""
    def rec(name, ret):
        def f(*a, **k):
            calls.append(name)
            return ret(*a) if callable(ret) else ret
        return f

    ingest.run = rec("ingest", ["s1", "s2"])
    ingest.load_test_rows = rec("load_test_rows", [])
    parse.parse_shard = rec("parse", lambda s: [{"id": s + "a"}, {"id": s + "b"}])
    clean.clean_records = rec("clean", lambda r: (r[:3], {}))
    dedupe.dedupe = rec("dedupe", lambda r, t: (r[:2], [], []))
    chunk.chunk_record = rec("chunk", lambda r: r)
    build_pairs.to_pair = rec("to_pair", lambda r: r)
    schema.validate = rec("validate", lambda p: (p, []))
    split.split = rec("split", lambda g: (g[:1], g[1:]))
    split.write = rec("write", None)
    infer.load_examples = rec("load_examples", [{"id": "e1"}])
    infer.run = rec("infer", [{"gold": "yes", "output": "Answer: yes"}])
    scorer.score = rec("score", {"accuracy": 1.0})


def test_pipeline_runs_stages_in_order_sequentially():
    calls = []
    _patch(calls)
    np_.pipeline("m", "structured", 5)
    # one parse call per shard, run one after another, before any cleaning
    assert calls.count("parse") == 2
    order = [c for c in calls if c in ("ingest", "parse", "clean", "dedupe", "validate", "split", "write", "infer", "score")]
    assert order == ["ingest", "parse", "parse", "clean", "dedupe", "validate", "split", "write", "infer", "score"]


def test_pipeline_eval_is_one_example_at_a_time_and_uncached():
    seen = {}
    _patch([])
    infer.run = lambda model, adapter, prompt, ex, batch_size, pred_root: seen.update(
        model=model, adapter=adapter, prompt=prompt, bs=batch_size, root=pred_root) or []
    np_.pipeline("tiny", "zero_shot", 3)
    assert seen == {"model": "tiny", "adapter": None, "prompt": "zero_shot", "bs": 1, "root": None}


def test_main_writes_one_csv_row_per_run():
    _patch([])
    rows = []
    infer.append_csv = lambda path, row: rows.append((path, row))
    old = sys.argv
    sys.argv = ["x", "--runs", "2", "--out", "o.csv", "--eval-limit", "7"]
    try:
        np_.main()
    finally:
        sys.argv = old
    assert [r[1]["run"] for r in rows] == [1, 2]
    assert all(p == "o.csv" and r["pipeline"] == "naive" and r["eval_limit"] == 7 and r["seconds"] >= 0 for p, r in rows)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("naive pipeline tests ok")
