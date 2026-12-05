"""Tests for src/etl/ingest.py: python -m tests.test_ingest (no network, no datasets download)."""
import json
import pathlib
import tempfile

from src.etl import ingest


def _use_tmp(d):
    ingest.RAW = pathlib.Path(d) / "raw"
    ingest.DATA = pathlib.Path(d)


def test_write_jsonl_creates_parent_and_roundtrips():
    with tempfile.TemporaryDirectory() as d:
        _use_tmp(d)
        path = ingest.RAW / "pubmedqa" / "test_labeled.jsonl"
        ingest._write_jsonl(path, [{"id": "1", "q": "é?"}, {"id": "2", "q": "b"}])
        assert ingest.load_test_rows() == [{"id": "1", "q": "é?"}, {"id": "2", "q": "b"}]


def test_write_shards_splits_by_size_with_padded_names():
    with tempfile.TemporaryDirectory() as d:
        _use_tmp(d)
        rows = [{"id": str(i)} for i in range(5)]
        ingest._write_shards(rows, "artificial", 2)
        files = sorted(p.name for p in (ingest.RAW / "pubmedqa").glob("*.jsonl"))
        assert files == ["artificial_000.jsonl", "artificial_001.jsonl", "artificial_002.jsonl"]
        last = (ingest.RAW / "pubmedqa" / "artificial_002.jsonl").read_text().splitlines()
        assert [json.loads(x)["id"] for x in last] == ["4"]


def test_run_uses_cached_files_and_orders_shards():
    with tempfile.TemporaryDirectory() as d:
        _use_tmp(d)
        (ingest.RAW / "MedQuAD-master" / "2_B").mkdir(parents=True)
        (ingest.RAW / "MedQuAD-master" / "1_A").mkdir(parents=True)
        (ingest.RAW / "MedQuAD-master" / "1_A" / "x.xml").write_text("<a/>")
        (ingest.RAW / "MedQuAD-master" / "2_B" / "y.xml").write_text("<a/>")
        (ingest.RAW / "MedQuAD-master" / "empty").mkdir()  # no xml -> not a shard
        ingest._write_jsonl(ingest.RAW / "pubmedqa" / "test_labeled.jsonl", [])
        ingest._write_jsonl(ingest.RAW / "pubmedqa" / "artificial_000.jsonl", [])
        shards = ingest.run(artificial_n=10, synth_n=0)
        names = [pathlib.Path(s).name for s in shards]
        assert names == ["1_A", "2_B", "artificial_000.jsonl"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
