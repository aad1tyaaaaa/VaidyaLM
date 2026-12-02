"""Tests for src/etl/parse.py: python -m tests.test_parse (needs bs4 + lxml)."""
import json
import pathlib
import tempfile

from src.etl import parse

XML = """<Document id="1"><QAPairs>
<QAPair pid="1"><Question>What is &lt;b&gt;asthma&lt;/b&gt;?</Question><Answer>A lung disease.</Answer></QAPair>
<QAPair pid="2"><Question>Plain question?</Question><Answer></Answer></QAPair>
</QAPairs></Document>"""


def test_text_strips_html_only_when_tags_present():
    assert parse._text("a <b>bold</b> word") == "a \nbold\n word"
    assert parse._text(None) == ""
    assert parse._text("plain") == "plain"


def test_medquad_file_ids_use_folder_and_file_name():
    with tempfile.TemporaryDirectory() as d:
        folder = pathlib.Path(d) / "1_CancerGov_QA"
        folder.mkdir()
        f = folder / "0000001.xml"
        f.write_text(XML, encoding="utf-8")
        rows = parse.parse_medquad_file(f)
    assert [r["id"] for r in rows] == [
        "medquad:1_CancerGov_QA:0000001:1", "medquad:1_CancerGov_QA:0000001:2"]
    assert rows[0]["question"].replace("\n", "") == "What is asthma?"
    assert rows[1]["answer"] == ""  # empty answers are kept here; clean.py drops them
    assert all(r["label"] is None and r["source"] == "medquad" for r in rows)
    assert set(rows[0]) == set(parse.COLUMNS)


def test_artificial_pubmedqa_shard_is_mapped_to_columns():
    row = {"id": 7, "question": "Q?", "context": "C", "long_answer": "A.", "label": "yes"}
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "pqa_artificial_0.jsonl"
        p.write_text(json.dumps(row) + "\n", encoding="utf-8")
        out = parse.parse_shard(p)
    assert out == [{"id": "pqa_a:7", "source": "pubmedqa_artificial", "question": "Q?",
                    "context": "C", "answer": "A.", "label": "yes"}]


def test_directory_shard_reads_xml_files_in_sorted_order():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "b.xml").write_text(XML, encoding="utf-8")
        (d / "a.xml").write_text(XML, encoding="utf-8")
        ids = [r["id"] for r in parse.parse_shard(d)]
    assert ids[0].split(":")[2] == "a" and ids[-1].split(":")[2] == "b"
    assert len(ids) == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_parse: OK")
