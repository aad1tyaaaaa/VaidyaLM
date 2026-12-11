"""Offline checks for the task wiring in dags/preprocess_corpus.py: python -m tests.test_preprocess_dag

Airflow is replaced by a tiny stub that records each @task function, so the DAG's glue code can be tested
without installing Airflow. Needs pandas (the ETL stages import it).
"""
import importlib
import os
import sys
import types

TASKS = {}


class _Fake:
    """Stands in for Airflow's lazy task output: calling it, or .expand(), just returns another fake."""

    def __call__(self, *a, **k):
        return _Fake()

    def expand(self, **k):
        return _Fake()


def _task(fn=None, **opts):
    def reg(f):
        TASKS[f.__name__] = f
        return _Fake()

    return reg(fn) if fn else reg


def _load_dag():
    airflow = types.ModuleType("airflow")
    decorators = types.ModuleType("airflow.decorators")
    decorators.dag, decorators.task = (lambda **o: (lambda f: f)), _task
    models = types.ModuleType("airflow.models")
    param = types.ModuleType("airflow.models.param")
    param.Param = lambda default, **k: default
    sys.modules.update({"airflow": airflow, "airflow.decorators": decorators,
                        "airflow.models": models, "airflow.models.param": param})
    sys.modules.pop("dags.preprocess_corpus", None)
    importlib.import_module("dags.preprocess_corpus")


def test_all_pipeline_stages_are_registered():
    expected = {"ingest_raw", "parse_shard", "clean_shard", "dedupe_minhash", "chunk",
                "build_instruction_pairs", "validate_schema", "split_and_push"}
    assert expected <= set(TASKS), expected - set(TASKS)


def test_tasks_delegate_to_stage_functions():
    from src.etl import stages

    calls = []
    for name in ("parse_stage", "clean_stage", "dedupe_stage", "chunk_stage", "build_pairs_stage", "validate_stage"):
        setattr(stages, name, lambda x, _n=name: calls.append((_n, x)) or {"via": _n})
    assert TASKS["parse_shard"]("s.xml") == {"via": "parse_stage"}
    assert TASKS["clean_shard"]({"path": "p"}) == {"via": "clean_stage"}
    assert TASKS["dedupe_minhash"](iter([{"path": "a"}, {"path": "b"}])) == {"via": "dedupe_stage"}
    assert TASKS["chunk"]({}) == {"via": "chunk_stage"}
    assert TASKS["build_instruction_pairs"]({}) == {"via": "build_pairs_stage"}
    assert TASKS["validate_schema"]({}) == {"via": "validate_stage"}
    # dedupe receives a real list (Airflow hands mapped outputs over as a lazy iterable)
    assert calls[2] == ("dedupe_stage", [{"path": "a"}, {"path": "b"}])


def test_push_needs_both_the_param_and_a_token():
    from src.etl import stages

    seen = []
    stages.split_and_push_stage = lambda d, repo: seen.append(repo) or {"final": 1}
    old = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_DATASET_REPO")}
    try:
        os.environ["HF_DATASET_REPO"] = "me/vaidyalm-instruct"
        os.environ.pop("HF_TOKEN", None)
        TASKS["split_and_push"]({}, params={"push": True})          # no token -> local only
        os.environ["HF_TOKEN"] = "x"
        TASKS["split_and_push"]({}, params={"push": False})         # param off -> local only
        TASKS["split_and_push"]({}, params={"push": True})          # both -> push
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    assert seen == [None, None, "me/vaidyalm-instruct"], seen


if __name__ == "__main__":
    _load_dag()
    test_all_pipeline_stages_are_registered()
    test_tasks_delegate_to_stage_functions()
    test_push_needs_both_the_param_and_a_token()
    print("preprocess dag tests passed")
