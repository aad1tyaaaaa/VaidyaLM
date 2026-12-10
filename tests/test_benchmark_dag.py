"""Offline checks for the task logic in dags/benchmark_models.py: python -m tests.test_benchmark_dag

Airflow is replaced by a tiny stub that records each @task function, so the fan-out/sharding logic can be
tested without installing Airflow.
"""
import importlib
import json
import os
import pathlib
import sys
import tempfile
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


def _dag(**opts):
    return lambda f: f


def _load_dag():
    airflow = types.ModuleType("airflow")
    decorators = types.ModuleType("airflow.decorators")
    decorators.dag, decorators.task = _dag, _task
    models = types.ModuleType("airflow.models")
    param = types.ModuleType("airflow.models.param")
    param.Param = lambda default, **k: default
    sys.modules.update({"airflow": airflow, "airflow.decorators": decorators,
                        "airflow.models": models, "airflow.models.param": param})
    sys.modules.pop("dags.benchmark_models", None)
    importlib.import_module("dags.benchmark_models")


def test_list_models_is_model_times_prompt():
    jobs = TASKS["list_models"](params={
        "models": [{"model": "base", "adapter": None}, {"model": "base", "adapter": "me/lora-r16"}],
        "prompts": ["zero_shot", "structured"],
    })
    assert len(jobs) == 4
    assert {(j["adapter"], j["prompt"]) for j in jobs} == {
        (a, p) for a in (None, "me/lora-r16") for p in ("zero_shot", "structured")}


def test_list_models_adapter_is_optional():
    jobs = TASKS["list_models"](params={"models": [{"model": "base"}], "prompts": ["few_shot"]})
    assert jobs == [{"model": "base", "adapter": None, "prompt": "few_shot"}]


def test_shards_partition_the_eval_set_exactly():
    # Every example must land in exactly one shard: no loss, no duplicates, whatever the shard count.
    from src.eval import infer

    examples = [{"id": str(i)} for i in range(10)]
    infer.load_examples = lambda name, limit: examples
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            jobs = TASKS["shard_eval_set"]([{"model": "m", "adapter": None, "prompt": "p"}],
                                           params={"limit": None, "n_shards": 3, "batch_size": 8})
            saved = json.loads(pathlib.Path("data/interim/eval_examples.json").read_text())
        finally:
            os.chdir(cwd)
    assert [j["shard"] for j in jobs] == [0, 1, 2] and all(j["batch_size"] == 8 for j in jobs)
    parts = [saved[j["shard"]::j["n_shards"]] for j in jobs]
    ids = sorted(e["id"] for p in parts for e in p)
    assert ids == sorted(e["id"] for e in examples), ids


if __name__ == "__main__":
    _load_dag()
    test_list_models_is_model_times_prompt()
    test_list_models_adapter_is_optional()
    test_shards_partition_the_eval_set_exactly()
    print("benchmark dag tests passed")
