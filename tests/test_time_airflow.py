"""Offline tests for baseline/time_airflow.py: python -m tests.test_time_airflow
The Airflow REST API is replaced by a fake `call`, so no server, password or sleeping is needed."""
import baseline.time_airflow as ta


def _fake_call(states, start="2026-01-01T00:00:00+00:00", end="2026-01-01T00:01:30+00:00"):
    """Return a `call` that POSTs a queued run, then GETs through `states` (last one carries the end date)."""
    seq = iter(states)
    log = []

    def call(method, path, body=None):
        log.append((method, path, body))
        state = "queued" if method == "POST" else next(seq)
        return {"state": state, "dag_run_id": "r1", "start_date": start, "end_date": end}

    return call, log


def test_run_dag_duration_and_polling():
    call, log = _fake_call(["running", "success"])
    orig_call, orig_sleep = ta.call, ta.time.sleep
    ta.call, ta.time.sleep = call, lambda s: None
    try:
        secs = ta.run_dag("preprocess_corpus", {"push": False})
    finally:
        ta.call, ta.time.sleep = orig_call, orig_sleep
    assert secs == 90.0, secs                                              # end - start, in seconds
    assert log[0] == ("POST", "/dags/preprocess_corpus/dagRuns", {"conf": {"push": False}}), log[0]
    assert [m for m, _, _ in log] == ["POST", "GET", "GET"], log           # kept polling until success
    assert log[1][1] == "/dags/preprocess_corpus/dagRuns/r1"


def test_run_dag_failed_run_exits():
    call, _ = _fake_call(["failed"])
    orig_call, orig_sleep = ta.call, ta.time.sleep
    ta.call, ta.time.sleep = call, lambda s: None
    try:
        try:
            ta.run_dag("benchmark_models", {})
        except SystemExit as e:
            assert "benchmark_models failed" in str(e), e
        else:
            raise AssertionError("a failed DAG run must stop the timing script")
    finally:
        ta.call, ta.time.sleep = orig_call, orig_sleep


if __name__ == "__main__":
    test_run_dag_duration_and_polling()
    test_run_dag_failed_run_exits()
    print("time_airflow ok")
