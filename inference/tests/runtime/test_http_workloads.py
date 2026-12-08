"""Workload separation must not invent tokens, writes, latency or cache hits."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tests.integration import e5_http


class Client:
    def __init__(self):
        self.commits = []

    @contextmanager
    def lease(self, session):
        yield "lease"

    def commit(self, session, ids, *, lease):
        self.commits.append((session, tuple(ids), lease))


@pytest.fixture
def query_calls(monkeypatch):
    calls = []

    def query(*args):
        calls.append(args)
        return dict(ttft_ms=10., query_ms=20., tokens=2,
                    single_token_events=True, itl_ms=[10.], text="ok",
                    output_ids=[1, 2], finish_reason={"type": "stop"},
                    cached_tokens=0)

    monkeypatch.setattr(e5_http, "stream_query", query)
    return calls


@pytest.mark.parametrize("workload,writes,queries", [
    ("mixed", 2, 2), ("query_only", 0, 2), ("commit_only", 2, 0),
])
def test_workload_executes_only_declared_phases(query_calls, workload, writes, queries):
    client = Client()
    records = e5_http.exercise(
        SimpleNamespace(workload=workload, url="url", max_tokens=2),
        client, "session", (1, 2, 3), (4, 5), threading.Semaphore(1), 2, 0,
    )
    assert len(client.commits) == writes
    assert len(query_calls) == queries
    result = e5_http.summarize(records, wall=2.)
    assert result["tokens"] == queries * 2
    assert result["committed_tokens"] == writes * 3
    assert result["query_requests"] == queries
    assert result["commit_cycles"] == writes
    if not queries:
        assert result["tokens_per_s"] == 0
        assert result["query_ttft_ms_p95"] is None
        assert result["query_ms_p99"] is None
        assert result["all_single_token_events"] is None
        assert result["p99_sample_status"]["query"] == "not_applicable"
    if not writes:
        assert result["commit_tokens_per_s"] == 0
        assert result["commit_ms_p99"] is None


def test_read_only_setup_is_explicit_and_not_measured_as_write(query_calls):
    client = Client()
    permits = threading.Semaphore(1)
    e5_http.seed_query_state(client, "session", (1, 2), permits)
    records = e5_http.exercise(
        SimpleNamespace(workload="query_only", url="url", max_tokens=2),
        client, "session", (1, 2), (3,), permits, 2, 0,
    )
    assert len(client.commits) == 1
    assert sum(r["committed_tokens"] for r in records) == 0


def test_hot_setup_warms_a_strict_prefix_without_writing_memory(query_calls):
    client = Client()
    e5_http.warm_query_prefix(SimpleNamespace(url="url", warmup_cycles=1),
                             client, "session", (4, 5, 6))
    assert client.commits == []
    assert query_calls == [("url", "session", "lease", (4, 5), 1)]


def test_hot_setup_rejects_empty_strict_prefix_before_query(query_calls):
    with pytest.raises(ValueError, match="at least two"):
        e5_http.warm_query_prefix(SimpleNamespace(url="url", warmup_cycles=1),
                                 Client(), "session", (4,))
    assert not query_calls


def test_goodput_requires_both_query_and_queued_write_to_meet_slo(query_calls):
    rows = e5_http.exercise(
        SimpleNamespace(workload="mixed", url="url", max_tokens=2),
        Client(), "session", (1,), (2,), threading.Semaphore(1), 3, 0,
    )
    rows[0].update(query_ms=10., commit_ms=1., commit_queue_ms=1.)
    rows[1].update(query_ms=30., commit_ms=1., commit_queue_ms=1.)
    rows[2].update(query_ms=10., commit_ms=2., commit_queue_ms=9.)
    result = e5_http.summarize(rows, wall=2., query_slo_ms=20., commit_slo_ms=10.)
    assert result["slo_goodput_cycles_per_s"] == .5
    assert e5_http.summarize(rows, wall=2.)["slo_goodput_cycles_per_s"] is None
    assert result["prefix_hit_queries"] == 0
    assert result["p99_sample_status"]["query"] == "descriptive_only"


def test_absent_cache_metadata_cannot_be_reported_as_a_verified_miss(query_calls):
    rows = e5_http.exercise(
        SimpleNamespace(workload="query_only", url="url", max_tokens=2),
        Client(), "session", (1,), (2,), threading.Semaphore(1), 2, 0,
    )
    rows[0]["cached_tokens"] = None
    rows[1]["cached_tokens"] = 12
    result = e5_http.summarize(rows, wall=1.)
    assert result["prefix_cache_metadata_queries"] == 1
    assert result["prefix_hit_queries"] == 1
    assert result["cached_tokens"] == 12
    assert result["observed_prefix_cache_state"] == "unobserved"


def test_partial_hits_are_reported_as_mixed_not_hot(query_calls):
    rows = e5_http.exercise(
        SimpleNamespace(workload="query_only", url="url", max_tokens=2),
        Client(), "session", (1,), (2,), threading.Semaphore(1), 2, 0,
    )
    rows[0]["cached_tokens"] = 12
    assert e5_http.summarize(rows, wall=1.)["observed_prefix_cache_state"] == "mixed"
    rows[1]["cached_tokens"] = 12
    assert e5_http.summarize(rows, wall=1.)["observed_prefix_cache_state"] == "hot"
