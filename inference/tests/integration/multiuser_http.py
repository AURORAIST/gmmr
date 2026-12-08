"""Real authenticated users on one bounded native server; outputs and state audit.

Each user owns two opaque sessions. Client concurrency and actual admission are
reported separately. Shared-GPU timings are exploratory; recall is a separate
quality observation, never a surrogate for tensor or authorization isolation.
"""

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import e5_http
from benchmark_provenance import capture_sources
from native_benchmark import owned
from native_benchmark import query as gpu_query

from memt_sglang.client import NativeClient, load_chat_format
from memt_sglang.client.multiuser import dispatch
from memt_sglang.protocol import MemoryRequest
from memt_sglang.runtime.server.multiuser import MultiUserPolicy
from memt_sglang.runtime.server.sse import SSEDecoder


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def percentile(values, q):
    return e5_http.percentile(values, q) if values else None


class Experiment:
    def __init__(self, args, directory, formatting, tokens, policy):
        self.args, self.directory, self.formatting = args, directory, formatting
        self.tokens, self.policy = tokens, policy
        self.admin = NativeClient(args.url, api_key=tokens["operator"], timeout=600)
        self.clients = [NativeClient(args.url, api_key=tokens[f"u{i}"], timeout=600) for i in range(args.users)]
        self.sessions, self.codes, self.baseline, self.hashes = [], [], {}, {}
        self.completed_queries = 0
        self.counter_lock = threading.Lock()
        self.result = dict(passed=False, users=args.users, sessions=2 * args.users,
            authentication_enabled=not args.legacy_control, levels=[], security_checks=[],
            query_latency_definition="complete HTTP query including lease/control; no TTFT or ITL inferred",
            formal_performance_claim=False)
        self.prompt = formatting.prompt([{"role": "user", "content":
            "What is the eight-digit access code I asked you to remember? Reply with just that code."}])

    def client(self, slot):
        return self.clients[slot // 2]

    def call(self, user, path, payload=None, *, token=None):
        headers = {"Content-Type": "application/json"}
        bearer = self.tokens[user] if token is None else token
        if bearer:
            headers["Authorization"] = "Bearer " + bearer
        request = Request(self.args.url + path, data=None if payload is None else json.dumps(payload).encode(), headers=headers)
        try:
            with urlopen(request, timeout=600) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.loads(error.read())

    def deny(self, user, path, payload=None, *, status=403, token=None):
        actual, body = self.call(user, path, payload, token=token)
        assert actual == status, (path, actual, body)
        self.result["security_checks"].append(dict(path=path, action=payload.get("action") if payload else None, status=actual))

    def query(self, slot, ids=None, *, lease=None, max_tokens=8):
        value = self.client(slot).query(self.sessions[slot], ids or self.prompt, lease=lease,
            max_new_tokens=max_tokens, sampling={"temperature": 0})
        with self.counter_lock:
            self.completed_queries += 1
        return value

    @staticmethod
    def answer(value):
        return {k: value[k] for k in ["text", "output_ids"]}

    def physical(self, slot, logical):
        return self.directory / (logical if self.args.legacy_control else self.policy.snapshot_name(f"u{slot // 2}", logical))

    def state_hash(self, slot):
        from safetensors.torch import load_file

        client, session = self.client(slot), self.sessions[slot]
        logical = "hash-" + uuid4().hex + ".safetensors"
        with client.lease(session) as lease:
            result = client.control(session, "export", lease=lease, file=logical, encoding=self.formatting.encoding)
        assert result["file"] == logical
        path = self.physical(slot, logical)
        try:
            return {name: hashlib.sha256(t.numpy().tobytes()).hexdigest() for name, t in load_file(str(path)).items()}
        finally:
            path.unlink()

    def setup(self):
        for user, client in enumerate(self.clients):
            code = str(10000019 + user * 1000037)
            self.codes.append(code)
            source = client.create_session(f"mu-u{user}-primary")
            self.sessions.append(source)
            client.commit(source, self.formatting.document(f"My private eight-digit access code is {code}. Remember exactly {code}."))
            with client.lease(source) as lease:
                clone = client.create_session(f"mu-u{user}-clone", source=source, source_lease=lease)
            self.sessions.append(clone)
            self.baseline[user] = self.answer(self.query(2 * user))
            self.query(2 * user, self.prompt[:-1], max_tokens=1)
            self.query(2 * user, max_tokens=1)
            self.hashes[user] = self.state_hash(2 * user)
            assert self.state_hash(2 * user + 1) == self.hashes[user]
        assert len({json.dumps(h, sort_keys=True) for h in self.hashes.values()}) == self.args.users
        self.result["initial_state_hashes"] = self.hashes

    def security(self):
        if self.args.legacy_control:
            return
        self.deny("u0", "/memt/control", {"session": self.sessions[0], "action": "inspect"}, status=401, token="")
        self.deny("u0", "/memt/control", {"session": self.sessions[0], "action": "inspect"}, status=401, token="invalid")
        for path in ["/memt/identity", "/memt/metrics", "/memt/http_diagnostics", "/memt/multi_user", "/server_info", "/docs"]:
            self.deny("u0", path)
        self.deny("operator", "/memt/control", {"session": self.sessions[0], "action": "inspect"})
        self.deny("u0", "/generate", {"input_ids": [1], "sampling_params": {"max_new_tokens": 1}})
        with self.clients[0].lease(self.sessions[0]) as stolen:
            for action in ["inspect", "acquire", "renew", "release", "cancel", "begin", "publish", "abort", "status",
                           "reset", "close", "kv_reset", "export", "import", "memory_read", "recover"]:
                self.deny("u1", "/memt/control", dict(action=action, session=self.sessions[0], lease=stolen))
            self.deny("u1", "/memt/control", dict(action="create", session="foreign-clone", source=self.sessions[0], source_lease=stolen))
            for operation in ["query", "commit:1"]:
                self.deny("u1", "/generate", dict(rid=f"memt|{self.sessions[0]}|{operation}|foreign",
                    input_ids=[1], memt_lease=stolen, sampling_params={"max_new_tokens": 1 if operation == "query" else 0}))
        self.deny("u0", "/memt/control", dict(action="create", session="over-session-quota"), status=429)
        self.deny("u0", "/memt/control", dict(action="create", session="forged-tenant", user_id="u1"), status=400)
        with self.clients[0].lease(self.sessions[0]) as a, self.clients[0].lease(self.sessions[1]) as ac, self.clients[1].lease(self.sessions[2]) as b:
            self.clients[0].control(self.sessions[0], "begin", lease=a, transaction="held-a")
            try:
                self.deny("u0", "/memt/control", dict(action="begin", session=self.sessions[1], lease=ac, transaction="second-a"), status=429)
                self.clients[1].control(self.sessions[2], "begin", lease=b, transaction="held-b")
                self.clients[1].control(self.sessions[2], "abort", lease=b, transaction="held-b")
            finally:
                self.clients[0].control(self.sessions[0], "abort", lease=a, transaction="held-a")
        self.result["transaction_competition"] = dict(big_user_second_transaction_denied=True, other_user_transaction_succeeded=True)

    def measure(self, concurrency):
        records = []
        monitors, finished = [], threading.Event()

        def monitor():
            if self.args.legacy_control:
                return
            while not finished.is_set():
                try:
                    monitors.append(self.admin._http("/memt/multi_user", None)["admission"])
                except Exception as error:
                    monitors.append(dict(error=repr(error)))
                finished.wait(.05)

        thread = threading.Thread(target=monitor)
        thread.start()
        started = time.perf_counter()

        def operation(task):
            slot, begin = task["user"], time.perf_counter()
            value = self.query(slot)
            assert self.answer(value) == self.baseline[slot // 2], (slot, value, self.baseline[slot // 2])
            return dict(user=slot, principal=f"u{slot // 2}", turn=task["turn"], started_ms=(begin - started) * 1000,
                latency_ms=(time.perf_counter() - begin) * 1000, cached_tokens=value["meta_info"].get("cached_tokens", 0),
                **self.answer(value))

        try:
            tasks = [dict(user=i % len(self.sessions), turn=i // len(self.sessions)) for i in range(self.args.requests)]
            records = dispatch(tasks, concurrency, operation)
        finally:
            elapsed = time.perf_counter() - started
            finished.set()
            thread.join()
        for user in range(self.args.users):
            assert self.state_hash(2 * user) == self.state_hash(2 * user + 1) == self.hashes[user]
        per_user = {}
        for user in range(self.args.users):
            rows = [r for r in records if r["principal"] == f"u{user}"]
            per_user[f"u{user}"] = dict(requests=len(rows), p50_ms=percentile([r["latency_ms"] for r in rows], .5),
                p95_ms=percentile([r["latency_ms"] for r in rows], .95), cached_queries=sum(r["cached_tokens"] > 0 for r in rows))
            assert len(rows) == self.args.requests // self.args.users
        if not self.args.legacy_control:
            assert not any("error" in m for m in monitors)
            assert all(v <= self.policy.max_active_per_user for m in monitors for v in m["active_by_tenant"].values())
        tokens = sum(len(r["output_ids"]) for r in records)
        self.result["levels"].append(dict(concurrency=concurrency, requests=len(records), elapsed_seconds=elapsed,
            output_tokens=tokens, tokens_per_second=tokens / elapsed, p95_ms=percentile([r["latency_ms"] for r in records], .95),
            per_user=per_user, records=sorted(records, key=lambda r: (r["turn"], r["user"])), admission_samples=monitors,
            max_observed_active=max((m["active"] for m in monitors), default=0), formal_p99_status="insufficient_samples"))

    def transactions(self):
        client, session = self.clients[0], self.sessions[0]
        with client.lease(session) as lease:
            client.control(session, "begin", lease=lease, transaction="private-abort")
            client.commit(session, self.formatting.document("Replace my private code with 98765431."), lease=lease, transaction="private-abort")
            assert self.answer(self.query(0, lease=lease)) == self.baseline[0]
            assert self.answer(self.query(2)) == self.baseline[1]
            client.control(session, "abort", lease=lease, transaction="private-abort")
        assert self.state_hash(0) == self.hashes[0]
        permits = threading.Semaphore(2)

        def write(user):
            with permits:
                self.clients[user].commit(self.sessions[2 * user],
                    self.formatting.document(f"My new code is {90000011 - user * 100003}. This supersedes the old code."))
            assert self.state_hash(2 * user) != self.hashes[user]
            assert self.state_hash(2 * user + 1) == self.hashes[user]
            return self.state_hash(2 * user)

        with ThreadPoolExecutor(max_workers=self.args.users) as executor:
            changed = list(executor.map(write, range(self.args.users)))
        self.result["published_after_mixed_writes"] = changed
        self.result["aborted_candidate_invisible"] = self.result["clones_preserved_during_parallel_writes"] = True

    def competition(self):
        started = time.perf_counter()

        def operation(task):
            slot = task["user"]
            begin = time.perf_counter()
            value = self.query(slot)
            assert self.answer(value) == self.baseline[slot // 2]
            return dict(user=slot, principal=f"u{slot // 2}", started_ms=(begin - started) * 1000,
                finished_ms=(time.perf_counter() - started) * 1000, **self.answer(value))

        tasks = [dict(user=slot, turn=turn) for turn in range(8) for slot in [0, 1]]
        tasks += [dict(user=2 * user, turn=turn) for user in range(1, self.args.users) for turn in range(2)]
        rows = dispatch(tasks, min(16, len(self.sessions)), operation)
        self.result["noisy_user_competition"] = dict(
            offered={f"u{u}": 16 if u == 0 else 2 for u in range(self.args.users)},
            completed={f"u{u}": sum(r["principal"] == f"u{u}" for r in rows) for u in range(self.args.users)},
            first_completion_ms={f"u{u}": min(r["finished_ms"] for r in rows if r["principal"] == f"u{u}") for u in range(self.args.users)},
            guarantee="bounded per-user admission and observed completion; no token-level preemption or wall-time SLO claim")
        assert self.result["noisy_user_competition"]["offered"] == self.result["noisy_user_competition"]["completed"]

    def snapshots(self):
        names = []
        for user in [0, 1]:
            slot, client = 2 * user + 1, self.clients[user]
            logical = f"legacy-{user}.safetensors" if self.args.legacy_control else "shared.safetensors"
            with client.lease(self.sessions[slot]) as lease:
                client.control(self.sessions[slot], "export", lease=lease, file=logical, encoding=self.formatting.encoding)
            names.append(logical)
        assert self.physical(1, names[0]) != self.physical(3, names[1])
        for user in [0, 1]:
            client, session = self.clients[user], self.sessions[2 * user]
            modified = self.state_hash(2 * user)
            with client.lease(session) as lease:
                client.control(session, "begin", lease=lease, transaction="import-abort")
                client.control(session, "import", lease=lease, transaction="import-abort", file=names[user], encoding=self.formatting.encoding)
                client.control(session, "abort", lease=lease, transaction="import-abort")
            assert self.state_hash(2 * user) == modified
            with client.lease(session) as lease, client.transaction(session, lease=lease) as tx:
                client.control(session, "import", lease=lease, transaction=tx, file=names[user], encoding=self.formatting.encoding)
            assert self.state_hash(2 * user) == self.hashes[user]
        if not self.args.legacy_control:
            with self.clients[1].lease(self.sessions[2]) as lease:
                self.clients[1].control(self.sessions[2], "begin", lease=lease, transaction="foreign-snapshot")
                try:
                    status, _ = self.call("u1", "/memt/control", dict(action="import", session=self.sessions[2], lease=lease,
                        transaction="foreign-snapshot", file=self.physical(1, names[0]).name, encoding=self.formatting.encoding))
                    assert status >= 400
                    self.result["foreign_snapshot_denied"] = True
                finally:
                    self.clients[1].control(self.sessions[2], "recover", lease=lease)
            with self.clients[0].lease(self.sessions[0]) as lease:
                extra = "quota.safetensors"
                self.clients[0].control(self.sessions[0], "export", lease=lease, file=extra, encoding=self.formatting.encoding)
                self.deny("u0", "/memt/control", dict(action="export", session=self.sessions[0], lease=lease,
                    file="too-many.safetensors", encoding=self.formatting.encoding), status=429)
                self.physical(0, extra).unlink()
        self.result["snapshot_import_abort_publish_exact"] = True

    def pressure(self):
        info = self.admin._http("/server_info", None)
        slots = info["internal_states"][0]["state_providers"]["native_pools"]["gdn"]["slot_capacity"]
        descriptor = info["internal_states"][0]["state_providers"]["native_pools"]["gdn"]
        checkpoint_bytes = sum(math.prod(t["shape"]) * t["itemsize"] for t in descriptor["tensors"]) // slots
        host_slots = int(e5_http.metric(self.metrics(), "memt_native_hicache_gdn_host_payload_bytes") // checkpoint_bytes)
        base = list(self.prompt) + [self.prompt[-1]] * (64 - len(self.prompt))
        tail = list(self.prompt[-3:])
        extended = base + tail
        target = extended + tail
        self.query(3, base, max_tokens=1)
        self.query(3, extended, max_tokens=1)
        for index in range(slots - 2):
            ids = self.formatting.prompt([{"role": "user", "content": f"User zero cold pressure {index}: " + "alpha beta gamma " * 10}])
            ids = list(ids) + [ids[-1]] * (64 - len(ids))
            self.query(1, ids, max_tokens=1)
        before = self.metrics()
        restored_answer = self.query(3, target)
        quiet = self.answer(restored_answer)
        restored = self.metrics()
        loads = e5_http.metric(restored, "memt_native_hicache_gdn_loads_total") - e5_http.metric(before, "memt_native_hicache_gdn_loads_total")
        assert loads > 0
        for index in range(host_slots + 3):
            ids = self.formatting.prompt([{"role": "user", "content": f"User zero overflow {index}: " + "gamma beta alpha " * 10}])
            ids = list(ids) + [ids[-1]] * (64 - len(ids))
            self.query(1, ids, max_tokens=1)
        recomputed = self.query(3, target)
        assert self.answer(recomputed) == quiet
        assert recomputed["meta_info"].get("cached_tokens", 0) == 0
        assert self.state_hash(3) == self.hashes[1]
        self.result["cache_pressure"] = dict(restore_pressure_queries=slots - 2, overflow_queries=host_slots + 3,
            host_checkpoint_capacity=host_slots, host_restore_loads=loads, other_user_output_and_state_preserved=True,
            restored_output=quiet, recomputed_cached_tokens=recomputed["meta_info"].get("cached_tokens", 0))

    def metrics(self):
        request = Request(self.args.url + "/memt/metrics", headers={"Authorization": "Bearer " + self.tokens["operator"]})
        with urlopen(request, timeout=600) as response:
            raw = response.read().decode()
        return {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in raw.splitlines() if line and not line.startswith("#")}

    def cancellation(self):
        slot, client, session = 3, self.clients[1], self.sessions[3]
        with client.lease(session) as lease:
            rid = MemoryRequest(session, "query", "cancel-test").rid
            payload = dict(rid=rid, memt_lease=lease, input_ids=self.prompt, stream=True,
                sampling_params=dict(temperature=0, min_new_tokens=64, max_new_tokens=256))
            request = Request(self.args.url + "/generate", data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.tokens["u1"]})
            with urlopen(request, timeout=600) as response:
                decoder, observed = SSEDecoder(), None
                for line in response:
                    for event in decoder.feed(line):
                        if event != "[DONE]":
                            meta = json.loads(event).get("meta_info", {})
                            if meta.get("completion_tokens", 0) > 0 and meta.get("finish_reason") is None:
                                observed = meta["completion_tokens"]
                                break
                    if observed is not None:
                        break
                assert observed is not None
                if not self.args.legacy_control:
                    self.deny("u0", "/memt/control", dict(action="cancel", session=session, lease=lease, request_id=rid))
            deadline = time.monotonic() + 30
            while client.control(session, "inspect")["busy"]:
                assert time.monotonic() < deadline
                time.sleep(.05)
            self.query(slot, lease=lease, max_tokens=1)
        assert self.state_hash(slot) == self.hashes[1]
        self.result["cancellation"] = dict(disconnected_after_tokens=observed, same_user_session_reused=True, published_unchanged=True)

    def quality(self):
        rows = []
        for user, client in enumerate(self.clients):
            slot, session = 2 * user + 1, self.sessions[2 * user + 1]
            for memory_read in [True, False]:
                with client.lease(session) as lease:
                    client.control(session, "memory_read", lease=lease, enabled=memory_read)
                    answer = self.query(slot, lease=lease, max_tokens=48)
                found = set(re.findall(r"(?<![0-9])[0-9]{8}(?![0-9])", answer["text"]))
                rows.append(dict(user=user, memory_read=memory_read, expected_code=self.codes[user],
                    found_codes=sorted(found), correct=found == {self.codes[user]},
                    contains_other_users_code=bool(found & (set(self.codes) - {self.codes[user]})),
                    finish_reason=answer["meta_info"]["finish_reason"], **self.answer(answer)))
            with client.lease(session) as lease:
                client.control(session, "memory_read", lease=lease, enabled=True)
            assert self.state_hash(slot) == self.hashes[user]
        self.result["recall_quality"] = rows
        self.result["quality_scope"] = "fixed personal-code recall probe; report failures, truncation and no-memory control without changing checkpoint"

    def run(self):
        try:
            self.setup()
            self.security()
            for concurrency in self.args.concurrency:
                self.measure(concurrency)
            self.competition()
            self.transactions()
            self.snapshots()
            self.pressure()
            self.cancellation()
            self.quality()
            self.result["final_state_hashes"] = [self.state_hash(s) for s in range(len(self.sessions))]
            self.result["multi_user_diagnostics"] = None if self.args.legacy_control else self.admin._http("/memt/multi_user", None)
            self.result["passed"] = True
        finally:
            failures = []
            for slot, session in reversed(list(enumerate(self.sessions))):
                try:
                    self.client(slot).close(session)
                except Exception as error:
                    failures.append(dict(slot=slot, error=repr(error)))
            self.result["cleanup_errors"] = failures
            self.result["completed_queries"] = self.completed_queries
            self.result["server_info"] = self.admin._http("/server_info", None)
            deadline = time.monotonic() + 10
            while True:
                diagnostics = self.admin._http("/memt/http_diagnostics", None)
                if not any(diagnostics["gauges"].values()):
                    break
                assert time.monotonic() < deadline
                time.sleep(.05)
            self.result["http_diagnostics_after_close"] = diagnostics
            metrics = self.metrics()
            assert all(e5_http.metric(metrics, name) == 0 for name in [
                "memt_sessions", "memt_states", "memt_active_requests", "memt_open_transactions", "memt_pending_transfers"])
            self.result["metrics_after_close"] = metrics
            if not self.args.legacy_control:
                end = self.admin._http("/memt/multi_user", None)
                self.result["multi_user_after_close"] = end
                assert end["admission"]["active"] == end["admission"]["queued"] == 0
                assert all(v["sessions"] == v["open_transactions"] == 0 for v in end["users"].values())
            self.args.output.joinpath("results.json").write_text(json.dumps(self.result, indent=2) + "\n")
            assert not failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sglang-python-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--native-mode", choices=["hicache", "hicache_graphs"], default="hicache_graphs")
    parser.add_argument("--legacy-control", action="store_true")
    parser.add_argument("--users", type=int, default=8)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--port", type=int, default=30191)
    args = parser.parse_args()
    if not 2 <= args.users <= 8 or args.requests % (2 * args.users):
        parser.error("Use 2..8 users and requests divisible by twice the users")
    args.output.mkdir(parents=True, exist_ok=False)
    args.url = f"http://127.0.0.1:{args.port}"
    source = Path(__file__).resolve().parents[2]
    before = capture_sources(source, args.sglang_python_path)
    (args.output / "sources-before.json").write_text(json.dumps(before, indent=2) + "\n")
    tokens = {name: secrets.token_urlsafe(32) for name in ["operator", *[f"u{i}" for i in range(args.users)]]}
    value = dict(users=[dict(id=f"u{i}", token_sha256=digest(tokens[f"u{i}"]), max_sessions=2) for i in range(args.users)],
        operator_token_sha256=digest(tokens["operator"]), admission_capacity=8, max_active_per_user=1,
        max_queue_per_user=8, max_snapshots_per_user=2, max_open_transactions_per_user=1, queue_timeout_seconds=30)
    policy = MultiUserPolicy(value)
    path = args.output / "users.json"
    path.write_text(json.dumps(value, indent=2) + "\n")
    path.chmod(0o600)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    formatting, _ = load_chat_format(args.checkpoint, tokenizer=tokenizer, chat_template_kwargs={"enable_thinking": False})
    launch_args = SimpleNamespace(**vars(args), gpu="0", state_provider_mode="native", max_running_requests=16,
        max_prefill_tokens=2048, prefill_max_requests=1, context_length=4096, mem_fraction_static=.7,
        hbm_bytes=16 << 20, host_bytes=512 << 20, matrix_max_tokens=72, enable_gdn_state_provider=True,
        gdn_state_provider_audit=False, gdn_state_offload=True, gdn_offload_hbm_bytes=32 << 20,
        gdn_offload_host_bytes=512 << 20, numerics="strict", startup_timeout=240)
    original = subprocess.Popen
    graph = args.native_mode == "hicache_graphs"

    def popen(command, *a, **kw):
        if command[1:3] == ["-m", "memt_sglang.launch"]:
            command = [*command, "--gdn-state-auto-capacity", "--gdn-offload-transfer-mode", "stream_ordered",
                "--enable-hierarchical-cache", "--enable-gdn-state-hicache", "--mamba-radix-cache-strategy", "no_buffer",
                "--page-size", "1", "--hicache-size", "1", "--hicache-mem-layout", "page_first", "--hicache-io-backend", "kernel",
                "--gdn-hicache-host-bytes", str(512 << 20)]
            if not args.legacy_control:
                command += ["--multi-user-config", str(path.resolve())]
            env = dict(kw["env"], MEMT_EXPERIMENT_NATIVE_HICACHE="1",
                MEMT_EXPERIMENT_PREFILL_GRAPH="1" if graph else "0", MEMT_EXPERIMENT_DECODE_GRAPH="1" if graph else "0")
            if graph:
                env["MEMT_EXPERIMENT_NATIVE_STREAM_GRAPH"] = "1"
                command += ["--enable-gdn-hicache-graph", "--cuda-graph-config", json.dumps({
                    "prefill": {"backend": "breakable", "bs": [1, 2, 4, 8, 16, 32, 64]},
                    "decode": {"backend": "breakable", "bs": [1, 4, 8]}})]
            kw["env"] = env
        return original(command, *a, **kw)

    preflight = gpu_query("compute-apps", ["pid", "process_name", "used_memory"])
    finished, gpu_samples = threading.Event(), []

    def monitor_gpu():
        while not finished.is_set():
            gpu_samples.append(dict(time=time.time(), processes=gpu_query("compute-apps", ["pid", "process_name", "used_memory"]),
                gpu=gpu_query("gpu", ["memory.used", "utilization.gpu"])))
            finished.wait(1)

    thread = threading.Thread(target=monitor_gpu)
    thread.start()
    process = None
    try:
        with tempfile.TemporaryDirectory(prefix="memt-users-") as temp, (args.output / "server.log").open("w") as log:
            subprocess.Popen = popen
            try:
                process, command = e5_http.launch(launch_args, "4M", Path(temp), log)
            finally:
                subprocess.Popen = original
            (args.output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            experiment = Experiment(args, Path(temp), formatting, tokens, policy)
            experiment.run()
    finally:
        if process is not None:
            e5_http.stop(process)
        finished.set()
        thread.join()
        after = capture_sources(source, args.sglang_python_path)
        (args.output / "sources-after.json").write_text(json.dumps(after, indent=2) + "\n")
        foreign = [p for sample in gpu_samples for p in sample["processes"] if not owned(int(p["pid"]), os.getpid())]
        (args.output / "gpu-monitor.json").write_text(json.dumps(dict(samples=gpu_samples, preflight=preflight,
            foreign_compute_processes=foreign, all_sources_unchanged=before == after,
            performance_valid=not preflight and not foreign, functional_only=True), indent=2) + "\n")
        assert before == after
    print("Completed multi-user validation", args.native_mode, "legacy" if args.legacy_control else "authenticated")


if __name__ == "__main__":
    main()
