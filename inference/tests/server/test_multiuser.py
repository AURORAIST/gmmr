"""Authenticated ownership must be enforced before leases or worker dispatch."""

import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request

from memt_sglang.protocol import CapacityError
from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.server.fairness import FairAdmission
from memt_sglang.runtime.server.http import install_http
from memt_sglang.runtime.server.multiuser import MultiUserPolicy, Principal
from memt_sglang.runtime.session.prefix_cache import cache_namespace
from memt_sglang.runtime.session.worker_sessions import WorkerSessions
from tests.fixtures.state_fixtures import pool


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def policy_value():
    return dict(users=[dict(id="a", token_sha256=digest("user-a-token"), max_sessions=2),
                       dict(id="b", token_sha256=digest("user-b-token"), max_sessions=1)],
                operator_token_sha256=digest("operator-token"), admission_capacity=2,
                max_active_per_user=1, max_queue_per_user=2)


@pytest.fixture
def policy():
    return MultiUserPolicy(policy_value())


@pytest.fixture
def frontend(policy, tmp_path, monkeypatch):
    monkeypatch.setenv("MEMT_STATE_DIRECTORY", str(tmp_path))
    worker = WorkerSessions(pool())
    calls = []

    class Channel:
        lose_begin_reply = False
        create_block = None

        async def call(self, rank, action, **args):
            calls.append((action, args))
            session = args.get("session")
            if action == "create":
                if self.create_block is not None and session.startswith("a"):
                    await self.create_block.wait()
                worker.create(session, source=args.get("source"), incarnation=args["incarnation"])
            elif action == "prepare":
                worker.prepare(args["request_id"], args.get("transaction"), receipt=args.get("receipt"))
            elif action == "fence":
                worker.fence(session, args.get("request_id"))
            elif action in {"begin", "abort", "publish"}:
                getattr(worker, action)(session, args["transaction"])
            elif action == "close":
                worker.reset(session, close=True)
                return {}
            elif action in {"export", "import"}:
                if action == "export":
                    (tmp_path / args["file"]).write_bytes(b"fixture")
                return {"file": args["file"], "has_memory": True}
            elif action != "status":
                raise AssertionError(action)
            if action == "begin" and self.lose_begin_reply:
                self.lose_begin_reply = False
                raise OSError("lost begin acknowledgement")
            return worker.status(session)

    app = FastAPI()

    @app.post("/generate")
    async def generate(request: Request):
        payload = await request.json()
        return dict(text="ok", output_ids=[1], meta_info=dict(id=payload["rid"], finish_reason={"type": "length"}))

    manager = SimpleNamespace(memt_control=Channel(), incremental_streaming_output=False)
    server = SimpleNamespace(app=app, get_global_state=lambda: SimpleNamespace(tokenizer_manager=manager))
    identity = dict(chunk_tokens=64, max_prefill_tokens=72,
        memt_runtime=dict(max_sessions_per_rank=3, max_inflight_commits_per_rank=2, min_kv_tokens=1))
    service = install_http(server, identity, dp_size=1, multi_user=policy)
    yield SimpleNamespace(app=app, service=service, calls=calls, worker=worker, channel=manager.memt_control)
    for session in list(worker.sessions):
        worker.reset(session, close=True)


def auth(user):
    token = "operator-token" if user == "operator" else "user-" + user + "-token"
    return {"Authorization": "Bearer " + token}


async def control(client, user, action, session, **extra):
    return await client.post("/memt/control", headers=auth(user), json=dict(action=action, session=session, **extra))


async def create(client, user, session):
    response = await control(client, user, "create", session)
    assert response.status_code == 200, response.text
    response = await control(client, user, "acquire", session)
    assert response.status_code == 200
    return response.json()["lease"]


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"},
    {"Authorization": "Basic user-a-token"}, {"Authorization": "Bearer user-a-token "}])
@pytest.mark.asyncio
async def test_authentication_precedes_worker_dispatch(frontend, headers):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        r = await c.post("/memt/control", headers=headers, json=dict(action="create", session="private"))
    assert r.status_code == 401 and not frontend.calls
    assert "wrong" not in r.text


@pytest.mark.parametrize("action", ["inspect", "acquire", "renew", "release", "cancel", "begin", "publish",
    "abort", "status", "reset", "close", "kv_reset", "export", "import", "memory_read", "recover"])
@pytest.mark.asyncio
async def test_foreign_lease_never_authorizes_any_control(frontend, action):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        stolen = await create(c, "a", "a-session")
        before = len(frontend.calls)
        denied = await control(c, "b", action, "a-session", lease=stolen)
        missing = await control(c, "b", action, "unknown", lease=stolen)
    assert denied.status_code == missing.status_code == 403
    assert denied.json() == missing.json() and len(frontend.calls) == before


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_foreign_query_is_rejected_with_a_valid_stolen_lease(frontend, stream):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        stolen = await create(c, "a", "a-session")
        before = len(frontend.calls)
        r = await c.post("/generate", headers=auth("b"), json=dict(rid="memt|a-session|query|attempt",
            input_ids=[1], memt_lease=stolen, stream=stream, sampling_params={"max_new_tokens": 1}))
    assert r.status_code == 403 and len(frontend.calls) == before


@pytest.mark.asyncio
async def test_clone_owner_quota_and_close_reuse(frontend):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        lease = await create(c, "a", "a0")
        r = await control(c, "b", "create", "stolen-clone", source="a0", source_lease=lease)
        assert r.status_code == 403
        r = await control(c, "a", "create", "a1", source="a0", source_lease=lease)
        assert r.status_code == 200
        assert frontend.service.sessions["a1"].owner == "a"
        r = await control(c, "a", "create", "a2")
        assert r.status_code == 429
        await create(c, "b", "b0")
        r = await control(c, "a", "close", "a0", lease=lease)
        assert r.status_code == 200
        r = await control(c, "a", "create", "a2")
        assert r.status_code == 200


@pytest.mark.asyncio
async def test_snapshot_filenames_and_namespaces_are_user_scoped(frontend, policy):
    physical = {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        for user in ["a", "b"]:
            lease = await create(c, user, user)
            result = await control(c, user, "export", user, lease=lease, file="same.safetensors", encoding="encoding")
            assert result.status_code == 200 and result.json()["file"] == "same.safetensors"
            physical[user] = frontend.calls[-1][1]["file"]
            await control(c, user, "import", user, lease=lease, file="same.safetensors", transaction="tx", encoding="encoding")
            assert frontend.calls[-1][1]["file"] == physical[user]
        assert physical["a"] != physical["b"]
        await control(c, "b", "import", "b", lease=frontend.service.sessions["b"].token,
            file=physical["a"], transaction="tx", encoding="encoding")
        assert frontend.calls[-1][1]["file"] != physical["a"]
    identity = {"origin": [1, 2], "memory_read": True}
    assert cache_namespace("epoch", 0, identity, owner="a") != cache_namespace("epoch", 0, identity, owner="b")
    assert cache_namespace("epoch", 0, identity, owner="a") == cache_namespace("epoch", 0, dict(identity), owner="a")
    with pytest.raises(ValueError):
        policy.snapshot_name("a", "../same.safetensors")


@pytest.mark.parametrize("user,method,path", [("a", "GET", "/server_info"), ("a", "GET", "/memt/identity"),
    ("a", "GET", "/memt/metrics"), ("a", "GET", "/memt/http_diagnostics"), ("a", "GET", "/memt/multi_user"),
    ("a", "GET", "/docs"), ("a", "POST", "/v1/chat/completions"), ("a", "PUT", "/memt/control"),
    ("operator", "POST", "/memt/control"), ("operator", "POST", "/generate")])
@pytest.mark.asyncio
async def test_route_and_method_bypasses_fail_closed(frontend, user, method, path):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        r = await c.request(method, path, headers=auth(user), json={})
    assert r.status_code == 403 and not frontend.calls


@pytest.mark.asyncio
async def test_plain_generation_and_forged_identity_do_not_bypass_admission(frontend):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        r = await c.post("/generate", headers=auth("a"), json=dict(input_ids=[1], sampling_params={"max_new_tokens": 1}))
        assert r.status_code == 403
        r = await control(c, "a", "create", "forged", user_id="b")
        assert r.status_code == 400 and not frontend.calls
        await create(c, "a", "owned")
        r = await c.get("/memt/multi_user", headers=auth("operator"))
        assert r.status_code == 200 and r.json()["users"]["a"]["sessions"] == 1
        assert "token" not in r.text and "owned" not in r.text


@pytest.mark.asyncio
async def test_active_caps_skip_busy_tenant_and_queued_cancellation_releases_all():
    gate = FairAdmission(capacity=2, max_active_per_tenant=1, max_per_tenant=1, timeout=.05)
    first = await gate.acquire("big")
    queued = asyncio.create_task(gate.acquire("big"))
    await asyncio.sleep(0)
    with pytest.raises(CapacityError):
        await gate.acquire("big")
    small = await gate.acquire("small")
    assert gate.active_counts == {"big": 1, "small": 1} and not queued.done()
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    gate.release(first)
    gate.release(small)
    assert not gate.active and not gate.active_counts and not gate.queues and not gate.active_tenants


@pytest.mark.asyncio
async def test_bounded_round_robin_gives_small_user_next_quantum():
    gate = FairAdmission(capacity=1, max_active_per_tenant=1)
    first = await gate.acquire("big")
    big = asyncio.create_task(gate.acquire("big"))
    small = asyncio.create_task(gate.acquire("small"))
    await asyncio.sleep(0)
    gate.release(first)
    granted = await small
    assert not big.done()
    gate.release(granted)
    gate.release(await big)
    assert gate.snapshot()["active"] == gate.snapshot()["queued"] == 0


@pytest.mark.parametrize("change", ["missing_operator", "duplicate_digest", "duplicate_user", "bad_limit",
    "nan_timeout", "infinite_timeout", "unknown_field", "plaintext", "too_many_active"])
def test_invalid_policies_rejected(change):
    value = policy_value()
    if change == "missing_operator":
        del value["operator_token_sha256"]
    elif change == "duplicate_digest":
        value["users"][1]["token_sha256"] = value["users"][0]["token_sha256"]
    elif change == "duplicate_user":
        value["users"][1]["id"] = "a"
    elif change == "bad_limit":
        value["users"][0]["max_sessions"] = True
    elif change in {"nan_timeout", "infinite_timeout"}:
        value["queue_timeout_seconds"] = float("nan" if change == "nan_timeout" else "inf")
    elif change == "unknown_field":
        value["fallback_default_user"] = "a"
    elif change == "plaintext":
        value["users"][0]["token_sha256"] = "user-a-token"
    else:
        value["max_active_per_user"] = 3
    with pytest.raises(ValueError):
        MultiUserPolicy(value)


def test_deployment_and_principal_validation(policy, tmp_path):
    with pytest.raises(ValueError, match="reservations"):
        policy.validate_deployment(RuntimeConfig(max_sessions_per_rank=2))
    with pytest.raises(ValueError, match="DP frontend"):
        policy.validate_deployment(RuntimeConfig(max_sessions_per_rank=3), dp_size=2)
    args = SimpleNamespace(api_key="shared", admin_api_key=None)
    with pytest.raises(ValueError, match="shared API keys"):
        policy.validate_deployment(RuntimeConfig(max_sessions_per_rank=3), server_args=args)
    with pytest.raises(PermissionError):
        policy.require_user(Principal("a", 2))
    with pytest.raises(PermissionError):
        policy.require_user(policy.operator)
    path = tmp_path / "policy.json"
    path.write_text('{"users":[],"users":[]}')
    with pytest.raises(ValueError, match="Duplicate"):
        MultiUserPolicy.load(path)
    assert policy.authenticate([(b"authorization", b"Bearer user-a-token"), (b"authorization", b"Bearer user-b-token")]) is None


def test_snapshot_quota_persists_from_disk_and_is_scoped_per_user(policy, tmp_path):
    policy.max_snapshots_per_user = 1
    (tmp_path / policy.snapshot_name("a", "one.safetensors")).write_bytes(b"data")
    policy.check_snapshot_capacity("a", "one.safetensors", tmp_path)
    with pytest.raises(CapacityError):
        policy.check_snapshot_capacity("a", "two.safetensors", tmp_path)
    policy.check_snapshot_capacity("b", "two.safetensors", tmp_path)
    assert len(Path(policy.snapshot_name("a", "one.safetensors")).stem) <= 120


@pytest.mark.parametrize("lost_reply", [False, True])
@pytest.mark.asyncio
async def test_transaction_quota_prevents_monopoly_and_keeps_unknown_results_charged(frontend, lost_reply):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        a0 = await create(c, "a", "a0")
        a1 = await create(c, "a", "a1")
        b0 = await create(c, "b", "b0")
        frontend.channel.lose_begin_reply = lost_reply
        r = await control(c, "a", "begin", "a0", lease=a0, transaction="tx0")
        assert r.status_code == (503 if lost_reply else 200)
        assert frontend.service.sessions["a0"].transaction_reserved
        r = await control(c, "a", "begin", "a1", lease=a1, transaction="tx1")
        assert r.status_code == 429
        r = await control(c, "b", "begin", "b0", lease=b0, transaction="txb")
        assert r.status_code == 200
        r = await control(c, "a", "recover", "a0", lease=a0)
        assert r.status_code == 200 and not frontend.service.sessions["a0"].transaction_reserved
        r = await control(c, "a", "begin", "a1", lease=a1, transaction="tx1")
        assert r.status_code == 200


@pytest.mark.parametrize("fail", [False, True])
def test_native_warmup_credential_is_private_revoked_and_never_mutates_args(policy, fail):
    original = SimpleNamespace(api_key=None)
    captured = []

    def callback(args):
        captured.append(args.api_key)
        assert policy.authenticate([(b"authorization", ("Bearer " + args.api_key).encode())]) is policy.warmup
        assert original.api_key is None
        if fail:
            raise OSError("startup failed")
        return True

    if fail:
        with pytest.raises(OSError):
            policy.run_native_warmup(callback, original)
    else:
        assert policy.run_native_warmup(callback, original)
    assert policy.authenticate([(b"authorization", ("Bearer " + captured[0]).encode())]) is None
    assert original.api_key is None


@pytest.mark.asyncio
async def test_internal_warmup_has_no_memory_control_privileges(frontend, policy):
    policy._warmup_digest = digest("warmup-only")
    headers = {"Authorization": "Bearer warmup-only"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        r = await c.post("/generate", headers=headers, json=dict(rid="plain", input_ids=[1]))
        assert r.status_code == 200
        for path in ["/memt/control", "/server_info"]:
            r = await c.post(path, headers=headers, json={})
            assert r.status_code == 403
        policy._warmup_digest = None
        r = await c.post("/generate", headers=headers, json=dict(rid="plain", input_ids=[1]))
        assert r.status_code == 401
    assert not frontend.calls


@pytest.mark.asyncio
async def test_ingress_body_and_user_http_queue_are_bounded(frontend, policy):
    policy.max_request_bytes = 512
    policy.max_queue_per_user = policy.max_active_per_user = 1
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        r = await control(c, "a", "create", "large", padding="x" * 600)
        assert r.status_code == 413 and not frontend.calls
        frontend.channel.create_block = asyncio.Event()
        a = asyncio.create_task(control(c, "a", "create", "a0"))
        b = asyncio.create_task(control(c, "a", "create", "a1"))
        async with asyncio.timeout(1):
            while policy.http_inflight["a"] != 2:
                await asyncio.sleep(0)
        r = await c.get("/memt/capabilities", headers=auth("a"))
        assert r.status_code == 429
        r = await control(c, "b", "create", "b0")
        assert r.status_code == 200
        frontend.channel.create_block.set()
        assert all(r.status_code == 200 for r in await asyncio.gather(a, b))
    assert not policy.http_inflight


@pytest.mark.parametrize("source", [[], {}, 5, "invalid/path"])
@pytest.mark.asyncio
async def test_malformed_clone_source_is_a_client_error_before_lookup(frontend, source):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=frontend.app), base_url="http://test") as c:
        r = await control(c, "a", "create", "target", source=source)
    assert r.status_code == 400 and not frontend.calls


def test_deferred_native_capacity_is_validated_by_native_planner(policy):
    args = SimpleNamespace(api_key=None, admin_api_key=None, tokenizer_worker_num=1, max_running_requests=None)
    policy.validate_deployment(RuntimeConfig(max_sessions_per_rank=3), server_args=args)
