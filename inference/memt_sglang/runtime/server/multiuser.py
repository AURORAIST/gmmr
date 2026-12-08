"""Opt-in HTTP principals and bounded multi-user policy; no model imports."""

import hashlib
import hmac
import json
import math
import re
import secrets
from collections import Counter
from copy import copy
from dataclasses import dataclass
from pathlib import Path

from memt_sglang.protocol import CapacityError
from memt_sglang.runtime.config import MAX_SNAPSHOT_NAME_LENGTH


@dataclass(frozen=True)
class Principal:
    user_id: str
    max_sessions: int
    operator: bool = False
    internal: bool = False


class MultiUserPolicy:
    def __init__(self, value):
        if not isinstance(value, dict) or set(value) - {
            "users", "operator_token_sha256", "admission_capacity",
            "max_active_per_user", "max_queue_per_user", "queue_timeout_seconds",
            "max_snapshots_per_user",
            "max_open_transactions_per_user",
            "max_request_bytes",
        }:
            raise ValueError("Invalid multi-user policy fields")
        rows = value.get("users")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 1024:
            raise ValueError("Multi-user policy requires 1..1024 users")
        self.users, self._tokens = {}, {}
        self.operator = Principal("_operator", 0, operator=True)
        self.warmup = Principal("_warmup", 0, internal=True)
        self._warmup_digest = None
        self.http_inflight = Counter()
        self._add_token(value.get("operator_token_sha256"), self.operator)
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"id", "token_sha256", "max_sessions"}:
                raise ValueError("Each user requires id, token_sha256 and max_sessions")
            name, limit = row["id"], row["max_sessions"]
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name):
                raise ValueError("Invalid multi-user identity")
            if name in self.users or name in {self.operator.user_id, self.warmup.user_id}:
                raise ValueError("Duplicate or reserved multi-user identity")
            if type(limit) is not int or limit < 1:
                raise ValueError("User session limit must be a positive integer")
            principal = Principal(name, limit)
            self._add_token(row["token_sha256"], principal)
            self.users[name] = principal
        for name, default in [("admission_capacity", 8), ("max_active_per_user", 2), ("max_queue_per_user", 64), ("max_snapshots_per_user", 16), ("max_open_transactions_per_user", 1)]:
            number = value.get(name, default)
            if type(number) is not int or not 1 <= number <= 4096:
                raise ValueError("Multi-user admission limits must be in 1..4096")
            setattr(self, name, number)
        if self.max_active_per_user > self.admission_capacity:
            raise ValueError("Per-user active limit exceeds global admission capacity")
        self.max_request_bytes = value.get("max_request_bytes", 1 << 20)
        if type(self.max_request_bytes) is not int or not 512 <= self.max_request_bytes <= 16 << 20:
            raise ValueError("User request body limit must be in 512 bytes..16MiB")
        self.queue_timeout_seconds = value.get("queue_timeout_seconds", 30.0)
        if (type(self.queue_timeout_seconds) not in (int, float)
                or not math.isfinite(self.queue_timeout_seconds)
                or self.queue_timeout_seconds <= 0):
            raise ValueError("Multi-user queue timeout must be finite and positive")

    def _add_token(self, digest, principal):
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Credentials require SHA256 digests, never plaintext tokens")
        if digest in self._tokens:
            raise ValueError("Multi-user credentials must be unique")
        self._tokens[digest] = principal

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        if len(raw) > 1 << 20:
            raise ValueError("Multi-user policy exceeds 1MiB")

        def object_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate multi-user policy field")
                result[key] = value
            return result

        return cls(json.loads(raw, object_pairs_hook=object_pairs))

    def validate_deployment(self, config, *, dp_size=1, server_args=None):
        if dp_size != 1:
            raise ValueError("Multi-user HTTP ownership currently requires one DP frontend")
        if config.tenants or config.tenant_sessions:
            raise ValueError("Authenticated user policy cannot use static tenant-session bindings")
        if sum(p.max_sessions for p in self.users.values()) > config.max_sessions_per_rank:
            raise ValueError("User session reservations exceed global session capacity")
        if self.max_open_transactions_per_user > config.max_inflight_commits_per_rank:
            raise ValueError("Per-user transaction limit exceeds global transaction capacity")
        if server_args is not None:
            if getattr(server_args, "api_key", None) or getattr(server_args, "admin_api_key", None):
                raise ValueError("Use multi-user credentials without native shared API keys")
            if getattr(server_args, "tokenizer_worker_num", 1) != 1:
                raise ValueError("Multi-user ownership requires one tokenizer worker")
            limit = server_args.max_running_requests
            if limit is not None and self.admission_capacity > limit:
                raise ValueError("User admission capacity exceeds native request capacity")

    def authenticate(self, headers):
        values = [v for k, v in headers if k.lower() == b"authorization"]
        if len(values) != 1:
            return None
        try:
            scheme, token = values[0].decode("ascii").split(" ", 1)
        except (ValueError, UnicodeDecodeError):
            return None
        if scheme.lower() != "bearer" or not token or len(token) > 512 or token.strip() != token:
            return None
        digest = hashlib.sha256(token.encode()).hexdigest()
        if self._warmup_digest is not None and hmac.compare_digest(self._warmup_digest, digest):
            return self.warmup
        # Config size is bounded; never compare bearer plaintext or log it.
        return next((p for key, p in self._tokens.items() if hmac.compare_digest(key, digest)), None)

    def run_native_warmup(self, callback, server_args):
        """Native callback uses a short-lived credential on a copy of its args."""
        if self._warmup_digest is not None:
            raise RuntimeError("Internal warmup is already running")
        token = secrets.token_urlsafe(32)
        args = copy(server_args)
        args.api_key = token
        self._warmup_digest = hashlib.sha256(token.encode()).hexdigest()
        try:
            return callback(args)
        finally:
            self._warmup_digest = None

    def require_user(self, principal):
        if not isinstance(principal, Principal) or self.users.get(principal.user_id) is not principal:
            raise PermissionError("An authenticated memory user is required")
        return principal

    @staticmethod
    def snapshot_prefix(owner):
        return "user-" + hashlib.sha256(owner.encode()).hexdigest() + "-"

    @staticmethod
    def snapshot_name(owner, logical):
        if (not isinstance(logical, str) or logical.startswith(".")
                or not re.fullmatch(rf"[A-Za-z0-9_.-]{{1,{MAX_SNAPSHOT_NAME_LENGTH}}}\.safetensors", logical)):
            raise ValueError("Snapshot requires a simple .safetensors name")
        return MultiUserPolicy.snapshot_prefix(owner) + hashlib.sha256(logical.encode()).hexdigest()[:48] + ".safetensors"

    def check_snapshot_capacity(self, owner, logical, directory):
        name = self.snapshot_name(owner, logical)
        if not directory:
            raise ValueError("Snapshot directory is not configured")
        root = Path(directory).resolve()
        if not (root / name).exists() and sum(1 for _ in root.glob(self.snapshot_prefix(owner) + "*.safetensors")) >= self.max_snapshots_per_user:
            raise CapacityError("User snapshot reservation exhausted")


class MultiUserAuthMiddleware:
    """Authenticate all routes before reading request bodies or native dispatch."""

    USER_ROUTES = {("GET", "/memt/capabilities"), ("POST", "/memt/control"), ("POST", "/generate")}
    OPERATOR_ROUTES = {("GET", p) for p in [
        "/memt/capabilities", "/memt/identity", "/memt/metrics",
        "/memt/http_diagnostics", "/memt/multi_user", "/server_info",
    ]}
    WARMUP_ROUTES = {("GET", "/model_info"), ("POST", "/generate")}

    def __init__(self, app, *, policy):
        self.app, self.policy = app, policy

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1008})
            return
        route = (scope.get("method"), scope.get("path", "").rstrip("/"))
        # Existing readiness probes do not create requests or expose identities.
        if route == ("GET", "/health"):
            return await self.app(scope, receive, send)
        principal = self.policy.authenticate(scope.get("headers", []))
        if principal is None:
            return await self._deny(send, 401)
        routes = self.WARMUP_ROUTES if principal.internal else self.OPERATOR_ROUTES if principal.operator else self.USER_ROUTES
        if route not in routes:
            return await self._deny(send, 403)
        scope = {**scope, "memt.principal": principal, "memt.internal_warmup": principal.internal}
        charged = not (principal.operator or principal.internal)
        if charged:
            if self.policy.http_inflight[principal.user_id] >= self.policy.max_queue_per_user + self.policy.max_active_per_user:
                return await self._deny(send, 429)
            self.policy.http_inflight[principal.user_id] += 1
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.policy.max_request_bytes:
                    raise RequestBodyLimit()
            return message

        try:
            await self.app(scope, bounded_receive, send)
        except RequestBodyLimit:
            await self._deny(send, 413)
        finally:
            if charged:
                self.policy.http_inflight[principal.user_id] -= 1
                if not self.policy.http_inflight[principal.user_id]:
                    del self.policy.http_inflight[principal.user_id]

    @staticmethod
    async def _deny(send, status):
        messages = {401: "Authentication required", 403: "Access denied", 413: "User request body limit exceeded", 429: "User HTTP queue is full"}
        body = json.dumps({"error": {"type": "access_denied", "message": messages[status]}}).encode()
        await send(dict(type="http.response.start", status=status,
            headers=[(b"content-type", b"application/json"), (b"cache-control", b"no-store"), (b"www-authenticate", b"Bearer")]))
        await send(dict(type="http.response.body", body=body))


class RequestBodyLimit(Exception):
    pass
