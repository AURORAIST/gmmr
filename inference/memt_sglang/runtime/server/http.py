# 安装 MemT 的身份与能力查询接口，并为会话控制和生成请求接入 HTTP 中间件。

"""Install explicit session control and native /generate admission."""

import copy

from fastapi.responses import PlainTextResponse

from memt_sglang.runtime.metrics import render_prometheus
from memt_sglang.runtime.server.admission import MemoryRequestMiddleware
from memt_sglang.runtime.server.multiuser import MultiUserAuthMiddleware
from memt_sglang.runtime.server.service import SessionService


def install_http(http_server, identity, *, dp_size, multi_user=None):
    snapshot = copy.deepcopy(identity)
    service = SessionService(
        lambda: http_server.get_global_state().tokenizer_manager.memt_control,
        snapshot,
        dp_size=dp_size,
        multi_user=multi_user,
        native_stream_incremental=lambda: bool(
            http_server.get_global_state().tokenizer_manager.incremental_streaming_output
        ),
    )

    async def get_identity():
        return copy.deepcopy(snapshot)

    async def capabilities():
        manager = http_server.get_global_state().tokenizer_manager
        return {
            **service.capabilities(),
            "query_stream": True,
            "stream_format": "cumulative",
            "native_stream_format": "incremental"
            if manager.incremental_streaming_output
            else "cumulative",
            "kv_retention": bool(manager.server_args.enable_streaming_session),
        }

    async def metrics():
        snapshots = await service.metrics()
        return PlainTextResponse(
            "".join(
                render_prometheus(snapshot, rank=rank)
                for rank, snapshot in enumerate(snapshots)
            )
        )

    async def http_diagnostics():
        # Frontend-only counters remain readable if the worker/control channel
        # is unavailable. No request IDs, text, tokens or leases are exposed.
        return service.http_metrics.snapshot(
            gauges={
                "http_cleanup_pending": len(service.http_cleanup_tasks),
                "http_busy_sessions": sum(
                    state.busy for state in service.sessions.values()
                ),
                "http_uncertain_sessions": sum(
                    state.uncertain for state in service.sessions.values()
                ),
            }
        )

    async def multi_user_diagnostics():
        return {
            "enabled": multi_user is not None,
            "http_inflight_by_user": dict(multi_user.http_inflight) if multi_user is not None else {},
            "admission": service.fairness.snapshot() if service.fairness else None,
            "users": {
                name: {"max_sessions": principal.max_sessions,
                    "open_transactions": sum(s.transaction_reserved and s.owner == name for s in service.sessions.values()),
                    "sessions": sum(s.owner == name for s in service.sessions.values())}
                for name, principal in multi_user.users.items()
            } if multi_user is not None else {},
        }

    http_server.app.add_api_route("/memt/identity", get_identity, methods=["GET"])
    http_server.app.add_api_route("/memt/capabilities", capabilities, methods=["GET"])
    http_server.app.add_api_route("/memt/metrics", metrics, methods=["GET"])
    http_server.app.add_api_route(
        "/memt/http_diagnostics", http_diagnostics, methods=["GET"]
    )
    http_server.app.add_middleware(MemoryRequestMiddleware, service=service)
    if multi_user is not None:
        http_server.app.add_api_route("/memt/multi_user", multi_user_diagnostics, methods=["GET"])
        http_server.app.add_middleware(MultiUserAuthMiddleware, policy=multi_user)
    return service
