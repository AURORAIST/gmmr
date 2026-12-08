# 推理服务启动入口。
# 读取 checkpoint 配置、整理启动参数并安装 SGLang 集成，支持只检查配置的 dry-run。

"""Launch the pinned HTTP server with explicit graph opt-ins; dry-run is CPU-only."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from memt_sglang import SGLANG_REFERENCE_COMMIT, SGLANG_VERSION, require_sglang
from memt_sglang._vendor.fla import __version__ as FLA_VERSION
from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.features import (
    enabled,
    execution_identity,
    overlap_phases,
    sync_graph_config,
)
from memt_sglang.runtime.state.geometry import (
    StateGeometry,
    head_pages,
    state_bytes_per_session,
)
from memt_sglang.validation import (
    validate_model_config,
    validate_runtime_config,
    validate_server_args,
)

_DP_FLAGS = ("--dp-size", "--data-parallel-size")


def _requested_dp_size(argv):
    """Read the DP size from argv before native parsing.

    FlashPrefillIntent must exist before SGLang resolves arguments, but the
    replay consensus gathers one vote per DP rank, so the intent needs the real
    size. Only the canonical flag and its documented alias are parsed here;
    resolve_flash_prefill() cross-checks the result against args.dp_size, which
    is what native actually resolved (including abbreviations and config
    merging). Returns None when the flag is absent.
    """
    found = None
    for index, value in enumerate(argv):
        flag, separator, inline = value.partition("=")
        if flag not in _DP_FLAGS:
            continue
        if separator:
            raw = inline
        elif index + 1 < len(argv):
            raw = argv[index + 1]
        else:
            raise ValueError(f"{flag} requires a value")
        try:
            parsed = int(raw)
        except ValueError:
            raise ValueError(f"{flag} must be an integer, got {raw!r}") from None
        if found is not None and found != parsed:
            raise ValueError(f"Conflicting DP size flags: {found} and {parsed}")
        found = parsed
    return found


def _flash_prefill_config(rest, graph):
    """Normalize an explicit Flash request before native resolution can change it."""
    from memt_sglang.runtime.execution.flash_prefill import (
        FlashPrefillIntent,
        explicit_capture_config,
    )

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--cuda-graph-config")
    if sum(v.split("=", 1)[0] == "--cuda-graph-config" for v in rest) > 1:
        raise ValueError("Duplicate Flash cuda-graph-config")
    parsed, remaining = parser.parse_known_args(rest)
    override = json.loads(parsed.cuda_graph_config) if parsed.cuda_graph_config else {}
    if not isinstance(override, dict):
        raise ValueError("Flash cuda-graph-config must be an object")
    graph = {**graph, **override}
    phase = graph["prefill"]
    if not isinstance(phase, dict):
        raise ValueError("Flash prefill config must be an object")
    backend = phase.get("backend", "disabled")
    tokens = phase.get("bs", [512, 1024]) if backend == "breakable" else []
    if not isinstance(tokens, list):
        raise ValueError("Flash prefill bs must be a list")
    dp_size = _requested_dp_size(rest)
    if dp_size is None:
        if backend == "breakable":
            raise ValueError(
                "Flash prefill graph requires an explicit --dp-size (attention TP1)"
            )
        dp_size = 1
    intent = FlashPrefillIntent(backend, tuple(tokens), dp_size)
    if backend == "breakable":
        bounded = explicit_capture_config(intent)
        if "max_bs" in phase and phase["max_bs"] != bounded["max_bs"]:
            raise ValueError("Flash prefill max_bs must match requested bs")
        graph = {**graph, "prefill": {**phase, **bounded}}
    return remaining, graph, intent


def _unobserved_flash_actual():
    return {
        "status": "not_observed",
        "backend": None,
        "evidence": "worker capture events; replay_counters(runner); optional replay_observer",
    }


def prepare(argv):
    # A graph request selects its reader and reference geometry by default.
    # Explicit incompatible choices are preserved so validation can explain them.
    if enabled("MEMORY_DECODE_GRAPH"):
        for name in ("SLOT_READ", "PADDED_DECODE_QUERY", "C4_STABLE_TOPK"):
            os.environ.setdefault("MEMT_EXPERIMENT_" + name, "1")
        os.environ.setdefault("SGLANG_DSV4_PIN_DECODE_INTERMEDIATES", "1")
    for feature in (
        "METADATA_CACHE",
        "SLOT_READ",
        "PREFILL_GRAPH",
        "DECODE_GRAPH",
        "QUERY_CHUNKS",
        "NANO_COMPILE",
        "COMMIT_PLAN_CACHE",
        "MEMORY_DECODE_GRAPH",
        "PADDED_DECODE_QUERY",
        "REQUIRE_NATIVE_KV_CAPACITY",
        "C4_STABLE_TOPK",
    ):
        enabled(feature)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-path", required=True)
    for name in (
        "max-sessions-per-rank",
        "max-inflight-commits-per-rank",
        "min-kv-tokens",
        "gpu-state-slots",
        "host-state-capacity",
        "host-state-max-bytes",
        "host-state-reserve-bytes",
        "matrix-hbm-bytes",
        "matrix-host-bytes",
        "matrix-window-bytes",
        "matrix-buffers",
        "matrix-max-tokens",
    ):
        parser.add_argument("--" + name, type=int)
    # SSD-backed host tier: inactive states spill to this directory's file.
    parser.add_argument("--host-state-backing", type=str)
    parser.add_argument(
        "--state-layout",
        choices=("contiguous", "paged"),
        help="physical page backing only; both choices use matrix execution (default: paged)",
    )
    parser.add_argument("--json-model-override-args", default="{}")
    parser.add_argument("--multi-user-config", default=os.environ.get("MEMT_MULTI_USER_CONFIG"),
                        help="Operator-owned JSON policy with per-user credential digests and bounded admission")
    parser.add_argument("--config", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--state-provider-mode", choices=("auto", "native", "legacy"), default="auto"
    )
    parser.add_argument("--enable-gdn-state-provider", action="store_true")
    parser.add_argument("--gdn-state-provider-audit", action="store_true")
    parser.add_argument("--gdn-state-offload", action="store_true")
    parser.add_argument("--gdn-state-auto-capacity", action="store_true")
    parser.add_argument("--enable-gdn-hicache-graph", action="store_true")
    parser.add_argument("--gdn-offload-transfer-mode", choices=["synchronous", "stream_ordered"], default="synchronous")
    parser.add_argument("--gdn-offload-hbm-bytes", type=int, default=32 << 20)
    parser.add_argument("--gdn-offload-host-bytes", type=int, default=512 << 20)
    parser.add_argument(
        "--control-timeout-seconds",
        type=float,
        help="Tokenizer/worker control timeout (default 180 seconds)",
    )
    parser.add_argument(
        "--deterministic-communication",
        action="store_true",
        help="Use NCCL Tree AllReduce, disable custom/fused collectives; not batch-invariant inference",
    )
    parser.add_argument(
        "--state-directory", help="Server-owned memory snapshot directory"
    )
    parser.add_argument(
        "--decision-log-directory",
        help="Directory holding each attention TP group's decision journal",
    )
    options, rest = parser.parse_known_args(argv)
    from memt_sglang.runtime.config import control_timeout_seconds

    if options.control_timeout_seconds is not None:
        os.environ["MEMT_CONTROL_TIMEOUT_SECONDS"] = str(
            options.control_timeout_seconds
        )
    timeout = control_timeout_seconds()
    path = Path(options.model_path).expanduser().resolve()
    raw = (path / "config.json").read_bytes()
    config = json.loads(raw)
    model, memory_config = validate_model_config(config)
    from memt_sglang.models.common.capabilities import capabilities_for

    profile = capabilities_for(model)
    capacity_overrides = {
        key: getattr(options, key)
        for key in (
            "max_sessions_per_rank",
            "max_inflight_commits_per_rank",
            "min_kv_tokens",
            "gpu_state_slots",
            "host_state_capacity",
            "host_state_max_bytes",
            "host_state_reserve_bytes",
            "host_state_backing",
            "state_layout",
            "matrix_hbm_bytes",
            "matrix_host_bytes",
            "matrix_window_bytes",
            "matrix_buffers",
            "matrix_max_tokens",
            "decision_log_directory",
        )
    }
    runtime = validate_runtime_config(
        config, json.loads(options.json_model_override_args), capacity_overrides
    )
    options.multi_user_policy = None
    if options.multi_user_config:
        from memt_sglang.runtime.server.multiuser import MultiUserPolicy

        options.multi_user_policy = MultiUserPolicy.load(options.multi_user_config)
        options.multi_user_policy.validate_deployment(RuntimeConfig(**runtime))
        if any(v.split("=", 1)[0] in {"--api-key", "--admin-api-key"} for v in rest):
            raise ValueError("Use multi-user credentials without native shared API keys")
    if runtime["matrix_hbm_bytes"] and not runtime["matrix_window_bytes"]:
        from memt_sglang.runtime.state.geometry import streaming_window_bytes

        runtime["matrix_window_bytes"], _ = streaming_window_bytes(
            memory_config.state_shapes,
            runtime["matrix_hbm_bytes"],
            runtime["matrix_buffers"],
        )
    if runtime["matrix_hbm_bytes"]:
        from memt_sglang.models.common.workspace import memt_workspace_requirements
        from memt_sglang.runtime.matrix.workspace import plan_streaming_workspace

        workspace = plan_streaming_workspace(
            memt_workspace_requirements(
                memory_config.state_shapes, runtime["matrix_window_bytes"]
            ),
            runtime["matrix_hbm_bytes"],
            runtime["matrix_window_bytes"],
            runtime["matrix_buffers"],
            runtime["matrix_max_tokens"],
        )
        if (
            options.matrix_max_tokens is not None
            and options.matrix_max_tokens > workspace.max_tokens
        ):
            raise ValueError(
                f"--matrix-max-tokens={options.matrix_max_tokens} exceeds the "
                f"{workspace.max_tokens}-token workspace admitted by --matrix-hbm-bytes; "
                "raise the HBM budget or lower the token limit"
            )
        runtime["matrix_max_tokens"] = workspace.max_tokens
    if runtime["host_state_capacity"]:
        from memt_sglang.runtime.state.host_budget import (
            HostPoolConfig,
            preflight_host_pool,
        )

        preflight_host_pool(
            StateGeometry(memory_config.state_shapes),
            HostPoolConfig(
                runtime["host_state_capacity"],
                runtime["host_state_max_bytes"],
                runtime["host_state_reserve_bytes"],
                backing_path=runtime["host_state_backing"] or None,
            ),
        )
    if runtime["host_state_capacity"] and not any(
        value.split("=", 1)[0] == "--max-running-requests" for value in rest
    ):
        from memt_sglang.runtime.residency.config import max_resident_requests

        rest.extend(
            [
                "--max-running-requests",
                str(max_resident_requests(RuntimeConfig(**runtime))),
            ]
        )
    graph = {
        phase: {
            "backend": "breakable" if enabled(phase.upper() + "_GRAPH") else "disabled"
        }
        for phase in ("prefill", "decode")
    }
    options.flash_prefill_intent = None
    if profile.flash_prefill:
        rest, graph, options.flash_prefill_intent = _flash_prefill_config(rest, graph)
    engine = [
        "--model-path",
        str(path),
        "--host",
        "127.0.0.1",
        "--chunked-prefill-size",
        "-1",
        *([] if enabled("NATIVE_HICACHE") else ["--disable-radix-cache"]),
        *([] if any(overlap_phases()) else ["--disable-overlap-schedule"]),
        "--cuda-graph-config",
        json.dumps(graph),
        "--json-model-override-args",
        json.dumps({"memt_runtime": runtime}),
        *rest,
    ]
    strict_requested = (
        os.environ.get("MEMT_NUMERICS") == "strict"
        or "--enable-deterministic-inference" in engine
        or (
            os.environ.get("MEMT_NUMERICS", "auto") == "auto"
            and profile.strict_numerics_by_default
        )
    )
    if strict_requested:
        if os.environ.get("MEMT_NUMERICS") == "fast":
            raise ValueError("fast conflicts with --enable-deterministic-inference")
        if "--enable-deterministic-inference" not in engine:
            engine.append("--enable-deterministic-inference")
        if profile.requires_c4_stable_topk:
            # The DSV4 switches are only read by the patched dependency; stock
            # 0.5.16 ignores them and rejects its own dsv4 attention backend
            # under deterministic inference, so this tier ships with the patch.
            os.environ.setdefault("MEMT_EXPERIMENT_C4_STABLE_TOPK", "1")
            for name, value in (
                ("DETERMINISTIC_PROFILE", "1"),
                ("MHC_FIXED_SPLITS", "64"),
                ("ISOLATE_PREFILL_DECODE", "1"),
                ("MOE_COMBINE_FP32", "1"),
            ):
                os.environ.setdefault("SGLANG_DSV4_" + name, value)
    if profile.enable_dp_attention:
        engine.append("--enable-dp-attention")
    if profile.launch_mamba_ssm_dtype and not any(
        value == "--mamba-ssm-dtype" or value.startswith("--mamba-ssm-dtype=")
        for value in rest
    ):
        engine.extend(["--mamba-ssm-dtype", profile.launch_mamba_ssm_dtype])
    if options.deterministic_communication:
        if "--disable-custom-all-reduce" not in engine:
            engine.append("--disable-custom-all-reduce")
        engine.append("--enforce-disable-flashinfer-allreduce-fusion")
    from memt_sglang.models.common.state_provider import native_state_api

    state_api = native_state_api(options.state_provider_mode)
    if options.enable_gdn_hicache_graph:
        if not options.gdn_state_offload or state_api is None or getattr(state_api, "STATE_PROVIDER_HICACHE_GRAPH_API_VERSION", None) != 1:
            raise RuntimeError("HiCache Graph requires bounded GDN offload and the updated native combination patch")
        engine.append("--enable-gdn-hicache-graph")
    if options.gdn_offload_transfer_mode != "synchronous" and not options.gdn_state_offload:
        raise ValueError("GDN stream-ordered transfers require --gdn-state-offload")
    if options.gdn_state_auto_capacity and not options.gdn_state_offload:
        raise ValueError("GDN auto capacity requires --gdn-state-offload")
    if options.gdn_state_offload:
        options.enable_gdn_state_provider = True
    if options.enable_gdn_state_provider or options.gdn_state_provider_audit:
        if (
            state_api is None
            or getattr(state_api, "STATE_POOL_BINDING_API_VERSION", None) != 1
        ):
            raise RuntimeError(
                "GDN state integration requires the updated native state-provider patch"
            )
        if options.enable_gdn_state_provider:
            engine.append("--enable-gdn-state-provider")
        if options.gdn_state_provider_audit:
            engine.append("--gdn-state-provider-audit")
        if options.gdn_state_offload:
            from importlib import import_module

            gdn_api = import_module("sglang.srt.model_executor.gdn_state_provider")
            if getattr(gdn_api, "GDN_OFFLOAD_API_VERSION", None) != 1:
                raise RuntimeError(
                    "GDN offload requires the updated native offload patch"
                )
            if options.gdn_offload_transfer_mode != "synchronous":
                transfer_api = import_module("sglang.srt.model_executor.gdn_offload")
                if getattr(transfer_api, "GDN_STREAM_ORDERED_API_VERSION", None) != 1:
                    raise RuntimeError("GDN stream-ordered transfers require the updated native patch")
                engine.extend(["--gdn-offload-transfer-mode", options.gdn_offload_transfer_mode])
            if options.gdn_state_auto_capacity:
                capacity_api = import_module("sglang.srt.model_executor.gdn_offload")
                if getattr(capacity_api, "GDN_AUTO_CAPACITY_API_VERSION", None) != 1:
                    raise RuntimeError("GDN auto capacity requires the updated native capacity patch")
                engine.append("--gdn-state-auto-capacity")
            engine.extend(
                [
                    "--gdn-state-offload",
                    "--gdn-offload-hbm-bytes",
                    str(options.gdn_offload_hbm_bytes),
                    "--gdn-offload-host-bytes",
                    str(options.gdn_offload_host_bytes),
                ]
            )
    identity = {
        "schema_version": 1,
        "control_timeout_seconds": timeout,
        "model": model,
        "chunk_tokens": memory_config.chunk_tokens,
        "sglang_version": SGLANG_VERSION,
        "sglang_reference_commit": SGLANG_REFERENCE_COMMIT,
        "state_provider": {
            "mode": "native" if state_api is not None else "legacy",
            "api_version": 1 if state_api is not None else None,
            "implementation_sha256": hashlib.sha256(
                Path(state_api.__file__).read_bytes()
            ).hexdigest()
            if state_api is not None
            else None,
        },
        "gdn_state_provider": {
            "enabled": options.enable_gdn_state_provider,
            "audit": options.gdn_state_provider_audit,
            "implementation_sha256": hashlib.sha256(
                (Path(state_api.__file__).parent / "gdn_state_provider.py").read_bytes()
            ).hexdigest()
            if options.enable_gdn_state_provider or options.gdn_state_provider_audit
            else None,
        },
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "gdn_offload": {
            "enabled": options.gdn_state_offload,
            "transfer_mode": options.gdn_offload_transfer_mode if options.gdn_state_offload else None,
            "hbm_budget_bytes": options.gdn_offload_hbm_bytes,
            "host_budget_bytes": options.gdn_offload_host_bytes,
            "implementation_sha256": hashlib.sha256(
                (Path(state_api.__file__).parent / "gdn_offload.py").read_bytes()
            ).hexdigest()
            if options.gdn_state_offload
            else None,
        },
        "model_revision": config.get("_commit_hash"),
        "memt_checkpoint_id": config.get("memt_checkpoint_id"),
        "memt_runtime": runtime,
        "state_capacity": {
            "state_layout": runtime["state_layout"],
            "mode": "host_gpu" if runtime["host_state_capacity"] else "gpu_only",
            "gpu_slots": runtime["gpu_state_slots"]
            or runtime["max_sessions_per_rank"]
            + runtime["max_inflight_commits_per_rank"],
            "gpu_bytes": (
                (
                    runtime["gpu_state_slots"]
                    or runtime["max_sessions_per_rank"]
                    + runtime["max_inflight_commits_per_rank"]
                )
                + runtime["max_inflight_commits_per_rank"]
            )
            * (
                (
                    state_bytes_per_session(memory_config.state_shapes)
                    if runtime["state_layout"] == "contiguous"
                    else head_pages(memory_config.state_shapes)[2]
                )
                + head_pages(memory_config.state_shapes)[0] * 8
            ),
            "cow_reserve_slots": runtime["max_inflight_commits_per_rank"],
            "host_slots": runtime["host_state_capacity"],
            "host_bytes": runtime["host_state_capacity"]
            * state_bytes_per_session(memory_config.state_shapes),
            "host_backing": runtime["host_state_backing"] or "dram",
        },
        "fla_version": FLA_VERSION,
        "mode": "opt-in"
        if any(
            enabled(n)
            for n in ("PREFILL_GRAPH", "DECODE_GRAPH", "SLOT_READ", "QUERY_CHUNKS")
        )
        or any(overlap_phases())
        else "eager",
    }
    if options.flash_prefill_intent is not None:
        intent = options.flash_prefill_intent
        identity["flash_prefill"] = {
            "requested_backend": intent.requested_backend,
            "requested_capture_tokens": list(intent.capture_tokens),
            "resolved_backend": None,
            "resolved_capture_tokens": None,
            "status": "not_resolved",
            "gpu_qualified": False,
            "actual": _unobserved_flash_actual(),
        }
    if options.deterministic_communication:
        identity["communication"] = {
            "NCCL_ALGO": "allreduce:tree",
            "disable_custom_all_reduce": True,
            "enforce_disable_flashinfer_allreduce_fusion": True,
            "moe_a2a_backend": "none",
            "whole_model_determinism": False,
        }
    if runtime["matrix_hbm_bytes"]:
        identity["streaming_workspace"] = asdict(workspace)
        from memt_sglang.runtime.matrix.page_table import metadata_budget_bytes

        identity["state_capacity"]["host_bytes"] = identity["state_capacity"][
            "gpu_bytes"
        ]
        identity["state_capacity"]["host_bytes"] += metadata_budget_bytes(
            (
                identity["state_capacity"]["gpu_slots"]
                + runtime["max_inflight_commits_per_rank"]
            )
            * head_pages(memory_config.state_shapes)[0]
        )
        identity["state_capacity"]["gpu_bytes"] = runtime["matrix_hbm_bytes"]
        identity["state_capacity"]["mode"] = "page_streaming"
        identity["state_capacity"]["pinned_staging_bytes"] = (
            2 * runtime["matrix_buffers"] * runtime["matrix_window_bytes"]
        )
    if options.multi_user_policy is not None:
        identity["multi_user"] = {
            "enabled": True, "users": len(options.multi_user_policy.users),
            "session_reservations": sum(p.max_sessions for p in options.multi_user_policy.users.values()),
            "admission_capacity": options.multi_user_policy.admission_capacity,
            "max_active_per_user": options.multi_user_policy.max_active_per_user,
        }
    return options, engine, identity


def redacted_argv(argv):
    result, hide_next = [], False
    for value in argv:
        flag, separator, _ = value.partition("=")
        secret = (
            any(part in flag.lower() for part in ("key", "token", "password", "secret"))
            and flag.startswith("--")
            and flag
            not in {"--min-kv-tokens", "--max-total-tokens", "--max-prefill-tokens"}
        )
        if hide_next:
            result.append("<redacted>")
        elif secret and separator:
            result.append(flag + "=<redacted>")
        else:
            result.append(value)
        hide_next = secret and not separator
    return result


def resolve_flash_prefill(options, args, identity):
    """Validate before publishing the explicit request to spawned workers."""
    from dataclasses import replace

    from memt_sglang.runtime.execution.flash_prefill import (
        prefill_identity,
        validate_capture_request,
    )

    os.environ.pop("MEMT_FLASH_PREFILL_REQUEST", None)
    intent = options.flash_prefill_intent
    if intent is None:
        return identity
    if intent.requested_backend == "breakable":
        # The pre-parse intent carries the DP size from argv; native is the
        # authority. A mismatch means an unparsed form (abbreviation, merged
        # config) reached SGLang, and the replay vote count would be wrong.
        if getattr(args, "dp_size", None) != intent.dp_size:
            raise ValueError(
                "Flash prefill DP size differs from the resolved argument: "
                f"requested {intent.dp_size}, resolved {getattr(args, 'dp_size', None)}"
            )
        intent = replace(intent, dp_size=args.dp_size)
    phase = args.cuda_graph_config.prefill
    receipt = prefill_identity(intent, phase)
    if phase.backend != "disabled":
        if intent.requested_backend != "breakable":
            raise ValueError(
                "Flash prefill resolved enabled without an explicit request"
            )
        receipt = validate_capture_request(args, intent)
        os.environ["MEMT_FLASH_PREFILL_REQUEST"] = json.dumps(
            {
                "requested_backend": intent.requested_backend,
                "capture_tokens": list(intent.capture_tokens),
                "dp_size": intent.dp_size,
            }
        )
    return {
        **identity,
        "flash_prefill": {
            **receipt,
            "resolved_dp_size": args.dp_size,
            "actual": _unobserved_flash_actual(),
        },
    }


def emit_flash_prefill_event(event):
    """Worker stdout evidence, separate from the parent's unresolved actual state."""
    print(
        json.dumps(
            {
                **event,
                "component": "memt_flash_prefill",
                "pid": os.getpid(),
                "gpu_qualified": False,
            }
        ),
        flush=True,
    )


def emit_graph_stats(event):
    """One line per phase per rank, printed when the worker process exits."""
    print(json.dumps({**event, "pid": os.getpid()}), flush=True)


def _worker_dp_rank():
    """Rank for the counter summary, resolved at exit; None leaves pid-only rows."""
    try:
        from sglang.srt.distributed.parallel_state import get_world_group

        return get_world_group().rank_in_group
    except Exception:
        return None


def bootstrap(*, worker=True, replay_observer=None):
    """Shared scheduler entry, including revision_launch's existing bootstrap().

    Parent, tokenizer and detokenizer explicitly pass worker=False. Scheduler
    wrappers must call this before constructing their native ModelRunner.
    An explicit replay_observer(event) may synchronize for diagnosis; default
    production replay has no extra device synchronization or per-batch logging.
    """
    require_sglang()
    model = os.environ["MEMT_SGLANG_MODEL"]
    from importlib import import_module

    from memt_sglang.models.common.capabilities import declared_capabilities

    profile = declared_capabilities(model)
    if profile is None:
        raise ValueError("Invalid MemT worker model")
    getattr(import_module(profile.hf_config_module), profile.register_function)()
    from memt_sglang.models.common.loader import install_model_loader

    install_model_loader()
    if worker:
        from memt_sglang.runtime.execution import graph_stats

        graph_stats.install_exit_summary(
            model=model,
            rank=_worker_dp_rank,
            emit=emit_graph_stats,
        )
    request = os.environ.get("MEMT_FLASH_PREFILL_REQUEST")
    if worker and profile.flash_prefill and request:
        from memt_sglang.runtime.execution.flash_prefill import (
            FlashPrefillIntent,
            install_native_worker,
        )

        payload = json.loads(request)
        intent = FlashPrefillIntent(
            payload["requested_backend"],
            tuple(payload["capture_tokens"]),
            payload["dp_size"],
        )
        install_native_worker(
            intent, emit=emit_flash_prefill_event, replay_observer=replay_observer
        )


def run_scheduler(*args, **kwargs):
    bootstrap(worker=True)
    from memt_sglang.runtime.server.hooks import install_scheduler_hooks

    install_scheduler_hooks()
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


def run_detokenizer(*args, **kwargs):
    bootstrap(worker=False)
    from sglang.srt.managers.detokenizer_manager import run_detokenizer_process

    return run_detokenizer_process(*args, **kwargs)


def init_tokenizer(*args, **kwargs):
    bootstrap(worker=False)
    from sglang.srt.entrypoints.http_server import init_tokenizer_manager

    result = init_tokenizer_manager(*args, **kwargs)
    from memt_sglang.runtime.server.hooks import install_tokenizer_control

    install_tokenizer_control(result[0])
    return result


MHC_PREWARM = "SGLANG_DSV4_MHC_PREWARM"


def resolve_mhc_prewarm(model, chunked_prefill_size):
    """Single decision point for the pinned MHC prewarm.

    Pinned 0.5.16 prewarm takes chunked_prefill_size as an allocation size, so
    it cannot run with -1 (our unchunked prefill): the unchanged native kernel
    is left to compile on its first real forward instead.

    With a positive chunk the native default applies, and an explicit user
    value is kept. This must be the only place that writes the variable --
    an unconditional write earlier in main() used to override both the native
    default and an explicit setting before this decision ran.
    """
    from memt_sglang.models.common.capabilities import declared_capabilities

    profile = declared_capabilities(model)
    if profile is None or not profile.flash_prefill or chunked_prefill_size != -1:
        return
    if os.environ.get(MHC_PREWARM, "").strip() not in ("", "1"):
        # The user already disabled it; leaving their value alone keeps the
        # startup identity honest about who made the decision.
        return
    os.environ[MHC_PREWARM] = "0"


def main(argv=None):
    options, engine, identity = prepare(sys.argv[1:] if argv is None else argv)
    if options.dry_run:
        print(
            json.dumps({"identity": identity, "argv": redacted_argv(engine)}, indent=2)
        )
        return
    require_sglang()
    if options.deterministic_communication:
        # This is the communication part of the pinned SGLang deterministic
        # policy. Do not enable/bypass its unsupported dsv4 attention guard.
        os.environ["NCCL_ALGO"] = "allreduce:tree"
    # Memory injection uses the native BF16 output projection.
    os.environ["SGLANG_OPT_FP8_WO_A_GEMM"] = "0"
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "memt_sglang.models.registry"
    os.environ["MEMT_SGLANG_MODEL"] = identity["model"]
    os.environ["MEMT_STATE_PROVIDER_MODE"] = options.state_provider_mode
    os.environ["MEMT_MODEL_IDENTITY"] = identity["config_sha256"]
    os.environ["MEMT_STATE_DIRECTORY"] = (
        str(Path(options.state_directory).resolve()) if options.state_directory else ""
    )
    if options.decision_log_directory:
        os.environ["MEMT_DECISION_LOG_DIRECTORY"] = str(
            Path(options.decision_log_directory).resolve()
        )
    bootstrap(worker=False)
    from sglang.srt.entrypoints import http_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    # The strict tier runs the dsv4 backend under deterministic inference, which
    # stock's allow-lists exclude. Register it through the dependency's own
    # extension point instead of editing the list in place: this runs before
    # prepare_server_args parses, which is where the check happens.
    if os.environ.get("SGLANG_DSV4_DETERMINISTIC_PROFILE", "").lower() in (
        "1",
        "true",
    ):
        from sglang.srt.server_args import (
            add_deterministic_attention_backend_choices,
            add_radix_supported_deterministic_attention_backend_choices,
        )

        add_deterministic_attention_backend_choices(["dsv4"])
        add_radix_supported_deterministic_attention_backend_choices(["dsv4"])

    from memt_sglang.runtime.server.http import install_http

    args = prepare_server_args(engine)
    if options.multi_user_policy is not None:
        options.multi_user_policy.validate_deployment(
            RuntimeConfig(**identity["memt_runtime"]), dp_size=args.dp_size, server_args=args
        )
    from memt_sglang.runtime.state.workspace import streaming_admission

    identity["streaming_admission"] = streaming_admission(
        args, RuntimeConfig(**identity["memt_runtime"])
    )
    resolve_mhc_prewarm(identity["model"], args.chunked_prefill_size)
    sync_graph_config(args)
    validate_server_args(
        args,
        identity["model"],
        chunk_tokens=identity["chunk_tokens"],
        model_path=Path(options.model_path).expanduser().resolve(),
        runtime=identity["memt_runtime"],
        config_file=options.config,
        deterministic_communication=options.deterministic_communication,
    )
    identity = resolve_flash_prefill(options, args, identity)
    from memt_sglang.runtime.features import validate_numerics_tier

    # Enforced before any worker starts: the tier decides whether the
    # deterministic switches are allowed to be set at all.
    identity["numerics_tier"] = validate_numerics_tier(args, model=identity["model"])
    identity["execution"] = execution_identity(args)
    identity["mode"] = (
        "breakable"
        if any(
            backend == "breakable"
            for backend in identity["execution"]["graph_backends"].values()
        )
        else "eager"
    )
    identity["dependencies"] = {
        name: metadata.version(name) for name in ("sglang", "torch", "transformers")
    }
    identity["max_prefill_tokens"] = args.max_prefill_tokens
    from transformers import AutoTokenizer

    from memt_sglang.models.common.snapshot_identity import snapshot_identity

    model_path = Path(options.model_path).expanduser().resolve()
    from memt_sglang.models.common.capabilities import declared_capabilities

    profile = declared_capabilities(identity["model"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        tokenizer_type=profile.tokenizer_type,
    )
    identity["snapshot_identity"] = snapshot_identity(
        json.loads((model_path / "config.json").read_text()), tokenizer
    )
    identity["memory_encoding"] = profile.snapshot_codec
    os.environ["MEMT_HF_SNAPSHOT_IDENTITY"] = identity["snapshot_identity"]
    os.environ["MEMT_MEMORY_ENCODING"] = identity["memory_encoding"]
    install_http(http_server, identity, dp_size=args.dp_size, multi_user=options.multi_user_policy)
    launch_options = {}
    if options.multi_user_policy is not None:
        from functools import partial

        launch_options["execute_warmup_func"] = partial(
            options.multi_user_policy.run_native_warmup, http_server._execute_server_warmup
        )
    try:
        # 0.5.16 Engine forwards the scheduler callback through its DP controller.
        http_server.launch_server(
            args,
            init_tokenizer_manager_func=init_tokenizer,
            run_scheduler_process_func=run_scheduler,
            run_detokenizer_process_func=run_detokenizer,
            **launch_options,
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
