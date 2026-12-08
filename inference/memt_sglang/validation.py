# 集中检查 checkpoint 格式、运行时容量和 SGLang 并行及缓存参数，为启动器筛掉不兼容的部署组合。

"""Model configuration validation and post-parse server startup policy."""

import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from memt_sglang.models.common.capabilities import (
    capabilities_for,
    declared_capabilities,
)
from memt_sglang.models.common.hf_config import memt_model
from memt_sglang.runtime.config import RuntimeConfig

# Integration reasons and extension requirements are documented in
# docs/INTEGRATION_CONSTRAINTS.md; these are implementation boundaries, not
# benchmark qualification lists.
REQUIRED_SERVER_VALUES = {
    "disable_radix_cache": True,
    "pp_size": 1,
    "attn_cp_size": 1,
    "dcp_size": 1,
    "tokenizer_worker_num": 1,
    "nnodes": 1,
    "quantization": None,
    "speculative_algorithm": None,
    "disaggregation_mode": "null",
    "grpc_port": None,
}
SUPPORTED_SERVER_VALUES = {
    "dtype": ("auto", "bfloat16"),
    "load_format": ("auto", "safetensors"),
    "model_config_parser": ("auto", "hf"),
    "model_impl": ("auto", "sglang"),
}
DISALLOWED_SERVER_FLAGS = (
    "trust_remote_code",
    "use_ray",
    "encoder_only",
    "language_only",
    "is_embedding",
    "smg_grpc_mode",
    "grpc_mode",
    "skip_tokenizer_init",
    "enable_dp_lm_head",
    "enable_return_hidden_states",
    "enable_prefill_cp",
    "enable_dsa_prefill_context_parallel",
    "enable_two_batch_overlap",
    "enable_single_batch_overlap",
    "enable_torch_compile",
    "enable_lora",
    "enable_hierarchical_cache",
)
DETERMINISTIC_SERVER_VALUES = {
    "disable_custom_all_reduce": True,
    "enforce_disable_flashinfer_allreduce_fusion": True,
    "moe_a2a_backend": "none",
    "enable_symm_mem": False,
}


def validate_model_config(config):
    """Return the MemT family and validated memory configuration."""
    model = memt_model(config)
    profile = declared_capabilities(model)
    if profile is None:
        raise ValueError(
            "Only MemT-1.0-Nano, MemT-1.0-Flash and MemT-1.0-Pro configs are supported"
        )
    parse_memory_config = getattr(
        import_module(profile.memory_config_module), "parse_memory_config"
    )
    return model, parse_memory_config(config)


def validate_runtime_config(config, override, capacity_overrides):
    if not isinstance(override, Mapping) or set(override) - {"memt_runtime"}:
        raise ValueError(
            "Model structure must come from config.json; only memt_runtime may be overridden"
        )
    declared = config.get("memt_runtime", {})
    updated = override.get("memt_runtime", {})
    if not isinstance(declared, Mapping) or not isinstance(updated, Mapping):
        raise ValueError("memt_runtime must be an object")
    runtime = {**asdict(RuntimeConfig()), **declared, **updated}
    runtime.update(
        {name: value for name, value in capacity_overrides.items() if value is not None}
    )
    # Runtime overrides cross a JSON boundary before SGLang validates them.
    # Canonicalize tuple-backed fields (for example tenant profiles) so the
    # validated identity and the engine's decoded overrides compare equally.
    return json.loads(
        json.dumps(asdict(RuntimeConfig.from_hf_config({"memt_runtime": runtime})))
    )


def _validate_query_coalescing_layout(args, model):
    """Coalescing layouts: hard limits plus the validated Flash MoE split.

    Nano: the TP leader broadcasts each decision on the attention-TP group, which
    needs no DP attention (already enforced for Nano) and works for any TP size.
    Flash: the DP path all-reduces one row per DP rank on the world group, so it
    needs DP attention with attention TP1 (tp == dp) and DP >= 2. ep == tp is
    not required by coalescing itself; it is kept so coalescing is only offered
    on the MoE split that was validated, not on ep != tp layouts.
    """
    tp, dp, ep = args.tp_size, args.dp_size, args.ep_size
    if capabilities_for(model).coalescing_layout == "broadcast":
        return
    if not (args.enable_dp_attention and dp >= 2 and tp == dp and ep == tp):
        raise ValueError(
            "Query coalescing requires DP attention with attention TP1 "
            f"(tp == dp == ep, dp >= 2); got tp={tp}, dp={dp}, ep={ep}"
        )


def validate_server_args(
    args,
    model,
    *,
    chunk_tokens,
    model_path,
    runtime,
    config_file=None,
    deterministic_communication=False,
    environment=None,
):
    """Validate all policy-relevant arguments once, before server construction."""
    # SGLang consumes --config before constructing ServerArgs; it is not a field.
    if config_file is not None:
        raise ValueError("MemT does not support --config merging")
    from memt_sglang.runtime.residency.config import validate_residency_server

    validate_residency_server(args, RuntimeConfig(**runtime))
    from memt_sglang.runtime.execution.query_coalescing import config_from_env
    from memt_sglang.runtime.features import (
        validate_graphs,
        validate_overlap,
        validate_query_chunks,
    )

    validate_graphs(args)
    validate_overlap(args)
    validate_query_chunks(args)
    if config_from_env() is not None:
        _validate_query_coalescing_layout(args, model)
        if args.enable_prefill_delayer:
            raise ValueError(
                "Query coalescing cannot be combined with native prefill delay"
            )
    from memt_sglang.runtime.features import enabled

    native_hicache = enabled("NATIVE_HICACHE", environment=environment)
    if native_hicache:
        import math

        from memt_sglang.models.common.state_provider import native_state_api

        api = native_state_api()
        if api is None or getattr(api, "STATE_PROVIDER_HICACHE_API_VERSION", None) != 1:
            raise ValueError(
                "HiCache requires the native cache-capable state-provider patch"
            )
        if not capabilities_for(model).supports_native_hicache:
            raise ValueError("Native HiCache currently supports the Qwen3.5 adaptation")
        if not all(
            getattr(args, flag, False)
            for flag in [
                "enable_hierarchical_cache",
                "enable_gdn_state_provider",
                "gdn_state_offload",
                "enable_gdn_state_hicache",
            ]
        ):
            raise ValueError(
                "HiCache requires the explicit GDN provider/offload/cache adapters"
            )
        if not (
            args.max_mamba_cache_size is None
            and getattr(args, "gdn_state_auto_capacity", False)
        ) and (
            type(args.max_mamba_cache_size) is not int or args.max_mamba_cache_size < 1
        ):
            raise ValueError("Native HiCache requires bounded max_mamba_cache_size or explicit GDN auto capacity")
        if args.chunked_prefill_size != -1 or not args.disable_overlap_schedule:
            raise ValueError("Native HiCache requires serialized full prefill")
        if getattr(args, "mamba_radix_cache_strategy", None) != "no_buffer":
            raise ValueError("Native HiCache requires no_buffer state tracking")
        if args.hicache_storage_backend is not None:
            raise ValueError("Native HiCache supports in-process L2 only")
        if (
            not math.isfinite(args.hicache_size)
            or args.hicache_size <= 0
            or type(args.gdn_hicache_host_bytes) is not int
            or args.gdn_hicache_host_bytes <= 0
        ):
            raise ValueError("HiCache requires explicit finite KV and GDN host budgets")
        if args.page_size != 1 or args.hicache_mem_layout not in [
            "page_first",
            "page_first_direct",
        ]:
            raise ValueError(
                "Native HiCache requires page size one and page-first layout"
            )
        for phase in ["prefill", "decode"]:
            graph = args.cuda_graph_config
            item = graph[phase] if isinstance(graph, dict) else getattr(graph, phase)
            backend = item["backend"] if isinstance(item, dict) else item.backend
            if backend != "disabled" and (
                backend != "breakable"
                or not getattr(args, "enable_gdn_hicache_graph", False)
                or getattr(api, "STATE_PROVIDER_HICACHE_GRAPH_API_VERSION", None) != 1
            ):
                raise ValueError("HiCache graph execution requires the explicit native combination capability")
    for name, expected in REQUIRED_SERVER_VALUES.items():
        if name == "disable_radix_cache" and native_hicache:
            expected = False
        if getattr(args, name) != expected:
            raise ValueError(f"MemT requires {name}={expected!r}")
    for name, supported in SUPPORTED_SERVER_VALUES.items():
        if getattr(args, name) not in supported:
            raise ValueError(f"MemT requires {name} in {supported!r}")
    for name in DISALLOWED_SERVER_FLAGS:
        if name == "enable_hierarchical_cache" and native_hicache:
            continue
        if getattr(args, name):
            raise ValueError(f"MemT does not support {name}")
    profile = capabilities_for(model)
    for name, supported in profile.server_values.items():
        if getattr(args, name) not in supported:
            raise ValueError(f"{model} requires {name} in {supported!r}")
    if profile.require_tp_eq_dp and args.tp_size != args.dp_size:
        raise ValueError(
            "MemT-1.0-Flash requires attention TP=1 (DP attention with tp_size == dp_size)"
        )
    minimum_prefill = chunk_tokens
    if args.max_prefill_tokens < minimum_prefill:
        raise ValueError(f"max_prefill_tokens must be at least {minimum_prefill}")
    if Path(args.model_path).expanduser().resolve() != Path(model_path).resolve():
        raise ValueError("Engine model path differs from the validated config.json")
    if json.loads(args.json_model_override_args) != {"memt_runtime": runtime}:
        raise ValueError("Engine overrides differ from the validated runtime config")
    environment = os.environ if environment is None else environment
    for key, expected in profile.required_environment.items():
        if environment.get(key, expected) != expected:
            raise ValueError(f"Pro requires {key}={expected}")
    if environment.get("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES", "0").lower() not in (
        "0",
        "false",
        "",
    ):
        raise ValueError("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES must be disabled")
    if deterministic_communication:
        for name, expected in DETERMINISTIC_SERVER_VALUES.items():
            if getattr(args, name) != expected:
                raise ValueError(
                    f"Deterministic communication requires {name}={expected!r}"
                )
