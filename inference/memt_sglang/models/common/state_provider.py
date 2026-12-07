"""MemT implementation of SGLang's optional native state-provider API."""

import importlib
import os


def native_state_api(mode=None):
    mode = mode or os.environ.get("MEMT_STATE_PROVIDER_MODE", "auto")
    if mode not in {"auto", "native", "legacy"}:
        raise ValueError("state provider mode must be auto, native or legacy")
    if mode == "legacy":
        return None
    name = "sglang.srt.model_executor.state_provider"
    try:
        api = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        if mode == "native":
            raise RuntimeError(
                "Native state providers require patches/sglang-state-provider.patch "
                "on the pinned SGLang checkout; no patch is installed automatically"
            ) from error
        return None
    if getattr(api, "STATE_PROVIDER_API_VERSION", None) != 1:
        raise RuntimeError("Native state provider API v1 is required")
    return api


def register_native_state(hooks):
    api = native_state_api()
    if api is not None:
        provider = MemTStateProvider(hooks, api)
        api.register_state_provider(hooks.model, provider)
        hooks.native_state_provider = provider


class MemTStateProvider:
    def __init__(self, hooks, api):
        self.hooks, self.api = hooks, api
        self.runtime = self.manager = None
        self.closed = False

    def plan(self, runner):
        from memt_sglang.runtime.config import RuntimeConfig
        from memt_sglang.runtime.features import enabled
        from memt_sglang.runtime.residency.config import (
            gpu_slot_capacity,
            validate_residency_server,
        )
        from memt_sglang.runtime.state.geometry import (
            head_pages,
            state_bytes_per_session,
        )

        self.config = RuntimeConfig.from_hf_config(runner.model_config.hf_config)
        self.shapes = dict(self.hooks.model.memt_state_shapes)
        validate_residency_server(runner.server_args, self.config)
        args = runner.server_args
        if any(
            getattr(args, name, 1) != 1
            for name in (
                "tp_size",
                "ep_size",
                "dp_size",
                "pp_size",
                "nnodes",
            )
        ):
            raise ValueError("MemT native provider currently requires one GPU rank")
        if not args.disable_overlap_schedule:
            raise ValueError(
                "MemT native provider requires serialized eager scheduling"
            )
        if getattr(args, "chunked_prefill_size", -1) != -1 or getattr(
            args, "enable_mixed_chunk", False
        ):
            raise ValueError(
                "MemT native provider requires atomic prefill without mixed chunks"
            )
        for name in ("prefill", "decode"):
            graph = args.cuda_graph_config
            phase = graph[name] if isinstance(graph, dict) else getattr(graph, name)
            backend = phase["backend"] if isinstance(phase, dict) else phase.backend
            if backend != "disabled":
                raise ValueError(
                    "MemT native provider requires graph backends disabled"
                )
        if getattr(runner, "post_capture_kv_active", False):
            raise ValueError(
                "MemT native provider does not support post-capture KV resizing"
            )
        if enabled("MEMORY_DECODE_GRAPH") or enabled("QUERY_CHUNKS"):
            raise ValueError(
                "MemT native provider currently supports atomic eager forwards"
            )
        if getattr(args, "enable_elastic_ep", False):
            raise ValueError(
                "MemT native provider does not support elastic forward replay"
            )
        pages, _, aligned = head_pages(self.shapes)
        per_session = (
            aligned
            if self.config.state_layout == "paged"
            else state_bytes_per_session(self.shapes)
        ) + pages * 8
        reservation = (
            self.config.matrix_hbm_bytes
            or (
                gpu_slot_capacity(self.config)
                + self.config.max_inflight_commits_per_rank
            )
            * per_session
        )
        return self.api.StateProviderPlan("memt", reservation)

    def initialize(self, runner):
        import torch

        from memt_sglang.runtime.server.factory import create_state_runtime

        if getattr(type(runner).alloc_memory_pool, "_memt_pool_hook", False):
            raise RuntimeError(
                "Native providers cannot run under the legacy allocation hook"
            )
        if getattr(self.hooks.model, "memt_runtime", None) is not None:
            raise RuntimeError("MemT runtime is already initialized")
        device = (
            torch.device(runner.device, runner.gpu_id)
            if runner.device == "cuda"
            else torch.device(runner.device)
        )
        self.runtime = create_state_runtime(
            self.shapes, self.config, device, register_shutdown=False
        )
        self.hooks.model.memt_runtime = self.runtime
        self.manager = runner.state_providers
        self.runtime.native_state_provider_manager = self.manager
        if self.runtime.pool.nbytes > self.manager.reserved_bytes:
            raise MemoryError(
                "Physical state pool exceeds the native provider reservation"
            )

    def after_kv_initialized(self, runner):
        from memt_sglang.runtime.features import validate_native_kv_capacity

        tokens = runner.max_total_num_tokens
        validate_native_kv_capacity(
            tokens, getattr(runner.server_args, "max_total_tokens", None)
        )
        if tokens < self.config.min_kv_tokens:
            raise MemoryError(
                f"SGLang max_total_num_tokens={tokens} is below "
                f"memt_runtime.min_kv_tokens={self.config.min_kv_tokens}"
            )
        self.hooks.warmup_memory(runner)

    def begin_forward(self, batch):
        self.runtime.begin(batch)

    def end_forward(self, success):
        if self.runtime.plan is not None:
            self.runtime.finish(success)
        if not success:
            self.hooks.pending.clear()

    def close(self):
        if not self.closed:
            if self.runtime is not None:
                self.runtime.close()
            self.closed = True
