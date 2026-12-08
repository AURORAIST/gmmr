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
    supports_breakable_graph = True

    def __init__(self, hooks, api):
        self.hooks, self.api = hooks, api
        self.runtime = self.manager = None
        self.closed = False

    def plan(self, runner):
        from memt_sglang.runtime.config import RuntimeConfig
        from memt_sglang.runtime.features import enabled
        from memt_sglang.runtime.layout import (
            graph_buffer_granularity_bytes,
            page_address_entry_bytes,
        )
        from memt_sglang.runtime.residency.config import (
            gpu_slot_capacity,
            require_single_rank,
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
        require_single_rank(args, reason="MemT native provider currently")
        if not args.disable_overlap_schedule and not enabled("NATIVE_STREAM_OVERLAP"):
            raise ValueError(
                "MemT native provider requires serialized eager scheduling"
            )
        from memt_sglang.runtime.features import validate_query_chunks

        if getattr(args, "chunked_prefill_size", -1) != -1:
            validate_query_chunks(args)
            if not args.disable_overlap_schedule:
                raise ValueError(
                    "Native query chunks with overlap are not yet validated"
                )
        if getattr(args, "enable_mixed_chunk", False):
            raise ValueError("MemT native provider does not support mixed chunks")
        graph_bytes = 0
        graph_requested = False
        for name in ("prefill", "decode"):
            graph = args.cuda_graph_config
            phase = graph[name] if isinstance(graph, dict) else getattr(graph, name)
            backend = phase["backend"] if isinstance(phase, dict) else phase.backend
            if backend != "disabled":
                if getattr(args, "chunked_prefill_size", -1) != -1:
                    raise ValueError(
                        "Native query chunks with graphs are not yet validated"
                    )
                if not enabled(name.upper() + "_GRAPH"):
                    raise ValueError(
                        "Native graphs require the existing eager memory break hooks"
                    )
                if backend != "breakable" or self.config.host_state_capacity:
                    raise ValueError(
                        "Native breakable graphs currently require resident MemT state"
                    )
                if not args.disable_overlap_schedule:
                    raise ValueError("Native graphs require serialized scheduling")
                if (
                    getattr(
                        self.api, "STATE_PROVIDER_BREAKABLE_GRAPH_API_VERSION", None
                    )
                    != 1
                ):
                    raise RuntimeError(
                        "Native graphs require the graph-capable state-provider patch"
                    )
                if self.config.matrix_hbm_bytes:
                    if (
                        not enabled("NATIVE_STREAM_GRAPH")
                        or getattr(
                            self.api, "STATE_PROVIDER_STREAM_GRAPH_API_VERSION", None
                        )
                        != 1
                    ):
                        raise ValueError(
                            "Native window graphs require explicit streaming graph capability"
                        )
                gears = phase.get("bs") if isinstance(phase, dict) else phase.bs
                if (
                    not isinstance(gears, (list, tuple))
                    or not gears
                    or any(type(n) is not int or n <= 0 for n in gears)
                    or len(set(gears)) != len(gears)
                ):
                    raise ValueError(
                        "Native graph state requires explicit finite capture gears"
                    )
                granularity = graph_buffer_granularity_bytes()
                for block in self.hooks.blocks.values():
                    itemsize = next(block.parameters()).element_size()
                    graph_bytes += sum(
                        2
                        * (
                            (n * block.value_dim * itemsize + granularity - 1)
                            // granularity
                        )
                        * granularity
                        for n in gears
                    )
                graph_requested = True
        if getattr(runner, "post_capture_kv_active", False):
            raise ValueError(
                "MemT native provider does not support post-capture KV resizing"
            )
        if enabled("MEMORY_DECODE_GRAPH"):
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
        ) + pages * page_address_entry_bytes()
        reservation = (
            self.config.matrix_hbm_bytes
            or (
                gpu_slot_capacity(self.config)
                + self.config.max_inflight_commits_per_rank
            )
            * per_session
        )
        capabilities = {}
        if graph_requested:
            capabilities.update(
                supports_breakable_graph=True, graph_buffer_bytes=graph_bytes
            )
            reservation += graph_bytes
        self.graph_buffer_bytes = graph_bytes
        if not args.disable_overlap_schedule:
            from memt_sglang.runtime.features import validate_overlap

            validate_overlap(args)
            if (
                getattr(self.api, "STATE_PROVIDER_STREAM_OVERLAP_API_VERSION", None)
                != 1
            ):
                raise RuntimeError(
                    "Native overlap requires the overlap-capable state-provider patch"
                )
            capabilities["supports_overlap_schedule"] = True
        if enabled("QUERY_CHUNKS"):
            if (
                getattr(self.api, "STATE_PROVIDER_CHUNKED_PREFILL_API_VERSION", None)
                != 1
            ):
                raise RuntimeError(
                    "Native query chunks require the chunk-capable state-provider patch"
                )
            capabilities["supports_chunked_prefill"] = True
        return self.api.StateProviderPlan("memt", reservation, **capabilities)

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

    def begin_graph_forward(self, batch):
        # Existing decode replay hooks own the fresh runtime.begin/finish pair.
        # Capture has no live MemT sessions; prefill serving keeps eager begin.
        if self.runtime.plan is not None:
            raise RuntimeError("Graph replay must not enter an active MemT step")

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
