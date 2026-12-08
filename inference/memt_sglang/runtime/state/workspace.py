"""Native scheduler admission for an already resolved workspace budget."""


def streaming_admission(args, runtime):
    """Bound the native scheduler's managed prefill and decode groups.

    Native max_prefill_tokens is soft for the first request. HTTP therefore
    enforces a separate per-request bound. When the native batch budget exceeds
    our workspace, a finite prefill request count makes their aggregate safe.
    """
    if not runtime.matrix_hbm_bytes:
        return None
    limit = runtime.matrix_max_tokens
    if getattr(args, "enable_mixed_chunk", False):
        raise ValueError(
            "Streaming workspace requires mixed native prefill/decode disabled"
        )
    if getattr(args, "chunked_prefill_size", -1) != -1:
        from memt_sglang.models.common.state_provider import native_state_api
        from memt_sglang.runtime.features import validate_query_chunks

        validate_query_chunks(args)
        api = native_state_api()
        if (
            api is None
            or getattr(api, "STATE_PROVIDER_CHUNKED_PREFILL_API_VERSION", None) != 1
        ):
            raise ValueError(
                "Streaming query chunks require the chunk-capable native state API"
            )
        if args.chunked_prefill_size > limit:
            raise ValueError(
                "Query chunk budget exceeds the bounded streaming workspace"
            )
    if (
        min(
            runtime.max_sessions_per_rank,
            args.max_running_requests or runtime.max_sessions_per_rank,
        )
        > limit
    ):
        raise ValueError(
            "Streaming decode concurrency exceeds matrix_max_tokens; lower concurrent sessions/requests or enlarge the workspace"
        )
    request_count = args.prefill_max_requests
    if args.max_prefill_tokens > limit:
        if request_count is None:
            request_count = args.prefill_max_requests = 1
        if type(request_count) is not int or request_count < 1 or request_count > limit:
            raise ValueError(
                "prefill_max_requests exceeds the streaming token workspace"
            )
        per_request = limit // request_count
    else:
        per_request = limit
    return {
        "max_managed_tokens_per_forward": limit,
        "max_input_tokens_per_request": min(per_request, args.max_prefill_tokens),
        "prefill_max_requests": request_count,
        "native_max_prefill_tokens": args.max_prefill_tokens,
    }
