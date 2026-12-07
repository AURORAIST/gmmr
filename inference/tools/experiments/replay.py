"""Drive concurrent multi-turn sessions against a live server."""

import threading
import time

from .common import Client, acquire_with_retry, create_with_retry, error_text


def _record(
    results,
    session,
    step,
    status,
    latency_ms,
    body,
    *,
    create_body=None,
    create_ms=None,
    error=None,
):
    meta = (body or {}).get("meta_info") or {}
    memt_kv = (body or {}).get("memt_kv") or {}
    results.append(
        {
            "session": session,
            "step": step,
            "status": status,
            "latency_ms": latency_ms,
            "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"),
            "output_tokens": meta.get("completion_tokens"),
            "restored": (create_body or {}).get("restored"),
            "restored_kv": (create_body or {}).get("restored_kv"),
            "evicted": len((create_body or {}).get("evicted") or []),
            "create_ms": create_ms,
            "kv_cached_tokens": memt_kv.get("cached_tokens"),
            "error": error,
        }
    )


def _session_worker(client, spec, start, results, retain_kv, greedy, max_new_tokens, commit_memory=False):
    session = spec["id"]
    steps = [spec["prompt"]] + list(spec.get("steps") or [])
    created = False
    history = []
    start.wait()
    for step_index, tokens in enumerate(steps):
        if step_index and spec.get("think_ms"):
            time.sleep(float(spec["think_ms"]) / 1000.0)
        if commit_memory:
            create_body = None
            create_ms = None
            while True:
                if not created:
                    started = time.perf_counter()
                    status, create_body = create_with_retry(client, session, retain_kv=retain_kv)
                    create_ms = (time.perf_counter() - started) * 1000.0
                    if status != 200:
                        _record(
                            results, session, step_index, status, 0.0, None,
                            create_body=create_body, create_ms=create_ms,
                            error="create: " + error_text(create_body),
                        )
                        return
                    created = True
                result = client.chat_turn(
                    session,
                    tokens,
                    max_new_tokens=min(max_new_tokens, spec.get("max_new_tokens") or max_new_tokens),
                    commit=True,
                )
                status = result["status"]
                if status == 200 and result["commit_status"] in (None, 200):
                    break
                if status == 409 and "unknown session" in error_text(result["body"]).lower():
                    created = False
                    continue
                _record(
                    results, session, step_index, status, result["latency_ms"], result["body"],
                    create_body=create_body, create_ms=create_ms,
                    error=result.get("error") or error_text(result["body"]),
                )
                return
            _record(
                results, session, step_index, 200, result["latency_ms"], result["body"],
                create_body=create_body, create_ms=create_ms,
            )
            continue
        if retain_kv:
            # A retained-KV query must carry the exact acknowledged prefix; the
            # service slices it off before forwarding.
            history.extend(tokens)
            input_ids = history
        else:
            input_ids = tokens
        create_body = None
        create_ms = None
        while True:
            if not created:
                started = time.perf_counter()
                status, create_body = create_with_retry(client, session, retain_kv=retain_kv)
                create_ms = (time.perf_counter() - started) * 1000.0
                if status != 200:
                    _record(
                        results, session, step_index, status, 0.0, None,
                        create_body=create_body, create_ms=create_ms,
                        error="create: " + error_text(create_body),
                    )
                    return
                created = True

            status, lease_body = acquire_with_retry(client, session)
            if status == 200:
                break
            if "unknown session" in error_text(lease_body).lower():
                created = False
                continue
            _record(
                results, session, step_index, status, 0.0, None,
                create_body=create_body, create_ms=create_ms,
                error="acquire: " + error_text(lease_body),
            )
            return
        lease = lease_body["lease"]
        started = time.perf_counter()
        status, body = client.generate(
            session,
            input_ids,
            lease=lease,
            max_new_tokens=min(max_new_tokens, spec.get("max_new_tokens") or max_new_tokens),
            greedy=greedy,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        client.release(session, lease)
        _record(
            results, session, step_index, status, latency_ms, body,
            create_body=create_body, create_ms=create_ms,
            error=None if status == 200 else error_text(body),
        )
        if status != 200:
            return
        if retain_kv:
            history.extend(body.get("output_ids") or [])


def run_replay(
    port,
    specs,
    *,
    retain_kv=True,
    greedy=True,
    max_new_tokens=8,
    timeout=300.0,
    commit_memory=False,
):
    """Run every session to completion in its own thread; return request records."""
    results = []
    start = threading.Event()
    threads = [
        threading.Thread(
            target=_session_worker,
            args=(
                Client(port, timeout=timeout),
                spec,
                start,
                results,
                retain_kv,
                greedy,
                max_new_tokens,
                commit_memory,
            ),
            daemon=True,
        )
        for spec in specs
    ]
    for thread in threads:
        thread.start()
    started = time.perf_counter()
    start.set()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    return results, elapsed


def _native_worker(client, spec, start, results, max_new_tokens):
    session = spec["id"]
    steps = [spec["prompt"]] + list(spec.get("steps") or [])
    history = []
    start.wait()
    for step_index, tokens in enumerate(steps):
        if step_index and spec.get("think_ms"):
            time.sleep(float(spec["think_ms"]) / 1000.0)
        history.extend(tokens)
        started = time.perf_counter()
        status, body = client.generate_native(
            history,
            max_new_tokens=min(max_new_tokens, spec.get("max_new_tokens") or max_new_tokens),
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        meta = (body or {}).get("meta_info") or {}
        results.append(
            {
                "session": session,
                "step": step_index,
                "status": status,
                "latency_ms": latency_ms,
                "prompt_tokens": meta.get("prompt_tokens"),
                "cached_tokens": meta.get("cached_tokens"),
                "output_tokens": meta.get("completion_tokens"),
                "restored": None,
                "restored_kv": None,
                "evicted": 0,
                "create_ms": None,
                "kv_cached_tokens": None,
                "error": None if status == 200 else error_text(body),
            }
        )
        if status != 200:
            return
        history.extend(body.get("output_ids") or [])


def run_native_replay(port, specs, *, max_new_tokens=8, timeout=300.0):
    """Stateless replay: resend the whole history each turn (HiCache-style)."""
    results = []
    start = threading.Event()
    threads = [
        threading.Thread(
            target=_native_worker,
            args=(Client(port, timeout=timeout), spec, start, results, max_new_tokens),
            daemon=True,
        )
        for spec in specs
    ]
    for thread in threads:
        thread.start()
    started = time.perf_counter()
    start.set()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    return results, elapsed
