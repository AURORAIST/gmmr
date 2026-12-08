"""End-to-end MemT contract checks against a live server.

The checks assert the invariants this runtime actually guarantees:

* a delta continuation equals the same conversation sent as full history
  through another session (both use native KV, same memory, same prompt);
* an evicted session restores memory and KV, and its next delta turn matches a
  control session that was never evicted;
* memory-only replay equals a stateless full-history run;
* commit/publish succeeds and leaves memory readable.

Exact equality against a *stateless* run is not asserted for KV sessions:
reusing KV changes attention batch shapes, so greedy sampling can flip a
near-tie token without a bug.

Usage:
    PYTHONPATH=$PWD python -m tools.experiments.verify --context 2048
"""

import argparse
import sys
import uuid

from memt_sglang.protocol import PrefixDigest

from .common import (
    DEFAULT_MODEL,
    Client,
    Server,
    acquire_with_retry,
    create_with_retry,
    warmup,
)
from .workloads import token_ids

NEW_TOKENS = 8


def _tokens(client, session, lease, prompt, append=None):
    status, body = client.generate(
        session,
        prompt,
        lease=lease,
        max_new_tokens=NEW_TOKENS,
        greedy=True,
        ignore_eos=False,
        append=append,
    )
    if status != 200:
        raise AssertionError(f"generate failed: {status} {body}")
    return list(body.get("output_ids") or []), body.get("meta_info") or {}


def _reference(client, prompt):
    status, body = client.generate_native(
        prompt, max_new_tokens=NEW_TOKENS, ignore_eos=False
    )
    if status != 200:
        raise AssertionError(f"reference failed: {status} {body}")
    return list(body.get("output_ids") or [])


def _digest(prompt, output):
    digest = PrefixDigest()
    digest.update(prompt)
    digest.update(output)
    return digest


def _append(digest, history):
    return {"context_len": len(history), "prefix_hash": digest.hexdigest()}


def _open(client, session, retain_kv=True):
    status, body = create_with_retry(client, session, retain_kv=retain_kv)
    if status != 200:
        raise AssertionError(f"create failed: {status} {body}")
    status, lease_body = acquire_with_retry(client, session)
    if status != 200:
        raise AssertionError(f"acquire failed: {status} {lease_body}")
    return lease_body["lease"], body


def _first_turn(client, session, prompt, retain_kv=True):
    lease, created = _open(client, session, retain_kv)
    first, _ = _tokens(client, session, lease, prompt)
    return lease, created, first


def check_delta(client, context):
    prompt = token_ids(context, 11)
    tail = token_ids(64, 12)
    outputs = {}
    for form, session in (("delta", "verify-delta-a"), ("full", "verify-delta-b")):
        lease, _, first = _first_turn(client, session, prompt)
        history = prompt + first
        if form == "delta":
            output, _ = _tokens(
                client,
                session,
                lease,
                tail,
                append=_append(_digest(prompt, first), history),
            )
        else:
            output, _ = _tokens(client, session, lease, history + tail)
        outputs[form] = output
        client.release(session, lease)
    if outputs["delta"] != outputs["full"]:
        raise AssertionError(
            f"delta {outputs['delta']} != full-history {outputs['full']}"
        )


def check_restore(client, context):
    prompt = token_ids(context, 21)
    tail = token_ids(64, 22)
    session = "verify-restore"
    lease, _, first = _first_turn(client, session, prompt)
    history = prompt + first
    digest = _digest(prompt, first)
    client.release(session, lease)
    status, body = client.evict(session)
    if status != 200:
        raise AssertionError(f"evict failed: {status} {body}")
    lease, created = _open(client, session)
    if not created.get("restored_kv"):
        raise AssertionError(f"KV was not restored: {created}")
    restored, meta = _tokens(
        client, session, lease, tail, append=_append(digest, history)
    )
    cached = int(meta.get("cached_tokens") or 0)
    if cached < len(history) - 2:
        raise AssertionError(
            f"restored turn only cached {cached} of {len(history)} prefix tokens"
        )
    # Control: same conversation in a session that was never evicted.
    control = "verify-restore-control"
    control_lease, _, control_first = _first_turn(client, control, prompt)
    if control_first != first:
        raise AssertionError("two identical sessions produced different first turns")
    expected, _ = _tokens(client, control, control_lease, history + tail)
    if restored != expected:
        raise AssertionError(f"restored {restored} != control {expected}")
    client.release(session, lease)
    client.release(control, control_lease)


def check_memory_only(client, context):
    session = "verify-memory"
    prompt = token_ids(context, 31)
    lease, _, first = _first_turn(client, session, prompt, retain_kv=False)
    history = prompt + first
    tail = token_ids(64, 32)
    continued, _ = _tokens(client, session, lease, history + tail)
    reference = _reference(client, history + tail)
    if continued != reference:
        raise AssertionError(f"replay {continued} != stateless {reference}")
    client.release(session, lease)


def check_commit(client, context):
    session = "verify-commit"
    prompt = token_ids(context, 41)
    lease, _, first = _first_turn(client, session, prompt, retain_kv=False)
    history = prompt + first
    transaction = uuid.uuid4().hex
    for name, call in (
        ("begin", lambda: client.begin(session, lease, transaction)),
        ("commit", lambda: client.commit(session, lease, transaction, history)),
        ("publish", lambda: client.publish(session, lease, transaction)),
    ):
        status, body = call()
        if status != 200:
            raise AssertionError(f"{name} failed: {status} {body}")
    status, body = client.control("status", session, lease=lease)
    if status != 200 or not body.get("has_memory"):
        raise AssertionError(f"published memory is not readable: {status} {body}")
    tail = token_ids(64, 42)
    continued, _ = _tokens(client, session, lease, tail)
    if len(continued) != NEW_TOKENS:
        raise AssertionError(f"post-commit turn returned {len(continued)} tokens")
    client.release(session, lease)


CHECKS = (
    ("delta continuation", check_delta),
    ("KV restore after eviction", check_restore),
    ("memory-only replay", check_memory_only),
    ("commit and publish", check_commit),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--mem-fraction-static", type=float, default=0.45)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    server = Server(
        model=args.model,
        capacity=4,
        commits=2,
        env={"MEMT_SNAPSHOT_RETENTION": "0", "MEMT_KV_RETAIN_MAX_TOKENS": "0"},
        extra_args=[
            "--random-seed",
            "42",
            "--max-prefill-tokens",
            "32768",
            "--mem-fraction-static",
            str(args.mem_fraction_static),
        ],
    )
    failures = 0
    try:
        server.start()
        warmup(server.port)
        client = Client(server.port)
        for name, check in CHECKS:
            try:
                check(client, args.context)
            except AssertionError as error:
                failures += 1
                print(f"FAIL {name}: {error}")
            else:
                print(f"PASS {name}")
    finally:
        server.stop()
        if not args.keep:
            server.cleanup()
    if failures:
        print(f"{failures} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
