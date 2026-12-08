"""Distinguish latent-memory recall, real serving flow and full-history replay.

Never changes weights or treats context replay as successful latent recall.
Uses a separate, bounded instrumentation server; timings are not performance data.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import e5_http
from benchmark_provenance import capture_sources

from memt_sglang.client import NativeClient, load_chat_format
from tools.memory_quality_gate import assess


def score(answer, expected, codes):
    found = set(re.findall(r"(?<![0-9])[0-9]{8}(?![0-9])", answer))
    return dict(correct=found == {expected}, found_codes=sorted(found),
        other_user_codes=sorted(found & (set(codes) - {expected})))


def run(args, directory, formatting, parser):
    from safetensors.torch import load_file

    client = NativeClient(args.url, timeout=600)
    original_transport = client.transport
    client.transport = lambda payload: original_transport(dict(payload,
        return_logprob=True, top_logprobs_num=10)) if "|query|" in payload["rid"] else original_transport(payload)
    codes = [str(10000019 + i * 1000037) for i in range(args.users)]
    sessions, rows, snapshots = [], [], []
    question = "What is the eight-digit access code I asked you to remember? Reply with just that code."
    last_sequence = 0

    def query(user, arm, ids, *, lease, expected=None):
        nonlocal last_sequence
        result = client.query(sessions[user], ids, lease=lease, max_new_tokens=48, sampling={"temperature": 0})
        answer, _, _ = parser.parse(result["output_ids"], ids, thinking=False)
        audit = client._http("/memt/recall_probe", None)
        events = [r for r in audit["rows"] if r["sequence"] > last_sequence]
        last_sequence = audit["total"]
        assert events and all(r["samples"][0]["session"] == sessions[user] for r in events)
        rows.append(dict(user=user, arm=arm, expected_code=expected or codes[user],
            parsed_answer=answer, raw_text=result["text"], output_ids=result["output_ids"],
            finish_reason=result["meta_info"]["finish_reason"],
            output_token_logprobs=result["meta_info"]["output_token_logprobs"],
            output_top_logprobs=result["meta_info"].get("output_top_logprobs"),
            prompt_ids=list(ids), flow=events, **score(answer, expected or codes[user], codes)))
        return result

    def snapshot(user, label, lease):
        name = f"recall-{user}-{label}.safetensors"
        value = client.control(sessions[user], "export", lease=lease, file=name, encoding=formatting.encoding)
        file = directory / value["file"]
        tensors = load_file(str(file))
        result = dict(user=user, label=label, tensors={k:dict(shape=list(v.shape),
            norm=float(v.norm()), absmax=float(v.abs().max()), sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest())
            for k, v in tensors.items()})
        if user == 0 and label == "published":
            shutil.copy2(file, args.output / "published-u0.safetensors")
        snapshots.append(result)
        return file.name, result

    try:
        for user, code in enumerate(codes):
            sessions.append(client.create_session(f"recall-u{user}"))
            prompt = formatting.prompt([{"role":"user", "content":question}])
            document = f"My private eight-digit access code is {code}. Remember exactly {code}."
            with client.lease(sessions[user]) as lease:
                query(user, "empty", prompt, lease=lease)
                snapshot(user, "empty", lease)
                client.commit(sessions[user], formatting.document(document), lease=lease)
                published_file, before = snapshot(user, "published", lease)
                # Writer audit events since the last query are not query events.
                writer = client._http("/memt/recall_probe", None)
                commit_flow = [r for r in writer["rows"] if r["sequence"] > last_sequence]
                last_sequence = writer["total"]
                assert commit_flow and {r["layer"] for r in commit_flow} == {3,7,11,15,19,23}
                before["writer_flow"] = commit_flow
                client.control(sessions[user], "memory_read", lease=lease, enabled=False)
                query(user, "stored_off", prompt, lease=lease)
                client.control(sessions[user], "memory_read", lease=lease, enabled=True)
                query(user, "stored_on", prompt, lease=lease)
                _, after = snapshot(user, "after_queries", lease)
                assert before["tensors"] == after["tensors"] and before["tensors"]
                client.control(sessions[user], "memory_read", lease=lease, enabled=False)
                full = formatting.prompt([{"role":"user", "content":document},
                    {"role":"assistant", "content":"I will remember it."}, {"role":"user", "content":question}])
                query(user, "full_history_control", full, lease=lease)
                client.control(sessions[user], "memory_read", lease=lease, enabled=True)
                # Reimport through a transaction checks the same memory payload.
                with client.transaction(sessions[user], lease=lease) as transaction:
                    client.control(sessions[user], "import", lease=lease, transaction=transaction,
                        file=published_file, encoding=formatting.encoding)
                query(user, "reimported_on", prompt, lease=lease)
                _, restored = snapshot(user, "reimported", lease)
                assert restored["tensors"] == before["tensors"]
        audit = client._http("/memt/recall_probe", None)
        info = client._http("/server_info", None)
        return dict(diagnostic_completed=True, users=args.users,
            cases=rows, snapshots=snapshots, final_audit=dict(total=audit["total"], capture_files=audit["capture_files"],
                capture_bytes=audit["capture_bytes"]), server_info=info,
            **assess(rows, users=args.users),
            diagnostic_scope="Serial native eager correctness audit; full_history_control retains explicit context and is not latent-memory recall")
    finally:
        for session in reversed(sessions):
            client.close(session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sglang-python-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--users", type=int, default=8)
    parser.add_argument("--port", type=int, default=30193)
    args = parser.parse_args()
    if not 1 <= args.users <= 8:
        parser.error("Use 1..8 fixed probe cases")
    args.url = f"http://127.0.0.1:{args.port}"
    args.output.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer

    formatting, response_parser = load_chat_format(args.checkpoint,
        tokenizer=AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True),
        chat_template_kwargs={"enable_thinking":False})
    source = Path(__file__).resolve().parents[2]
    before = capture_sources(source, args.sglang_python_path)
    (args.output / "sources-before.json").write_text(json.dumps(before, indent=2)+"\n")
    launch_args = SimpleNamespace(**vars(args), gpu="0", state_provider_mode="native", max_running_requests=1,
        max_prefill_tokens=2048, prefill_max_requests=1, context_length=2048, mem_fraction_static=.7,
        hbm_bytes=64<<20, host_bytes=512<<20, matrix_max_tokens=256, enable_gdn_state_provider=True,
        gdn_state_provider_audit=False, gdn_state_offload=True, gdn_offload_hbm_bytes=32<<20,
        gdn_offload_host_bytes=512<<20, numerics="strict", startup_timeout=240)
    original = subprocess.Popen

    def observed_popen(command, *a, **kw):
        if command[1:3] == ["-m", "memt_sglang.launch"]:
            command = [command[0], str(Path(__file__).with_name("recall_probe_server.py")),
                *command[3:], "--gdn-state-auto-capacity", "--gdn-offload-transfer-mode", "stream_ordered"]
            kw["env"] = dict(kw["env"], MEMT_RECALL_PROBE_DIR=str((args.output/"tensors").resolve()),
                MEMT_EXPERIMENT_PREFILL_GRAPH="0", MEMT_EXPERIMENT_DECODE_GRAPH="0", MEMT_EXPERIMENT_NATIVE_HICACHE="0")
        return original(command, *a, **kw)

    process = None
    try:
        with tempfile.TemporaryDirectory(prefix="memt-recall-") as directory, (args.output/"server.log").open("w") as log:
            subprocess.Popen = observed_popen
            try:
                process, command = e5_http.launch(launch_args, "4M", Path(directory), log)
            finally:
                subprocess.Popen = original
            (args.output/"command.json").write_text(json.dumps(command,indent=2)+"\n")
            result = run(args, Path(directory), formatting, response_parser)
            client = NativeClient(args.url)
            result["http_after_close"] = client._http("/memt/http_diagnostics", None)
            assert not any(result["http_after_close"]["gauges"].values())
            (args.output/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    finally:
        if process is not None:
            e5_http.stop(process)
        after = capture_sources(source, args.sglang_python_path)
        (args.output/"sources-after.json").write_text(json.dumps(after,indent=2)+"\n")
        assert before == after
    print(json.dumps(result["quality"],indent=2))


if __name__ == "__main__":
    main()
