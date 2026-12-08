"""Real serving acceptance with optional test-only native-tail failures."""

import argparse
import json
import sys
from pathlib import Path

import e5_http


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--tail-fault", choices=["none", "cancel", "error", "mixed"], default="none"
    )
    options, rest = parser.parse_known_args()
    output_parser = argparse.ArgumentParser(add_help=False)
    output_parser.add_argument("--output", required=True, type=Path)
    output, _ = output_parser.parse_known_args(rest)
    original = e5_http.subprocess.Popen

    def launch(command, *args, **kwargs):
        if options.tail_fault != "none" and command[1:3] == [
            "-m",
            "memt_sglang.launch",
        ]:
            command = [
                command[0],
                str(Path(__file__).with_name("stream_tail_fault_server.py")),
                "--fault-mode",
                options.tail_fault,
                *command[3:],
            ]
        return original(command, *args, **kwargs)

    e5_http.subprocess.Popen = launch
    sys.argv = [str(Path(e5_http.__file__)), *rest, "--check-http-lifecycle"]
    e5_http.main()
    path = output.output.resolve() / "results.json"
    result = json.loads(path.read_text())
    if options.tail_fault != "none":
        for arm, state in result["http_diagnostics"].items():
            assert (
                "TEST_ONLY_NATIVE_TAIL_FAULT"
                in (output.output / f"{arm}.log").read_text()
            )
            for kind in (
                ["cancel", "error"]
                if options.tail_fault == "mixed"
                else [options.tail_fault]
            ):
                event = (
                    "native_tail_cancelled"
                    if kind == "cancel"
                    else "native_tail_failed"
                )
                assert (
                    state["counters"].get(
                        f'memt_http_lifecycle_events_total{{event="{event}"}}', 0
                    )
                    > 0
                ), (arm, event, state)
    result["test_native_tail_fault"] = options.tail_fault
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
