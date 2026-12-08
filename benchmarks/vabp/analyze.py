"""Summarize only successful, configuration-matched raw samples."""
import argparse
import json
from pathlib import Path

from .schema import SCHEMA_VERSION, summarize


def analyze(paths):
    groups = {}
    for path in paths:
        sample = json.loads(Path(path).read_text(encoding="utf-8"))
        if sample.get("status") != "ok" or sample.get("profiled", False):
            continue
        if sample["schema_version"] != SCHEMA_VERSION or not sample["output_verified"]:
            raise ValueError("unverified or unsupported result")
        key = json.dumps({k: sample[k] for k in
                          ("git_sha", "device", "environment", "workload", "mode")},
                         sort_keys=True)
        groups.setdefault(key, []).append(sample)
    return [{"configuration": json.loads(key),
             "execution_seconds": summarize([s["execution_seconds"] for s in samples]),
             "commit_seconds": summarize([s["commit_seconds"] for s in samples]),
             "replica_upload_bytes": summarize(
                 [s["execution_counters"]["upload_bytes"] for s in samples])}
            for key, samples in sorted(groups.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root.rglob("*.json")), indent=2))
