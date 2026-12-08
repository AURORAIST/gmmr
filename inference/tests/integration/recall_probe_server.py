"""Isolated correctness instrumentation, never installed by the normal launcher.

Reductions/device reads intentionally synchronize. These observations cannot be
used for performance measurements. Scalar history and captured payloads are bounded.
"""

import math
import os
from collections import deque
from pathlib import Path

from safetensors.torch import save_file

from memt_sglang.models.qwen.integration import QwenMemoryHooks
from memt_sglang.runtime.execution.executor import MemoryRuntime
from memt_sglang.runtime.server import http
from memt_sglang.runtime.server.control import WorkerControl


def rms(value):
    return float(value.float().norm() / math.sqrt(max(1, value.numel())))


def install():
    root = Path(os.environ["MEMT_RECALL_PROBE_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    run_layer = MemoryRuntime.run_layer
    inject = QwenMemoryHooks._inject
    metrics = WorkerControl._metrics
    install_http = http.install_http

    def observed_layer(self, layer, hidden, output, compute):
        result = run_layer(self, layer, hidden, output, compute)
        if not self.plan.samples:
            return result
        if not hasattr(self, "_recall_probe"):
            self._recall_probe = dict(total=0, rows=deque(maxlen=4096), latest={}, capture_files=0, capture_bytes=0)
        audit = self._recall_probe
        audit["total"] += 1
        row = dict(sequence=audit["total"], layer=layer, tokens=len(hidden),
            samples=[dict(session=s.request.session, request_id=s.request.rid, operation=s.request.operation,
                read_enabled=self.worker_sessions.memory_read[s.request.session],
                state_id=self.worker_sessions.requests[s.request.rid].state_handle.state_id)
                for s in self.plan.samples], hidden_rms=rms(hidden), residual_rms=rms(result),
            residual_absmax=float(result.abs().max()), capture=None)
        payload = (hidden.numel() + result.numel()) * hidden.element_size()
        if (len(hidden) > 1 and all(s.request.session == "recall-u0" for s in self.plan.samples)
                and audit["capture_files"] < 128 and audit["capture_bytes"] + payload <= 256 << 20):
            name = f"event-{audit['total']}-layer-{layer}.safetensors"
            save_file({"hidden": hidden.detach().contiguous().cpu(), "residual": result.detach().contiguous().cpu()}, root / name)
            row["capture"] = name
            audit["capture_files"] += 1
            audit["capture_bytes"] += payload
        audit["rows"].append(row)
        audit["latest"][layer] = row
        return result

    def observed_inject(self, layer):
        original = inject(self, layer)

        def hook(module, args):
            result = original(module, args)
            runtime = getattr(self.model, "memt_runtime", None)
            audit = getattr(runtime, "_recall_probe", None)
            if audit is not None and runtime.plan is not None and runtime.plan.samples:
                row = audit["latest"][layer]
                row["attention_rms_before_injection"] = rms(args[0])
                row["actual_injected_delta_rms"] = rms(result[0].float() - args[0].float())
                row["injected_elements_changed"] = int((result[0] != args[0]).sum())
            return result

        return hook

    def observed_metrics(self, envelope):
        result = metrics(self, envelope)
        audit = getattr(self.runtime, "_recall_probe", None)
        result["recall_probe"] = dict(total=audit["total"], rows=list(audit["rows"]),
            capture_files=audit["capture_files"], capture_bytes=audit["capture_bytes"]) if audit else dict(total=0, rows=[])
        return result

    def isolated_http(server, identity, **kwargs):
        service = install_http(server, identity, **kwargs)

        async def probe():
            return (await service.channel().call(0, "metrics"))["recall_probe"]

        server.app.add_api_route("/memt/recall_probe", probe, methods=["GET"])
        return service

    MemoryRuntime.run_layer = observed_layer
    QwenMemoryHooks._inject = observed_inject
    WorkerControl._metrics = observed_metrics
    http.install_http = isolated_http


if os.environ.get("MEMT_RECALL_PROBE_DIR"):
    install()

if __name__ == "__main__":
    from memt_sglang.launch import main

    main()
