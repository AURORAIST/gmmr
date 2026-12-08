"""Test-only launcher: fail native HTTP background tails after response bodies.

No model, kernel, state operation or production CLI is modified. The failure is
in Starlette's native abort background task, not in the memory worker fence.
"""

import argparse
import asyncio
import logging
import sys


def install_fault(mode):
    from fastapi.background import BackgroundTasks

    original = BackgroundTasks.__call__
    counter = 0

    async def call(self):
        nonlocal counter
        native = any(
            getattr(task.func, "__qualname__", "")
            == "TokenizerManager.create_abort_task.<locals>.abort_request"
            for task in self.tasks
        )
        if not native:
            return await original(self)
        counter += 1
        fault = mode if mode != "mixed" else ("cancel" if counter % 2 else "error")
        logging.getLogger(__name__).warning(
            "TEST_ONLY_NATIVE_TAIL_FAULT kind=%s count=%d", fault, counter
        )
        if fault == "cancel":
            raise asyncio.CancelledError("injected native background tail cancellation")
        raise RuntimeError("injected native background tail failure")

    BackgroundTasks.__call__ = call


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--fault-mode", required=True, choices=["cancel", "error", "mixed"]
    )
    options, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    install_fault(options.fault_mode)
    from memt_sglang.launch import main

    main()
