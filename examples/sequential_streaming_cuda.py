"""Real CUDA smoke test for GMMR sequential streaming.

Run this only on a machine with CUDA-enabled PyTorch and a working NVIDIA GPU.
The example uses a 1 MiB matrix and a 64 KiB DevicePool; it is a hardware smoke
check, not a performance benchmark.
"""

import numpy as np


def main():
    try:
        import torch
    except ImportError:
        print("SKIP: PyTorch is not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable; run on a CUDA-enabled GPU host")
        return

    from gmmr import (
        AffineOperation,
        DevicePool,
        LayoutDescriptor,
        MatrixDescriptor,
        Runtime,
        StreamingExecutor,
        SumReducer,
    )

    device = "cuda:0"
    source_array = np.arange(512 * 512, dtype=np.float32).reshape(512, 512)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=source_array.shape,
        page_shape=(32, 32),
        layout=LayoutDescriptor("logical-c", (0, 1), 0),
    )
    page_bytes = 32 * 32 * np.dtype("float32").itemsize
    pool = DevicePool(64 * 1024, device=device)
    runtime = Runtime(
        working_set_bytes=64 * 1024,
        device_pool=pool,
        device_cache_bytes=page_bytes,
        owns_device_pool=True,
    )
    try:
        source = runtime.create_matrix(descriptor, source_array)
        with StreamingExecutor(runtime) as executor:
            transformed = executor.transform(
                source, AffineOperation(scale=0.5, bias=1.0)
            )
            queried = executor.reduce(source, SumReducer())

        torch.cuda.synchronize(device)
        expected = source_array * 0.5 + 1.0
        np.testing.assert_allclose(
            transformed.handle.read(), expected, rtol=0, atol=0
        )
        assert queried.value == float(np.sum(source_array, dtype=np.float64))
        assert transformed.report.peak_pool_allocated_bytes <= pool.capacity_bytes
        assert transformed.report.peak_resident_page_bytes <= page_bytes

        print("CUDA DEVICE:", torch.cuda.get_device_name(device))
        print("MATRIX_BYTES:", source_array.nbytes)
        print("DEVICE_POOL_BYTES:", pool.capacity_bytes)
        print("TRANSFORM REPORT:", transformed.report)
        print("REDUCTION REPORT:", queried.report)
        print("REAL CUDA SEQUENTIAL STREAMING PASSED")
    finally:
        runtime.close(wait=True)


if __name__ == "__main__":
    main()
