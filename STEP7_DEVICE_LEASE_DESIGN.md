# GMMR Step 2.5 — DeviceLease and CUDA Event Lifetime

## 1. Problem

Step 2.4 introduced a fixed-capacity `DevicePool` and generation-checked
`DeviceBuffer` suballocations. That is not enough for asynchronous GPU work:
Python can finish submitting a kernel or copy while the GPU is still reading or
writing the allocation. Returning the range to the free list at that moment
would let a later allocation overwrite memory still in use by the earlier task.

Step 2.5 adds an explicit physical-use lifetime, independent of logical
`PageVersion` reachability and independent of the Host-side `PageLease`.

## 2. Responsibilities

- `DeviceBuffer`: owns one allocation handle and requests its release.
- `DeviceLease`: grants temporary access to that allocation and records all
  asynchronous stream uses.
- `DeviceEvent`: reports whether a recorded use has completed.
- `DevicePool.reap()`: retires closed leases whose events have completed and
  returns their allocations to the free-range allocator.

The current implementation deliberately does not connect this layer to
`Runtime.PageVersion` residency. That is Step 2.6.

## 3. Lifecycle state

```text
                  buffer.close()
 ALLOCATED --------------------------------------> RELEASE_REQUESTED
     |                                                   |
     | acquire lease                                     | all leases closed
     v                                                   v
  LEASED ------------------------------------------> WAITING_FOR_EVENTS
     |                                                   |
     | lease.close()                                     | all recorded events
     |                                                   | query complete
     +---------------------------------------------------+
                                                         |
                                                         v
                                                      FREED
```

A `DeviceBuffer` may have multiple simultaneous `DeviceLease` handles. A
release request prevents new leases and direct synchronous access, but existing
leases remain valid until they close. A lease may record events from multiple
streams. Its internal protection is removed only after the lease is closed and
all of its events report completion. The allocation is returned to the free
list only after the buffer has requested release and every lease has completed.

## 4. Event semantics

`TorchCudaBackend.record_event(stream)` records a non-timing CUDA Event at the
current tail of the supplied stream. If no stream is supplied, it records on
the current stream for the pool device.

`DeviceLease.use_on(stream)` is the recommended scope:

```python
with buffer.lease(owner="kernel") as lease:
    with lease.use_on(stream):
        tensor = lease.view("float32", (1024,))
        launch_kernel(tensor, stream=stream)
```

The context records an event on exit, including when the Python body raises.
A Python exception does not cancel already-enqueued CUDA work, so the event
must still protect the allocation.

For multiple streams:

```python
with lease.use_on(stream_a):
    launch_producer(lease.view("float32", (1024,)), stream_a)

lease.wait_on(stream_b)  # inserts waits for events recorded so far
with lease.use_on(stream_b):
    launch_consumer(lease.view("float32", (1024,)), stream_b)
```

The caller must use the actual stream on which the work was enqueued. GMMR
cannot infer arbitrary external stream use from a raw Tensor. The lease must
remain open until all work has been submitted and all relevant streams have
been recorded.

## 5. Close and reclamation

- `lease.close()` closes the Python lease handle immediately.
- If recorded events are incomplete, the internal lease record remains active.
- `buffer.close()` marks the allocation for release; it does not recycle the
  range while any lease or event remains outstanding.
- `pool.reap()` polls completion events and finalizes safe deferred releases.
- `lease.close(wait=True)` synchronizes that lease's recorded events before
  returning.
- `pool.close(wait=True)` waits only for already-closing leases. It does not
  silently close a still-open lease or a buffer whose owner has not requested
  release.

There is no background polling thread. Reaping is explicit and is also attempted
opportunistically before a new allocation. `stats()` is observational and does
not mutate allocator state.

## 6. Failure handling

- Event query/synchronize failure raises `DeviceEventError` and retains the
  allocation; it is never treated as completion.
- If CUDA Event recording fails after work may have been submitted, the lease
  is marked unsafe. Closing it first performs a conservative device-wide
  synchronization. If that synchronization also fails, the lease remains open
  and the allocation remains protected.
- Repeated `DeviceLease.close()` and `DeviceBuffer.close()` are idempotent.
- Multiple concurrent `reap()` calls cannot free the same allocation twice.
- A closed buffer cannot be used for new synchronous access or new leases.
- Existing leases can still access their allocation after the owner requests
  buffer release, until those lease handles close.

## 7. Synchronous access policy

Direct `DeviceBuffer.read()`, `write()`, and `view()` are synchronous-only and
are rejected while any DeviceLease is active. Asynchronous CUDA work must use
`DeviceLease.view()` and record the stream completion event. This prevents a
CPU-side synchronous write/read from racing with a leased GPU operation.

Raw CUDA Tensor views can outlive the Python expression that created them;
GMMR cannot infer their later use. The caller must not retain or use a lease view
outside its lease, and must not submit asynchronous work without recording the
corresponding stream.

## 8. CPU event test backend

`ManualDeviceEvent` is a deterministic test primitive. It lets tests hold an
event incomplete, verify that memory is not recycled, then mark it complete.
It is not a CUDA simulator and says nothing about GPU performance or hardware
correctness. The synchronous `BytearrayDeviceBackend` uses
`CompletedDeviceEvent` for normal operations.

## 9. Metrics

`DevicePool.stats()` now additionally reports:

- `active_leases`
- `tracked_events`
- `deferred_release_allocations`
- `deferred_release_bytes`

`DevicePool.reap()` returns `DevicePoolReapReport` with completed leases,
released allocations/bytes, and pending leases/events.

## 10. Scope boundary

Implemented in this step:
- DeviceLease acquisition and close;
- per-allocation multiple-lease tracking;
- CUDA Event wrapper and per-stream event recording;
- multi-stream event waiting;
- deferred allocation release and explicit reaping;
- safe fallback synchronization if event recording fails;
- failure, concurrency and idempotency tests.

Not implemented in this step:
- PageVersion-to-DeviceBuffer residency mapping;
- automatic PageLease-to-DeviceLease conversion;
- pinned Host staging and asynchronous H2D/D2H transfer APIs;
- transfer batching;
- GPU streaming or kernel scheduling;
- background event polling.

Those belong to Step 2.6 and later.
