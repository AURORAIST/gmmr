"""Deterministic ASGI body/tail cancellation and worker retirement ordering."""

import asyncio
import json
import unittest
from types import SimpleNamespace

from memt_sglang.runtime.metrics import RuntimeMetrics
from memt_sglang.runtime.server.admission import MemoryRequestMiddleware
from memt_sglang.runtime.server.sse import SSEDecoder, event


class Service:
    def __init__(self):
        self.finish_calls = []
        self.finish_entered = asyncio.Event()
        self.fence = asyncio.Event()
        self.fence.set()
        self.finish_error = None
        self.http_metrics = RuntimeMetrics()
        self.http_cleanup_tasks = set()

    def native_stream_incremental(self):
        return False

    async def finish(self, request, internal, state, **kwargs):
        self.finish_calls.append(kwargs)
        self.finish_entered.set()
        await self.fence.wait()
        if self.finish_error is not None:
            raise self.finish_error


class StreamLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.request = SimpleNamespace(
            session="session", rid="public-query", operation="query"
        )
        self.internal = SimpleNamespace(rid="internal-query")
        self.state = SimpleNamespace()
        self.service = Service()
        self.messages = []

    def native(self, *, tail=None, before_body=None):
        async def app(scope, receive, send):
            if before_body is not None:
                await before_body()
            await send(dict(type="http.response.start", status=200, headers=[]))
            for count in [1, 2]:
                result = dict(
                    text="x" * count,
                    output_ids=[1] * count,
                    meta_info=dict(
                        id=self.internal.rid,
                        completion_tokens=count,
                        finish_reason=None,
                    ),
                )
                await send(
                    dict(type="http.response.body", body=event(result), more_body=True)
                )
            terminal = dict(
                text="xx",
                output_ids=[1, 1],
                meta_info=dict(
                    id=self.internal.rid,
                    completion_tokens=2,
                    finish_reason=dict(type="length", length=2),
                ),
            )
            await send(
                dict(
                    type="http.response.body",
                    body=event(terminal) + event("[DONE]"),
                    more_body=True,
                )
            )
            await send(dict(type="http.response.body", body=b"", more_body=False))
            if tail is not None:
                await tail()

        return app

    async def receive(self):
        await asyncio.Event().wait()

    async def send(self, message):
        self.messages.append(message)

    async def call(self, app):
        middleware = MemoryRequestMiddleware(app, service=self.service)
        await middleware._stream(
            {}, self.receive, self.send, self.request, self.internal, self.state
        )
        await asyncio.sleep(0)
        return middleware

    def data(self):
        decoder = SSEDecoder()
        values = [
            value
            for message in self.messages
            if message["type"] == "http.response.body"
            for value in decoder.feed(message.get("body", b""))
        ]
        decoder.finish()
        return values

    async def test_completed_body_survives_native_tail_cancellation(self):
        async def cancelled():
            raise asyncio.CancelledError("native background tail cancelled")

        await self.call(self.native(tail=cancelled))
        self.assertEqual(self.data()[-1], "[DONE]")
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertTrue(self.service.finish_calls[0]["success"])

    async def test_completed_body_survives_native_tail_exception(self):
        async def failed():
            raise RuntimeError("native background tail failed")

        await self.call(self.native(tail=failed))
        self.assertEqual(self.data()[-1], "[DONE]")
        self.assertTrue(self.service.finish_calls[0]["success"])

    async def test_native_cancellation_before_body_is_a_failure_response(self):
        async def cancelled():
            raise asyncio.CancelledError("native generation cancelled")

        await self.call(self.native(before_body=cancelled))
        self.assertGreaterEqual(self.messages[0]["status"], 500)
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertFalse(self.service.finish_calls[0]["success"])

    async def test_acknowledgement_waits_for_worker_fence_not_background_tail(self):
        tail_gate = asyncio.Event()
        self.service.fence.clear()
        middleware = MemoryRequestMiddleware(
            self.native(tail=tail_gate.wait), service=self.service
        )
        task = asyncio.create_task(
            middleware._stream(
                {}, self.receive, self.send, self.request, self.internal, self.state
            )
        )
        await self.service.finish_entered.wait()
        self.assertNotIn("[DONE]", self.data())
        self.service.fence.set()
        await task
        self.assertEqual(self.data()[-1], "[DONE]")
        self.assertTrue(middleware._cleanup_tasks)
        tail_gate.set()
        await asyncio.gather(*middleware._cleanup_tasks)
        await asyncio.sleep(0)
        self.assertFalse(middleware._cleanup_tasks)

    async def test_native_cancel_after_headers_sends_error_and_retires_once(self):
        async def app(scope, receive, send):
            await send(dict(type="http.response.start", status=200, headers=[]))
            raise asyncio.CancelledError("cancelled while generating")

        middleware = await self.call(app)
        self.assertEqual(self.messages[0]["status"], 200)
        self.assertNotIn("[DONE]", self.data())
        self.assertIn("error", json.loads(self.data()[-1]))
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertFalse(self.service.finish_calls[0]["success"])
        self.assertFalse(middleware._cleanup_tasks)

    async def test_socket_disconnect_is_distinct_from_caller_task_cancellation(self):
        async def receive():
            return dict(type="http.disconnect")

        async def app(scope, receive, send):
            await receive()
            await receive()

        middleware = MemoryRequestMiddleware(app, service=self.service)
        await middleware._stream(
            {}, receive, self.send, self.request, self.internal, self.state
        )
        counters = self.service.http_metrics.counters()
        self.assertEqual(
            counters['memt_http_lifecycle_events_total{event="client_disconnected"}'], 1
        )
        self.assertNotIn(
            'memt_http_lifecycle_events_total{event="caller_cancelled"}', counters
        )
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertFalse(self.service.finish_calls[0]["success"])

    async def test_body_without_done_cannot_be_acknowledged(self):
        async def app(scope, receive, send):
            await send(dict(type="http.response.start", status=200, headers=[]))
            result = dict(
                text="x",
                output_ids=[1],
                meta_info=dict(
                    id=self.internal.rid,
                    finish_reason=dict(type="length"),
                    completion_tokens=1,
                ),
            )
            await send(
                dict(type="http.response.body", body=event(result), more_body=False)
            )

        await self.call(app)
        self.assertNotIn("[DONE]", self.data())
        self.assertFalse(self.service.finish_calls[0]["success"])

    async def test_done_without_body_end_cannot_be_acknowledged(self):
        original = self.native()

        async def app(scope, receive, send):
            async def without_end(message):
                if message["type"] == "http.response.body" and not message.get(
                    "more_body", False
                ):
                    return
                await send(message)

            await original(scope, receive, without_end)

        await self.call(app)
        self.assertNotIn("[DONE]", self.data())
        self.assertFalse(self.service.finish_calls[0]["success"])

    async def test_timeout_during_worker_fence_prevents_success_ack(self):
        self.service.finish_error = TimeoutError("worker acknowledgement unavailable")
        await self.call(self.native())
        self.assertNotIn("[DONE]", self.data())
        self.assertIn("error", json.loads(self.data()[-1]))
        self.assertEqual(len(self.service.finish_calls), 1)

    async def test_unexpected_worker_error_is_an_explicit_stream_failure(self):
        self.service.finish_error = RuntimeError("unexpected worker failure")
        await self.call(self.native())
        self.assertNotIn("[DONE]", self.data())
        self.assertIn("error", json.loads(self.data()[-1]))

    async def test_worker_child_cancellation_is_not_http_caller_cancellation(self):
        self.service.finish_error = asyncio.CancelledError(
            "worker retirement cancelled"
        )
        await self.call(self.native())
        self.assertNotIn("[DONE]", self.data())
        self.assertIn("error", json.loads(self.data()[-1]))
        self.assertTrue(self.state.uncertain)
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertNotIn(
            'memt_http_lifecycle_events_total{event="caller_cancelled_during_retirement"}',
            self.service.http_metrics.counters(),
        )

    async def test_caller_cancel_during_generation_still_fences_once(self):
        entered = asyncio.Event()

        async def app(scope, receive, send):
            await send(dict(type="http.response.start", status=200, headers=[]))
            entered.set()
            await asyncio.Event().wait()

        middleware = MemoryRequestMiddleware(app, service=self.service)
        task = asyncio.create_task(
            middleware._stream(
                {}, self.receive, self.send, self.request, self.internal, self.state
            )
        )
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertFalse(self.service.finish_calls[0]["success"])
        self.assertFalse(middleware._cleanup_tasks)
        self.assertNotIn("[DONE]", self.data())

    async def test_caller_cancel_during_retirement_does_not_cancel_worker_fence(self):
        self.service.fence.clear()
        middleware = MemoryRequestMiddleware(self.native(), service=self.service)
        task = asyncio.create_task(
            middleware._stream(
                {}, self.receive, self.send, self.request, self.internal, self.state
            )
        )
        await self.service.finish_entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertTrue(middleware._cleanup_tasks)
        self.assertTrue(all(not task.cancelled() for task in middleware._cleanup_tasks))
        self.service.fence.set()
        await asyncio.gather(*middleware._cleanup_tasks)
        await asyncio.sleep(0)
        self.assertFalse(middleware._cleanup_tasks)
        self.assertNotIn("[DONE]", self.data())

    async def test_disconnect_while_sending_ack_keeps_completed_retirement(self):
        async def failed_send(message):
            if b"[DONE]" in message.get("body", b""):
                raise OSError("client disconnected")
            self.messages.append(message)

        middleware = MemoryRequestMiddleware(self.native(), service=self.service)
        with self.assertRaises(OSError):
            await middleware._stream(
                {}, self.receive, failed_send, self.request, self.internal, self.state
            )
        await asyncio.sleep(0)
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertTrue(self.service.finish_calls[0]["success"])
        self.assertFalse(middleware._cleanup_tasks)
        counters = self.service.http_metrics.counters()
        self.assertEqual(
            counters['memt_http_lifecycle_events_total{event="retired"}'], 1
        )
        self.assertEqual(
            counters['memt_http_lifecycle_events_total{event="ack_send_failed"}'], 1
        )

    async def test_late_tail_error_is_observed_without_changing_ack(self):
        gate = asyncio.Event()

        async def failed():
            await gate.wait()
            raise RuntimeError("late native cleanup failure")

        middleware = await self.call(self.native(tail=failed))
        self.assertEqual(self.data()[-1], "[DONE]")
        gate.set()
        await asyncio.gather(*middleware._cleanup_tasks, return_exceptions=True)
        await asyncio.sleep(0)
        self.assertFalse(middleware._cleanup_tasks)
        self.assertEqual(len(self.service.finish_calls), 1)
        self.assertEqual(
            self.service.http_metrics.counters()[
                'memt_http_lifecycle_events_total{event="native_tail_failed"}'
            ],
            1,
        )

    async def test_real_starlette_background_cancellation_both_asgi_versions(self):
        from starlette.background import BackgroundTask
        from starlette.responses import StreamingResponse

        async def cancelled():
            raise asyncio.CancelledError("native background cancellation")

        for spec in ["2.3", "2.4"]:
            with self.subTest(asgi_spec=spec):
                self.messages = []

                async def body():
                    yield event(
                        dict(
                            text="x",
                            output_ids=[1],
                            meta_info=dict(
                                id=self.internal.rid,
                                completion_tokens=1,
                                finish_reason=dict(type="length"),
                            ),
                        )
                    )
                    yield event("[DONE]")

                app = StreamingResponse(body(), background=BackgroundTask(cancelled))
                middleware = MemoryRequestMiddleware(app, service=self.service)
                await middleware._stream(
                    dict(type="http", asgi=dict(spec_version=spec)),
                    self.receive,
                    self.send,
                    self.request,
                    self.internal,
                    self.state,
                )
                self.assertEqual(self.data()[-1], "[DONE]")
