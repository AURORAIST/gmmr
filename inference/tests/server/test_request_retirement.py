"""Real worker receipts and frontend leases across lost HTTP acknowledgements."""

import asyncio
import json
import unittest

from memt_sglang.protocol import MemoryRequest, ReceiptStatus, SessionError
from memt_sglang.runtime.server.admission import MemoryRequestMiddleware
from memt_sglang.runtime.server.service import Session, SessionService
from memt_sglang.runtime.session.worker_sessions import WorkerSessions
from tests.fixtures.state_fixtures import pool


class RequestRetirementTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = WorkerSessions(pool())
        self.state = Session(rank=0, token="lease", expires=float("inf"))
        self.worker.create("a", incarnation=self.state.incarnation)
        self.calls = []
        self.fail_fence = False
        owner = self

        class Channel:
            async def call(self, rank, action, **args):
                owner.calls.append(action)
                if action == "prepare":
                    owner.worker.prepare(
                        args["request_id"],
                        args.get("transaction"),
                        receipt=args.get("receipt"),
                    )
                elif action == "fence":
                    if owner.fail_fence:
                        raise OSError("worker fence transport lost")
                    owner.worker.fence(args["session"], args.get("request_id"))
                elif action == "publish":
                    owner.worker.publish(args["session"], args["transaction"])
                else:
                    raise AssertionError(action)
                return owner.worker.status(args["session"])

        self.service = SessionService(
            lambda: Channel(),
            dict(
                chunk_tokens=64,
                max_prefill_tokens=72,
                memt_runtime=dict(
                    max_sessions_per_rank=3,
                    max_inflight_commits_per_rank=2,
                    min_kv_tokens=1,
                ),
            ),
            dp_size=1,
        )
        self.service.sessions["a"] = self.state
        self.published = self.worker.sessions["a"]

    async def asyncTearDown(self):
        self.worker.reset("a", close=True)

    async def test_disconnected_commit_before_forward_cannot_publish(self):
        await self.disconnected_commit(applied=False)
        self.assertEqual(
            self.worker.transactions["a"].receipts["receipt"], ReceiptStatus.ABORTED
        )
        with self.assertRaises(SessionError):
            self.worker.publish("a", "t")
        self.assertEqual(self.worker.sessions["a"], self.published)

    async def test_lost_ack_after_apply_keeps_private_candidate_and_replay_receipt(
        self,
    ):
        await self.disconnected_commit(applied=True)
        candidate = self.worker.transactions["a"].candidate
        self.assertEqual(self.worker.sessions["a"], self.published)
        self.assertEqual(
            self.worker.transactions["a"].receipts["receipt"], ReceiptStatus.APPLIED
        )
        version = self.worker.states.resolve(candidate).content_version
        request, internal, state, forwarded = await self.service.prepare(self.payload)
        self.assertTrue(self.worker.requests[internal.rid].complete)
        terminal = dict(
            meta_info=dict(id=internal.rid, finish_reason=dict(type="length"))
        )
        await self.service.finish(
            request, internal, state, success=True, result=terminal
        )
        self.assertEqual(self.worker.states.resolve(candidate).content_version, version)
        self.assertEqual(self.worker.sessions["a"], self.published)
        self.assertFalse(self.worker.requests)
        self.worker.publish("a", "t")
        self.assertEqual(self.worker.sessions["a"], candidate)

    async def disconnected_commit(self, *, applied):
        self.worker.begin("a", "t")
        request = MemoryRequest("a", "commit", "receipt", length=1)
        self.payload = dict(
            rid=request.rid,
            input_ids=[1],
            memt_lease="lease",
            memt_transaction="t",
            stream=False,
            sampling_params=dict(temperature=0, max_new_tokens=0),
        )
        received = False
        body_captured = asyncio.Event()

        async def receive():
            nonlocal received
            if not received:
                received = True
                return dict(
                    type="http.request",
                    body=json.dumps(self.payload).encode(),
                    more_body=False,
                )
            await asyncio.Event().wait()

        messages = []

        async def send(message):
            messages.append(message)

        async def native(scope, receive, send):
            forwarded = json.loads((await receive())["body"])
            if applied:
                self.worker.advance(forwarded["rid"], 1)
                await send(dict(type="http.response.start", status=200, headers=[]))
                await send(
                    dict(
                        type="http.response.body",
                        body=json.dumps(
                            dict(
                                meta_info=dict(
                                    id=forwarded["rid"],
                                    finish_reason=dict(type="length"),
                                )
                            )
                        ).encode(),
                        more_body=False,
                    )
                )
            body_captured.set()
            await asyncio.Event().wait()

        middleware = MemoryRequestMiddleware(native, service=self.service)
        task = asyncio.create_task(
            middleware(
                dict(type="http", method="POST", path="/generate", headers=[]),
                receive,
                send,
            )
        )
        await body_captured.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        self.assertEqual(messages, [])
        self.assertEqual(self.calls.count("fence"), 1)
        self.assertFalse(self.worker.requests)
        self.assertFalse(self.state.busy)
        self.assertFalse(middleware._cleanup_tasks)
        self.assertEqual(self.worker.sessions["a"], self.published)

    async def test_lost_worker_fence_marks_session_uncertain_until_recovery(self):
        payload = dict(
            rid=MemoryRequest("a", "query", "query").rid,
            input_ids=[1],
            memt_lease="lease",
            sampling_params=dict(temperature=0, max_new_tokens=1),
        )
        request, internal, state, _ = await self.service.prepare(payload)
        self.fail_fence = True
        with self.assertRaises(OSError):
            await self.service.finish(request, internal, state, success=False)
        self.assertTrue(state.uncertain)
        self.assertFalse(state.busy)
        with self.assertRaises(SessionError):
            await self.service.prepare(payload)
        self.fail_fence = False
        await self.service._recover(state, "a")
        self.assertFalse(state.uncertain)
        self.assertFalse(self.worker.requests)
