# SPDX-License-Identifier: MIT
import asyncio
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "stream_keepalive", Path(__file__).resolve().parents[1] / "tt" / "stream_keepalive.py")
stream_keepalive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stream_keepalive)

START = {"type": "http.response.start", "status": 200,
         "headers": [(b"Content-Type", b"text/event-stream; charset=utf-8")]}
END = {"type": "http.response.body", "more_body": False, "body": b"data: [DONE]\n\n"}
CHAT = {"type": "http", "method": "POST"}


def test_only_comments_before_the_first_event():
    async def run():
        events = []
        first = asyncio.Event()
        ping_pending = asyncio.Event()
        sent = asyncio.Event()

        async def send(message):
            if message.get("body", b"").startswith(b":"):
                ping_pending.set()
                await asyncio.sleep(.01)
                assert not sent.is_set()
                first.set()
            else:
                if message is not START:
                    assert first.is_set()
                    sent.set()
            events.append(message)

        async def app(scope, receive, output):
            await output(START)
            await asyncio.wait_for(ping_pending.wait(), 1)
            await output({"type": "http.response.body", "more_body": True, "body": b"data: 7\n\n"})
            await asyncio.sleep(.015)
            await output(END)

        middleware = stream_keepalive.FirstEventKeepAlive(app)
        middleware.interval = .002
        await middleware(CHAT, None, send)
        assert events[0] == START and events[-1] == END
        assert [x["body"] for x in events[1:]] == [b": prefill\n\n", b"data: 7\n\n", END["body"]]
        assert all(m["more_body"] for m in events[1:-1])
    asyncio.run(run())


@pytest.mark.parametrize("scope,overrides", [
    ({"type": "websocket"}, {}),
    ({"type": "http", "method": "GET"}, {}),
    (CHAT, {"status": 403}),
    (CHAT, {"headers": [(b"content-type", b"application/json")]}),
    (CHAT, {"headers": START["headers"] + [(b"content-length", b"25")]}),
    (CHAT, {"headers": START["headers"] + [(b"content-encoding", b"gzip")]}),
])
def test_other_responses_unchanged(scope, overrides):
    async def run():
        out = []
        start = {**START, **overrides}

        async def send(message):
            out.append(message)

        async def app(scope, receive, output):
            await output(start)
            await asyncio.sleep(.01)
            await output(END)

        middleware = stream_keepalive.FirstEventKeepAlive(app)
        middleware.interval = .001
        await middleware(scope, None, send)
        assert out == [start, END]
    asyncio.run(run())


def test_error_and_disconnect_leave_no_writer():
    async def run():
        async def app(scope, receive, output):
            await output(START)
            raise ConnectionResetError

        async def send(message):
            assert message is START

        before = set(asyncio.all_tasks())
        with pytest.raises(ConnectionResetError):
            await stream_keepalive.FirstEventKeepAlive(app)(CHAT, None, send)
        assert set(asyncio.all_tasks()) == before
    asyncio.run(run())
