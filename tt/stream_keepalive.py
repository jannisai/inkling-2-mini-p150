# SPDX-License-Identifier: MIT
"""Optional ASGI keepalive for very long streaming prefills on one P150."""

import asyncio


class FirstEventKeepAlive:
    """Emit SSE comments while waiting for the first bytes from vLLM.

    A large prompt can take longer than an HTTP client's idle read timeout.
    Comments have no data field. Chat clients still wait for the real first
    token and measure the complete prefill interval.
    """

    interval = 90.0

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        waiting = asyncio.Event()
        task = None

        async def ping():
            while True:
                try:
                    await asyncio.wait_for(waiting.wait(), self.interval)
                    return
                except asyncio.TimeoutError:
                    if not waiting.is_set():
                        await send({"type": "http.response.body", "body": b": prefill\n\n",
                                    "more_body": True})

        async def output(message):
            nonlocal task
            if message["type"] == "http.response.start":
                await send(message)
                headers = {k.lower(): v.lower() for k, v in message.get("headers", [])}
                if (message["status"] == 200 and
                        headers.get(b"content-type", b"").split(b";", 1)[0].strip() == b"text/event-stream"
                        and b"content-length" not in headers and b"content-encoding" not in headers):
                    task = asyncio.create_task(ping())
                return
            if task is not None:
                # Finish a pending write before sending bytes from the app.
                waiting.set()
                await task
                task = None
            await send(message)

        try:
            return await self.app(scope, receive, output)
        finally:
            if task is not None:
                waiting.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
