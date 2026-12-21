#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check model registration, chat, tool parsing, and independent simultaneous requests."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
import struct
import time
import zlib
import urllib.error
import urllib.request

MODEL = "inkling-2-mini"


def call(url, payload=None, *, timeout=300):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read(800).decode(errors='replace')}") from error


def chat(base, prompt, **kwargs):
    payload = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                   temperature=0, max_tokens=128, reasoning_effort="none")
    result = call(base + "/v1/chat/completions", {**payload, **kwargs})
    choice = result["choices"][0]
    if choice["finish_reason"] == "length":
        raise RuntimeError("Unexpected generation limit")
    return choice["message"]


def check_tool(base):
    tool = dict(type="function", function=dict(name="weather",
                description="Get the current weather for a city.",
                parameters=dict(type="object", properties={"city": {"type": "string"}}, required=["city"])))
    reply = chat(base, "What is the current weather in Berlin? Call the weather tool with city Berlin.",
                 tools=[tool], tool_choice="auto")
    calls = reply.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "weather":
        raise RuntimeError(f"Expected one weather call, got {reply}")
    args = json.loads(calls[0]["function"]["arguments"])
    if args.get("city") != "Berlin":
        raise RuntimeError(f"Unexpected tool arguments: {args}")
    print("PASS  tool call with city Berlin (no external tool executed)", flush=True)


def check_images(base):
    """Use two local RGB fixtures to check the tower and image identity."""
    def chunk(name, data):
        crc = zlib.crc32(name + data)
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", crc)

    def swatch(pixel):
        header = struct.pack(">IIBBBBB", 200, 200, 8, 2, 0, 0, 0)
        rows = (b"\x00" + bytes(pixel) * 200) * 200
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
        return "data:image/png;base64," + base64.b64encode(png).decode()

    for color, rgb in (("red", [255, 0, 0]), ("blue", [0, 0, 255])):
        prompt = [
            {"type": "image_url", "image_url": {"url": swatch(rgb)}},
            {"type": "text", "text": "Which color fills this image? Reply with one English word."},
        ]
        answer = (chat(base, prompt).get("content") or "").strip().lower().rstrip(".")
        if answer != color:
            raise RuntimeError(f"Expected {color}, got {answer!r}")
    print("PASS  two different image inputs identified in order", flush=True)


def check_requests(base, clients):
    barrier = Barrier(clients)

    def one(i):
        code = str(73001 + 137 * i)
        barrier.wait(timeout=30)
        reply = chat(base, f"Return only the five digits {code}. No other text or punctuation.")
        content = (reply.get("content") or "").strip()
        if content != code:
            raise RuntimeError(f"Request {i + 1} expected {code}, got {content!r}")

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=clients) as workers:
        list(workers.map(one, range(clients)))
    print(f"PASS  {clients} distinct replies in {time.monotonic()-start:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--images", action="store_true", help="also check a server with --profile vision")
    parser.add_argument("--clients", type=int, choices=range(1, 17), default=2)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    models = call(base + "/v1/models")["data"]
    if MODEL not in {entry["id"] for entry in models}:
        raise RuntimeError(f"{MODEL} missing from /v1/models")
    print(f"PASS  {MODEL} registered", flush=True)
    check_requests(base, 1)
    check_tool(base)
    if args.images:
        check_images(base)
    if args.clients > 1:
        check_requests(base, args.clients)


if __name__ == "__main__":
    main()
