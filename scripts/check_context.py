#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check retrieval through the live HTTP server, including across chunk boundaries."""
import argparse
import random
import re
import time

from smoke import MODEL, call

RESERVE = 32


def build(encode, length, seed):
    rng = random.Random(seed)
    codes = [str(n) for n in rng.sample(range(100000, 1000000), 3)]
    prefix = encode(
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Read the survey archive. Three vaults have six-digit passkeys.\n"
    )
    end = encode(
        "\nList the passkeys for Orchid, Cedar, and Quartz in that order, separated by commas. "
        "Give just the three numbers.<|end_message|><|message_model|><|content_text|>"
    )
    entries = [
        encode(f"\nThe six-digit passkey for the {name} vault is {code}.\n")
        for name, code in zip(("Orchid", "Cedar", "Quartz"), codes)
    ]
    need = length - len(prefix) - len(end) - sum(map(len, entries))
    if need <= 0:
        raise ValueError("Selected length cannot hold the instructions and passkeys")
    # Send bounded tokenization jobs even for a million-token prompt.
    filler, i = [], 0
    while len(filler) < need:
        n = min(1024, 1 + (need - len(filler)) // 16)
        part = encode("".join(
            f"\nField record {j}: The survey team inspected the western trail and noted the weather."
            for j in range(i, i + n)
        ))
        if not part:
            raise RuntimeError("Server returned empty input IDs")
        filler.extend(part)
        i += n
    ids, last, positions = prefix.copy(), 0, []
    for fraction, entry in zip((0.05, 0.50, 0.95), entries):
        cut = int(fraction * need)
        ids.extend(filler[last:cut])
        positions.append(len(ids))
        ids.extend(entry)
        last = cut
    ids.extend(filler[last:need])
    ids.extend(end)
    if len(ids) != length:
        raise RuntimeError("Incorrect prompt length")
    return ids, codes, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=8192, help="exact input length, leave room for 32 output tokens")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--seed", type=int, default=4219)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    info = call(base + "/tokenize", {"model": MODEL, "prompt": "Survey"})
    limit = info["max_model_len"] - RESERVE
    if not 1024 <= args.tokens <= limit:
        parser.error(f"--tokens must be between 1024 and {limit}")

    def encode(text):
        return call(base + "/tokenize", dict(model=MODEL, prompt=text, add_special_tokens=False))["tokens"]

    ids, expected, positions = build(encode, args.tokens, args.seed)
    print(f"Sending {len(ids):,} input tokens, with records at {positions}", flush=True)
    start = time.monotonic()
    reply = call(base + "/v1/completions",
                 dict(model=MODEL, prompt=ids, max_tokens=RESERVE, temperature=0), timeout=3600)
    elapsed = time.monotonic() - start
    answer = reply["choices"][0]["text"].strip()
    print(f"Response after {elapsed:.2f} seconds: {answer!r}")
    if reply["usage"]["prompt_tokens"] != len(ids):
        raise SystemExit("Server did not process the requested prompt length")
    if re.findall(r"\b[0-9]{6}\b", answer) != expected:
        raise SystemExit(f"Retrieval failed. Expected {expected} in order.")
    print("PASS  all three records recovered in order")


if __name__ == "__main__":
    main()
