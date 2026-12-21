# SPDX-License-Identifier: MIT
"""Build a deterministic proposal vocabulary from the published tokenizer."""
import hashlib
import json
import sys
from pathlib import Path


def select(raw: bytes, count: int) -> dict:
    tokenizer = json.loads(raw)
    vocab = set(tokenizer["model"]["vocab"].values())
    specials = {token["id"] for token in tokenizer["added_tokens"]}
    all_ids = vocab | specials
    if all_ids != set(range(len(all_ids))):
        raise ValueError("Expected contiguous token ids")
    if not len(specials) <= count < len(all_ids) or count % 32:
        raise ValueError("Invalid draft vocabulary size")
    # Keep control tokens, then the earliest merge ranks. The target model
    # still scores its full vocabulary and can reject any proposal.
    ids = sorted(specials) + sorted(vocab - specials)[:count - len(specials)]
    return {
        "vocabulary": len(all_ids),
        "tokenizer_sha256": hashlib.sha256(raw).hexdigest(),
        "ids": ids,
    }


if __name__ == "__main__":
    src, dest, n = sys.argv[1:]
    Path(dest).write_text(json.dumps(select(Path(src).read_bytes(), int(n))))
