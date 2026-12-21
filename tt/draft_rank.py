# SPDX-License-Identifier: MIT
"""Select a fixed set of draft token IDs. Target scoring remains full width."""
import json
from hashlib import sha256
from pathlib import Path


def shortlist(path, root, size, count):
    record = json.loads(Path(path).read_text())
    checksum = sha256((Path(root) / "tokenizer.json").read_bytes()).hexdigest()
    if record.get("tokenizer_sha256") != checksum or record.get("vocabulary") != size:
        raise ValueError("Draft ranking needs the same tokenizer and target vocabulary")
    ids = record["ids"][:count]
    if (len(ids) != count or not 0 < count < size or count % 32 or
            any(type(i) is not int or not 0 <= i < size for i in ids) or len(set(ids)) != count):
        raise ValueError("Expected a unique valid ID for every draft output")
    # Keep the ordinary tie-breaking order within the selected vocabulary.
    return sorted(ids)


def choose_tail(fixed, fallback, prompt, size):
    """Prefer frequent prompt IDs, then recent ones. Never look beyond this prompt."""
    from collections import Counter
    counts = Counter(t for t in reversed(prompt) if 0 <= t < size and t not in fixed)
    chosen = [t for t, _ in counts.most_common(len(fallback))]
    used = set(chosen)
    chosen.extend(t for t in fallback if t not in used)
    return tuple(sorted(chosen[:len(fallback)]))
