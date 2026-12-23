# SPDX-License-Identifier: MIT
"""Read a local Inkling P150 BFP4 weight pack, or keep the default conversion.

This module also runs on the launcher host without torch or TTNN.
Only use TTNN tensor files generated locally or supplied by a trusted source.
"""
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

FORMAT = "inkling-p150-bfp4-v1"
ENV = "INKLING_BFP4_INDEX"
MOUNT = "/opt/inkling/bfp4"
LABEL = "io.jannisai.inkling.weight-pack"
PARTS = ("gate_up", "down", "q", "k", "v")
LAYERS = 24
NAMES = {f"{layer:02}-{part}" for layer in range(LAYERS) for part in PARTS}
# Pinned fingerprints of the original compressed experts (including
# scales) and the reconstructed float32 Q bundle, K and V in layer order.
EXPERT_SOURCES = "73daef10f39c842ac0e3724fd330d24b81966360ff4bb09618a9d491b32b1470"
QKV_SOURCES = "6155f3a6cc4e70794be9e01b8bbcbe82ec16a3e14cb7762109cc93f435e04c8c"


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(f"{FORMAT}: {message}")


def check_hash(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def fingerprint(seq):
    return hashlib.sha256("".join(map(check_hash, seq)).encode()).hexdigest()


def fields(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate field {key}")
        result[key] = value
    return result


class Pack:
    def __init__(self, path, *, manifest=None, expected=None):
        self.root = Path(path).resolve(strict=True)
        require(not any(c in str(self.root) for c in ",\r\n"), "invalid mount path")
        index = self.root / "pack.json"
        require(not index.is_symlink() and index.is_file() and index.stat().st_size <= 256 * 1024, "bad index")
        raw = index.read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        if expected is not None:
            require(self.sha == check_hash(expected), "index changed after launch")
        data = json.loads(raw, object_pairs_hook=fields)
        require(isinstance(data, dict) and data.get("format") == FORMAT, "wrong pack version")
        if manifest is not None:
            require(data.get("checkpoint") == manifest, "wrong checkpoint")
        tensors = self.tensors = data.get("tensors")
        require(isinstance(tensors, dict) and set(tensors) == NAMES, "need exactly 120 named tensors")
        require({p.name for p in self.root.iterdir()} == {"pack.json"} | {n + ".tensorbin" for n in NAMES},
                "use a dedicated directory containing only the weight pack")
        for key, meta in tensors.items():
            require(isinstance(meta, dict), f"bad entry {key}")
            check_hash(meta.get("sha256"))
            check_hash(meta.get("source"))
            p = self.path(key)
            require(type(meta.get("bytes")) is int and meta["bytes"] > 0 and p.stat().st_size == meta["bytes"],
                    f"size mismatch for {key}")
        for i in range(LAYERS):
            require(tensors[f"{i:02}-gate_up"]["source"] == tensors[f"{i:02}-down"]["source"],
                    f"inconsistent expert layer {i}")
        require(fingerprint(tensors[f"{i:02}-down"]["source"] for i in range(LAYERS)) == EXPERT_SOURCES,
                "unexpected original experts")
        require(fingerprint(tensors[f"{i:02}-{k}"]["source"] for i in range(LAYERS) for k in "qkv")
                == QKV_SOURCES, "unexpected original QKV")
        self.used = set()

    def path(self, key):
        require(key in NAMES, "invalid weight identifier")
        file = self.root / (key + ".tensorbin")
        require(not file.is_symlink() and file.is_file(), f"expected a regular file for {key}")
        return file

    def checked(self, key):
        file = self.path(key)
        require(digest(file) == self.tensors[key]["sha256"], f"checksum mismatch for {key}")
        return file

    def load(self, key, device, dtype):
        import ttnn

        require(dtype == ttnn.bfloat4_b, "requires BFP4_B")
        tensor = ttnn.load_tensor(str(self.checked(key)), device=device)
        require(tensor.dtype == dtype and tensor.layout == ttnn.TILE_LAYOUT and
                tensor.memory_config() == ttnn.DRAM_MEMORY_CONFIG, f"wrong layout for {key}")
        self.used.add(key)
        return tensor

    def expert(self, layer, part, expected, device, dtype):
        key = f"{layer:02}-{part}"
        tensor = self.load(key, device, dtype)
        require(tuple(tensor.shape) == expected, f"wrong dimensions for {key}")
        return tensor

    def projection(self, layer, part, strip, source, device):
        import ttnn
        from .kernels.dense_stream import Packed

        key = f"{layer:02}-{part}"
        meta = self.tensors[key]
        require(meta.get("strip") == strip and meta.get("shape") == list(source.shape), f"wrong shape for {key}")
        raw = source.detach().cpu().float().contiguous().numpy()
        require(hashlib.sha256(memoryview(raw)).hexdigest() == meta["source"], f"wrong QKV source for {key}")
        weight = Packed(self.load(key, device, ttnn.bfloat4_b), source.shape[0], strip)
        require(weight.k == source.shape[1] and weight.banks == 8, f"wrong bank geometry for {key}")
        return weight

    def complete(self):
        # The existing vision profile keeps its BFP8 projections from the base file.
        vision = os.getenv("INKLING_IMAGES") == "1"
        expected = {key for key in NAMES if key.endswith(("-down", "-gate_up"))} if vision else NAMES
        require(self.used == expected, f"unexpected weight selection {sorted(expected ^ self.used)}")
        print(f"[inkling] loaded 48 expert and {0 if vision else 72} decode projection tensors "
              f"from BFP4 pack {self.sha}", flush=True)


@lru_cache(maxsize=1)
def active_pack():
    if ENV not in os.environ:
        return None
    return Pack(MOUNT, expected=os.environ[ENV])


def standalone(root, *, expected, manifest):
    """Verify all five runtime files and authenticate the native tensor index."""
    root = Path(root).resolve(strict=True)
    file = root / "model.sha256"
    require(not file.is_symlink() and file.is_file() and file.stat().st_size <= 4096, "invalid model manifest")
    raw = file.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == check_hash(expected), "unrecognized model digest")
    entries = {}
    for line in raw.decode().splitlines():
        sha, name = line.split()
        require(name not in entries, "duplicate entry in model manifest")
        entries[name] = check_hash(sha)
    required = {f"runtime/{name}" for name in manifest} | {"native/pack.json"}
    require(required == set(entries), "expected the pinned runtime files and one native index")
    result = {}
    for name in sorted(required):
        path = root / name
        require(not path.is_symlink() and path.is_file() and path.resolve() == path, f"missing regular file {name}")
        require(not any(c in str(path) for c in ",\r\n"), "invalid mount path")
        require(digest(path) == entries[name], f"checksum mismatch for {name}")
        if name.startswith("runtime/"):
            if path.name in ("config.json", "mtp.safetensors", "tokenizer.json"):
                require(entries[name] == manifest[path.name], f"wrong source file {name}")
            result[path.name] = path
    return result, entries["native/pack.json"]
