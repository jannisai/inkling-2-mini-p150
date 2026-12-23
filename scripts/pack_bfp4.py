#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Assemble a checked pack from the native files produced by the offline fitter.

Copy only the two expert tensors and three decode projections per layer.
Check the source manifests and hashes on the way in. Never overwrite an
existing directory. The optional destination holds derived model weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from tt.bfp4_pack import (
    FORMAT, LAYERS, Pack, check_hash, digest, fields, require,
)


def load(path):
    require(path.is_file() and not path.is_symlink(), f"missing regular file {path}")
    meta = json.loads(path.read_bytes(), object_pairs_hook=fields)
    require(isinstance(meta, dict) and meta.get("version") == 1, f"invalid fitter manifest {path}")
    return meta


def entries(experts, attention):
    for i in range(LAYERS):
        folder = experts / f"layer-{i:02}"
        exp = load(folder / "manifest.json")
        require(exp.get("dtype") == "BFLOAT4_B", f"wrong expert format at layer {i}")
        for role in ("gate_up", "down"):
            meta = dict(sha256=check_hash(exp["files"][role]), source=check_hash(exp["source"]))
            yield f"{i:02}-{role}", folder / f"{role}.tensorbin", meta
        proj = load(attention / f"{i:02}.json")
        require(proj.get("layer") == i and proj.get("format") == "bfp4", f"wrong projection file for {i}")
        for part in ("q", "k", "v"):
            m = proj["weights"][part]
            expected_shape = [6560 if part == "q" else 1024, 2304]
            require(m.get("shape") == expected_shape and m.get("strip") == 4, f"wrong {part} geometry at {i}")
            meta = dict(sha256=check_hash(m["file"]), source=check_hash(m["source"]), shape=m["shape"], strip=4)
            key = f"{i:02}-{part}"
            yield key, attention / f"{key}.tensorbin", meta


def copy_checked(source, target, meta):
    require(source.is_file() and not source.is_symlink(), f"invalid input {source}")
    h = hashlib.sha256()
    with source.open("rb") as src, target.open("xb") as dst:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            dst.write(chunk)
            h.update(chunk)
    require(h.hexdigest() == meta["sha256"], f"fitter digest mismatch for {source}")
    require(digest(target) == meta["sha256"], f"copy changed {source}")
    return dict(meta, bytes=target.stat().st_size)


def assemble(experts, attention, output):
    output = output.absolute()
    require(not output.exists() and not output.is_symlink(), f"{output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    require(not any(c in str(output) for c in ",\r\n"), "invalid destination name")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".inkling-pack-") as tmp:
        folder = Path(tmp) / "ready"
        folder.mkdir(mode=0o755)
        tensors = {}
        for key, path, meta in entries(experts, attention):
            tensors[key] = copy_checked(path, folder / f"{key}.tensorbin", meta)
            if key.endswith("-v"):
                print(f"Checked layer {key[:2]}", flush=True)
        index = dict(format=FORMAT, checkpoint=run.manifest(), tensors=tensors)
        (folder / "pack.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        pack = Pack(folder, manifest=run.manifest())
        require(not output.exists() and not output.is_symlink(), f"{output} already exists")
        folder.rename(output)
    print(f"Packed {len(tensors)} tensors, {sum(m['bytes'] for m in tensors.values()):,} bytes")
    print(f"pack.json SHA-256 {pack.sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=Path, required=True)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        assemble(args.experts, args.attention, args.output)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Pack rejected: {exc}\n")
