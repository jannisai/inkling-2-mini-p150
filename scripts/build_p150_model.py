#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Create a self-contained P150 conversion locally. No network access or publication."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from scripts.pack_bfp4 import assemble
from tt.bfp4_pack import digest, fields, require

SHARD = "model-00001-of-00001.safetensors"
INDEX = "model.safetensors.index.json"
FILES = (SHARD, INDEX, "mtp.safetensors", "config.json", "tokenizer.json")
BASE = "thinkingmachines/Inkling-2-Mini"
REV = (run.RELEASE / "revision").read_text().strip()


def metadata(f):
    n = int.from_bytes(f.read(8), "little")
    require(0 < n <= 16 << 20, "invalid header length")
    return json.loads(f.read(n), object_pairs_hook=fields), n + 8


def transfer(src, dest, length):
    require(length >= 0, "backwards tensor range")
    h = hashlib.sha256()
    while length:
        block = src.read(min(length, 8 << 20))
        require(bool(block), "truncated tensor")
        h.update(block)
        if dest is not None:
            dest.write(block)
        length -= len(block)
    return h.hexdigest()


def trim(source, index, directory):
    """Preserve each non-expert tensor byte for byte, using only small I/O buffers."""
    old_map = json.loads(index.read_bytes(), object_pairs_hook=fields)["weight_map"]
    target = directory / SHARD
    with source.open("rb") as src:
        head, start = metadata(src)
        meta = head.pop("__metadata__")
        require(set(old_map) == set(head) and set(old_map.values()) == {SHARD}, "unexpected source index")
        keep = {"__metadata__": dict(meta, base_model=BASE, revision=REV,
                modification="P150 conversion. Expert data moved to native BFP4 tensors. Other values unchanged.")}
        offset = 0
        prior_end = 0
        for key in sorted(head, key=lambda x: head[x]["data_offsets"][0]):
            left, right = head[key]["data_offsets"]
            require(left == prior_end and right > left, "non-contiguous source tensor file")
            prior_end = right
            if ".mlp.experts." in key:
                continue
            require(key.startswith(("model.llm.", "model.visual.")), f"unrecognized field {key}")
            keep[key] = dict(head[key], data_offsets=[offset, offset + right - left])
            offset += right - left
        require(prior_end + start == source.stat().st_size, "unexpected trailing data")
        require(len(head) == 1244 and len(keep)-1 == 1068 and offset == 3855406080, "wrong base checkpoint")
        raw = json.dumps(keep, separators=(",", ":"), sort_keys=True).encode()
        raw += b" " * (-len(raw) % 8)
        hashes = {}
        with target.open("xb") as dest:
            dest.write(len(raw).to_bytes(8, "little"))
            dest.write(raw)
            for key in keep:
                if key == "__metadata__":
                    continue
                left, right = head[key]["data_offsets"]
                src.seek(start + left)
                hashes[key] = transfer(src, dest, right - left)
    with target.open("rb") as restored:
        new, base = metadata(restored)
        require(new == keep and target.stat().st_size == base + offset, "wrong output header")
        for key, expected in hashes.items():
            left, right = new[key]["data_offsets"]
            restored.seek(base + left)
            require(transfer(restored, None, right - left) == expected, f"changed values in {key}")
    mapping = {
        "metadata": {
            "total_size": offset,
            "modification": "P150 conversion. Expert weights and scale data replaced by native BFP4 tensors outside this index.",
            "base_revision": REV,
        },
        "weight_map": {k: SHARD for k in hashes},
    }
    (directory / INDEX).write_text(json.dumps(mapping, sort_keys=True, indent=2) + "\n")
    print(f"Checked {len(hashes)} retained tensors ({offset:,} bytes). Removed {len(head)-len(hashes)} expert arrays.")


def make(weights, experts, attention, output):
    output = output.absolute()
    require(not output.exists() and not output.is_symlink(), f"output already exists: {output}")
    require(not any(c in str(output) for c in ",\r\n"), "invalid destination name")
    files = run.verify(weights)
    require(set(files) == set(FILES), "incomplete checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".inkling-p150-") as tmp:
        bundle = Path(tmp) / "bundle"
        base = bundle / "runtime"
        base.mkdir(parents=True)
        for name in FILES[2:]:
            shutil.copyfile(files[name], base / name)
            require(digest(base / name) == run.manifest()[name], f"{name} changed during assembly")
        trim(files[SHARD], files[INDEX], base)
        assemble(experts, attention, bundle / "native")
        shutil.copyfile(run.ROOT / "licenses" / "Apache-2.0.txt", bundle / "LICENSE")
        (bundle / "NOTICE").write_text(
            "Inkling-2-Mini for Tenstorrent P150a\n\n"
            f"Source model by Thinking Machines Lab, {BASE} at {REV}.\n"
            "https://huggingface.co/thinkingmachines/Inkling-2-Mini\n"
            "The original model is distributed under Apache License 2.0. See LICENSE.\n"
            "The publisher's Model Acceptable Use Policy covers modified versions.\n"
            "https://thinkingmachines.ai/model-acceptable-use-policy/\n\n"
            "This is an independent hardware conversion. Changes to the supplied files are listed below.\n"
            "native/*.tensorbin and native/pack.json contain the fitted TTNN BFP4_B expert and decode Q/K/V weights and their index.\n"
            f"runtime/{SHARD} and runtime/{INDEX} omit the original expert tensors and their scale data. "
            "The 1,068 retained tensors, including the vision tower and original prefill projections, are byte-identical.\n"
            "runtime/config.json, runtime/mtp.safetensors and runtime/tokenizer.json are unchanged.\n"
        )
        media = [f"runtime/{name}" for name in FILES] + ["native/pack.json"]
        checksums = {path: digest(bundle / path) for path in media}
        data = "".join(f"{h}  {name}\n" for name,h in sorted(checksums.items()))
        (bundle / "model.sha256").write_text(data)
        print("Pin this model.sha256 digest in the matching runtime:", digest(bundle / "model.sha256"))
        (bundle / ".gitattributes").write_text(
            "*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
            "*.tensorbin filter=lfs diff=lfs merge=lfs -text\n"
        )
        print("Model payload bytes", sum(f.stat().st_size for p in (bundle/"native",base) for f in p.iterdir()))
        require(not output.exists() and not output.is_symlink(), f"destination appeared: {output}")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--experts", type=Path, required=True)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        make(args.weights, args.experts, args.attention, args.output)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Conversion pack rejected: {exc}\n")
