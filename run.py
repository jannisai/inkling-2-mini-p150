#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Launch the single-card Inkling server. Only five model files enter Docker."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "release"
HUGEPAGES = Path("/dev/hugepages-1G")
DEVICES = Path("/dev/tenstorrent")


def manifest():
    entries = {}
    for line in (RELEASE / "checkpoint.sha256").read_text().splitlines():
        digest, name = line.split()
        if Path(name).name != name or name in entries or len(bytes.fromhex(digest)) != 32:
            raise ValueError(f"Bad manifest entry for {name}")
        entries[name] = digest
    return entries


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            digest.update(buf)
    return digest.hexdigest()


def verify(directory):
    files = {}
    for name, digest in manifest().items():
        path = (directory / name).resolve()
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run scripts/download.py or specify --weights.")
        if "," in str(path) or "\n" in str(path):
            raise ValueError("Docker bind mounts need a path without commas or newlines")
        print(f"Verifying {name}", file=sys.stderr, flush=True)
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}. Check release/revision.")
        files[name] = path
    return files


def command(args, files):
    cmd = ["docker", "run", "--rm", "--name", args.name, "--device", str(DEVICES),
           "--shm-size=4g", "--publish", f"127.0.0.1:{args.port}:8100",
           "--env-file", str(RELEASE / "p150.env"),
           "--env-file", str(RELEASE / f"{args.profile}.env"),
           "--env", "HF_HUB_OFFLINE=1", "--env", "VLLM_NO_USAGE_STATS=1",
           "--mount", f"type=bind,src={HUGEPAGES},dst={HUGEPAGES}",
           "--mount", f"type=volume,src={args.cache},dst=/tmp/inkling-tt-compile"]
    if args.detach:
        cmd.append("--detach")
    for name, src in files.items():
        dests = ["draft-checkpoint"]
        if name == "tokenizer.json" or name.startswith("model-"):
            dests.append("model")
        for root in dests:
            dest = f"/opt/inkling/{root}/{name}"
            cmd.extend(["--mount", f"type=bind,src={src},dst={dest},readonly"])
    return cmd + [args.image]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["text", "vision"], default="text")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--image", default="inkling-2-mini-p150:local")
    parser.add_argument("--port", type=int, default=8100, help="host loopback port")
    parser.add_argument("--name", default="inkling-2-mini-p150")
    parser.add_argument("--cache", default="inkling-2-mini-p150-jit", help="Docker volume for compiled kernels")
    parser.add_argument("--detach", action="store_true", help="use docker logs -f to follow startup")
    parser.add_argument("--check", action="store_true", help="verify files and print the launch command only")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if not args.cache or not args.cache.replace("_", "").replace("-", "").replace(".", "").isalnum():
        parser.error("--cache must be a Docker volume name")
    if args.image.startswith("-") or not args.image:
        parser.error("invalid --image")
    try:
        files = verify(args.weights)
        cmd = command(args, files)
        if args.check:
            print(shlex.join(cmd))
            return
        if not shutil.which("docker"):
            parser.error("Docker is required")
        if not (DEVICES / "0").is_char_device():
            parser.error(f"No Tenstorrent card at {DEVICES}/0. Check the host driver.")
        if not os.path.ismount(HUGEPAGES):
            parser.error(f"Mount 1 GiB hugepages at {HUGEPAGES} before starting.")
        subprocess.run(["docker", "image", "inspect", args.image],
                       stdout=subprocess.DEVNULL, check=True)
        os.execvp(cmd[0], cmd)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Startup failed: {exc}\n")


if __name__ == "__main__":
    main()
