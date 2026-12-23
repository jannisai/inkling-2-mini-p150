#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Launch the single-card Inkling server. The optional BFP4 pack is mounted read-only."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from tt import bfp4_pack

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
    if getattr(args, "bfp4_pack", None) is not None:
        pack = bfp4_pack.Pack(args.bfp4_pack, manifest=manifest(), expected=getattr(args, "native_digest", None))
        if args.check:
            for key in sorted(pack.tensors):
                pack.checked(key)
        cmd.extend(["--mount", f"type=bind,src={pack.root},dst={bfp4_pack.MOUNT},readonly",
                    "--env", f"{bfp4_pack.ENV}={pack.sha}"])
    fit = getattr(args, "draft_fit", None)
    if fit is not None:
        if args.profile != "text":
            raise ValueError("The fixed DSpark fit requires the text profile")
        fit = fit.resolve(strict=True)
        for name, expected in {
            "ranked.json": "417243354ca86d94588cc3094062c57ce719fa3825aeecf5400708ad31247a0b",
            "calibration.safetensors": "ab692b212ef0523041193ed22505ccab308fd26dc7fda8cc87e5214243d84bea",
        }.items():
            f = fit / name
            if (not f.is_file() or f.is_symlink() or any(c in str(f) for c in ",\r\n")
                    or sha256(f) != expected):
                raise ValueError(f"Incorrect or missing DSpark file {name}")
            cmd.extend(["--mount", f"type=bind,src={f},dst=/opt/inkling/fit/{name},readonly"])
        cmd.extend(["--env", "INKLING_DRAFT_CALIBRATION=/opt/inkling/fit/calibration.safetensors"])
    if getattr(args, "default_effort", None):
        cmd.extend(["--env", f"INKLING_DEFAULT_EFFORT={args.default_effort}"])
    guard = getattr(args, "repeat_guard", 0)
    sampling = getattr(args, "sample_target", None)
    if sampling:
        if guard or args.profile != "text" or sampling not in ("propose", "anchor", "check"):
            raise ValueError("--sample-target requires the text profile without a repeat guard")
        cmd.extend(["--env", f"INKLING_SAMPLE_TARGET={sampling}"])
    if getattr(args, "sample_raw", None):
        if not sampling:
            raise ValueError("--sample-raw needs --sample-target")
        cmd.extend(["--env", f"INKLING_SAMPLE_RAW={args.sample_raw}"])
    if getattr(args, "sample_pair", None):
        if not getattr(args, "sample_raw", None) or sampling == "anchor":
            raise ValueError("--sample-pair needs --sample-raw with proposals")
        cmd.extend(["--env", f"INKLING_SAMPLE_PAIR={args.sample_pair}"])
    if getattr(args, "sample_defaults", False):
        cmd.extend(["--env", "INKLING_SAMPLE_DEFAULTS=1"])
    policy = getattr(args, "repeat_mode", "fixed")
    if policy == "adaptive":
        if not guard:
            raise ValueError("An adaptive guard also requires --repeat-guard N")
        cmd.extend(["--env", "INKLING_REPEAT_MODE=adaptive"])
    if guard:
        if args.profile != "text" or not 16 <= guard <= 64:
            raise ValueError("The repetition guard needs the text profile and a size from 16 to 64")
        cmd.extend(["--env", f"INKLING_REPEAT_GUARD={guard}"])
    return cmd + [args.image]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["text", "vision"], default="text")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", type=Path, help="original checkpoint directory (default: ./weights)")
    group.add_argument("--p150-model", type=Path, help="self-contained P150 conversion directory")
    parser.add_argument("--draft-fit", type=Path, help="directory with the fitted DSpark ranking and correction")
    parser.add_argument("--repeat-guard", type=int, default=0, metavar="N",
                        help="fixed phrase length or adaptive recurrence threshold, 16..64, 0 to disable")
    parser.add_argument("--repeat-mode", choices=["fixed", "adaptive"], default="fixed",
                        help="adaptive keeps reasoning, answers and tool calls separate and reacts to frequent repeats")
    parser.add_argument("--default-effort", choices=["low", "medium", "high"], help="reasoning effort when omitted")
    parser.add_argument("--model-sha256", help="trusted model.sha256 digest for another local conversion")
    parser.add_argument("--bfp4-pack", type=Path, help="optional BFP4 directory with original --weights")
    parser.add_argument("--image", default="inkling-2-mini-p150:local")
    parser.add_argument("--port", type=int, default=8100, help="host loopback port")
    parser.add_argument("--name", default="inkling-2-mini-p150")
    parser.add_argument("--cache", default="inkling-2-mini-p150-jit", help="Docker volume for compiled kernels")
    parser.add_argument("--sample-target", choices=["propose", "anchor", "check"],
                        help="experimental exact target sampling for unrestricted temperature 1 text requests")
    parser.add_argument("--sample-pair", choices=["survey","enable"],
                        help="include the second DSpark choice for single-client sampled drafts")
    parser.add_argument("--sample-raw", choices=["audit", "fast"],
                        help="read verified BF16 scores directly in the text profile")
    parser.add_argument("--sample-defaults", action="store_true",
                        help="default to temperature 1 with all tokens eligible, unless a request overrides it")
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
        if args.p150_model is not None:
            if args.bfp4_pack is not None:
                parser.error("--p150-model already includes a BFP4 pack")
            pin = args.model_sha256 or (RELEASE / "p150-model.sha256").read_text().strip()
            files, args.native_digest = bfp4_pack.standalone(
                args.p150_model, expected=pin, manifest=manifest())
            args.bfp4_pack = args.p150_model / "native"
        else:
            if args.model_sha256 is not None:
                parser.error("--model-sha256 requires --p150-model")
            files = verify(args.weights or ROOT / "weights")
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
        if args.bfp4_pack is not None:
            label = '{{index .Config.Labels "' + bfp4_pack.LABEL + '"}}'
            version = subprocess.check_output(
                ["docker", "image", "inspect", "--format", label, args.image], text=True)
            if version.strip() != bfp4_pack.FORMAT:
                parser.error("this image does not support --bfp4-pack, rebuild it first")
        os.execvp(cmd[0], cmd)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Startup failed: {exc}\n")


if __name__ == "__main__":
    main()
