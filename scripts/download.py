#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download the pinned public checkpoint with resumable, verified files."""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import RELEASE, ROOT, manifest, sha256  # noqa: E402

MODEL = "thinkingmachines/Inkling-2-Mini"


def download(path, url, expected):
    partial = path.with_suffix(path.suffix + ".part")
    if path.exists() or path.is_symlink():
        if sha256(path) != expected:
            raise ValueError(f"{path} already exists with a different digest. Move it aside first.")
        print(f"Verified {path.name}", flush=True)
        return
    if partial.is_symlink():
        raise ValueError(f"Refusing a symbolic link at {partial}")
    if not partial.exists() or sha256(partial) != expected:
        print(f"Downloading {path.name}", flush=True)
        subprocess.run(["curl", "--disable", "--fail", "--location", "--proto", "=https",
                        "--proto-redir", "=https", "--retry", "5", "--connect-timeout", "30",
                        "--continue-at", "-", "--output", str(partial), url], check=True)
    if sha256(partial) != expected:
        raise ValueError(f"SHA-256 mismatch for {partial}. Move it aside and retry.")
    partial.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    revision = (RELEASE / "revision").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        parser.error("Expected a pinned model revision")
    print(f"{MODEL} at {revision}", flush=True)
    try:
        args.weights.mkdir(exist_ok=True, parents=True)
        for name, digest in manifest().items():
            url = f"https://huggingface.co/{MODEL}/resolve/{revision}/{name}"
            download(args.weights / name, url, digest)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Download failed: {exc}\n")


if __name__ == "__main__":
    main()
