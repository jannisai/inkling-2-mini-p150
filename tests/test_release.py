# SPDX-License-Identifier: MIT
"""Public entry points. These tests run without a checkpoint, Docker, or a card."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run
from release.shortlist import select
from scripts.download import download
from tt.draft_rank import shortlist


def settings(name):
    lines = (run.RELEASE / (name + ".env")).read_text().splitlines()
    result = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key in result or not key.startswith("INKLING_") or not value:
            raise ValueError(f"{name}: invalid or duplicate setting {key}")
        result[key] = value
    return result


class ReleaseTests(unittest.TestCase):
    def test_profiles(self):
        common = settings("p150")
        for profile in ("text", "vision"):
            extra = settings(profile)
            self.assertFalse(common.keys() & extra.keys())
            env = common | extra
            self.assertEqual(env["INKLING_IMAGES"], str(int(profile == "vision")))
            self.assertEqual(env["INKLING_POOL_GLOBAL_KV"], "1")
            self.assertEqual(env["INKLING_SCHEDULED_PREFILL_ROWS"], "8192" if profile == "text" else "0")
            self.assertEqual(env["INKLING_EXPERIMENTAL_DRAFT"], "7")
            self.assertEqual(int(env["INKLING_DRAFT_VOCAB"]) % 32, 0)
            self.assertNotIn("INKLING_DRAFT_RANKING", env)

    def test_manifest_binds_only_verified_files(self):
        files = {name: Path("/sample") / name for name in run.manifest()}
        self.assertEqual(len(files), 5)
        for profile in ("text", "vision"):
            args = SimpleNamespace(name="demo", image="example:local", cache="cache",
                                   port=9200, profile=profile, detach=False)
            cmd = run.command(args, files)
            self.assertIn("127.0.0.1:9200:8100", cmd)
            self.assertIn(str(run.RELEASE / (profile + ".env")), cmd)
            bindings = [arg for arg in cmd if arg.startswith("type=bind,src=/sample")]
            self.assertEqual(len(bindings), 7)
            self.assertTrue(all(arg.endswith(",readonly") for arg in bindings))
            self.assertEqual({arg.split(",")[1][4:] for arg in bindings}, set(map(str, files.values())))

    def test_tokenizer_control_ids_and_target_check(self):
        raw = json.dumps({
            "model": {"vocab": {str(i): i for i in range(100)}},
            "added_tokens": [{"id": 100}, {"id": 101}],
        }).encode()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ranking = root / "ranking.json"
            tokenizer = root / "tokenizer.json"
            ranking.write_text(json.dumps(select(raw, 32)))
            tokenizer.write_bytes(raw)
            self.assertEqual(shortlist(ranking, root, 102, 32), list(range(30)) + [100, 101])
            tokenizer.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                shortlist(ranking, root, 102, 32)

    def test_invalid_tokenizer(self):
        for ids in ((0, 3), (0, 1)):
            raw = json.dumps({"model": {"vocab": {"a": ids[0], "b": ids[1]}}, "added_tokens": []}).encode()
            with self.assertRaises(ValueError):
                select(raw, 32)

    def test_downloader_preserves_existing_files(self):
        with TemporaryDirectory() as tmp, patch("scripts.download.subprocess.run") as curl:
            path = Path(tmp) / "sample"
            digest = hashlib.sha256(b"expected").hexdigest()
            path.write_bytes(b"other")
            with self.assertRaises(ValueError):
                download(path, "unused", digest)
            self.assertEqual(path.read_bytes(), b"other")
            curl.assert_not_called()

    def test_unverified_download_never_becomes_a_checkpoint(self):
        with TemporaryDirectory() as tmp, patch("scripts.download.subprocess.run") as curl:
            path = Path(tmp) / "sample"
            partial = path.with_suffix(".part")
            digest = hashlib.sha256(b"expected").hexdigest()
            curl.side_effect = lambda *a, **k: partial.write_bytes(b"short")
            with self.assertRaises(ValueError):
                download(path, "unused", digest)
            self.assertFalse(path.exists())
            partial.write_bytes(b"expected")
            download(path, "unused", digest)
            self.assertEqual(path.read_bytes(), b"expected")
            self.assertEqual(curl.call_count, 1)


if __name__ == "__main__":
    unittest.main()
