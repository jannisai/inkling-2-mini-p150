# SPDX-License-Identifier: MIT
"""No checkpoint, Docker installation or device needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run
from scripts.pack_bfp4 import copy_checked
from tt import bfp4_pack as p


class PackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(profile="text", name="demo", image="example:local", cache="cache",
                                    port=9200, detach=False, bfp4_pack=self.root, check=True)
        self.index = self.root / "pack.json"
        files = {}
        for key in p.NAMES:
            tensor = self.root / f"{key}.tensorbin"
            tensor.write_bytes(key.encode())
            files[key] = dict(bytes=len(key), sha256=p.digest(tensor), source="0" * 64)
        self.data = dict(format=p.FORMAT, tensors=files, checkpoint=run.manifest())
        self.save()
        # The real source fingerprints refer to a particular original checkpoint.
        for attr, count in (("EXPERT_SOURCES", 24), ("QKV_SOURCES", 72)):
            mock = patch.object(p, attr, p.fingerprint(["0" * 64] * count))
            mock.start()
            self.addCleanup(mock.stop)

    def save(self):
        self.index.write_text(json.dumps(self.data))

    def test_command(self):
        cmd = run.command(self.args, {})
        mounts = [v for v in cmd if f"dst={p.MOUNT}," in v]
        self.assertEqual(len(mounts), 1)
        self.assertTrue(mounts[0].endswith(",readonly"))
        self.assertIn(f"{p.ENV}={p.digest(self.index)}", cmd)
        self.args.profile = "vision"
        self.assertIn(f"{p.ENV}={p.digest(self.index)}", run.command(self.args, {}))

    def test_index_replacement(self):
        old = p.digest(self.index)
        self.index.write_bytes(self.index.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            p.Pack(self.root, expected=old)

    def test_same_size_corruption(self):
        (self.root / "02-k.tensorbin").write_bytes(b"junk")
        with self.assertRaisesRegex(ValueError, "checksum"):
            run.command(self.args, {})

    def test_wrong_checkpoint(self):
        self.data["checkpoint"] = {"untrusted": "0"*64}
        self.save()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            run.command(self.args, {})

    def test_wrong_source(self):
        self.data["tensors"]["12-k"]["source"] = "1" * 64
        self.save()
        with self.assertRaisesRegex(ValueError, "sources|original"):
            run.command(self.args, {})

    def test_missing_or_unexpected_file(self):
        other = self.root / "prompt.txt"
        other.write_bytes(b"not a weight")
        with self.assertRaises(ValueError):
            p.Pack(self.root)
        other.unlink()
        (self.root / "03-v.tensorbin").unlink()
        with self.assertRaises(ValueError):
            p.Pack(self.root)

    def test_no_links(self):
        f = self.root / "05-q.tensorbin"
        f.unlink()
        f.symlink_to(self.root / "06-q.tensorbin")
        with self.assertRaisesRegex(ValueError, "regular file"):
            p.Pack(self.root)

    def test_reject_partial_use(self):
        pack = p.Pack(self.root)
        pack.used = p.NAMES - {"23-v"}
        with self.assertRaisesRegex(ValueError, "unexpected weight selection"):
            pack.complete()

    def test_vision_uses_experts_only(self):
        pack = p.Pack(self.root)
        pack.used = {k for k in p.NAMES if k.endswith(("-down", "-gate_up"))}
        with patch.dict("os.environ", {"INKLING_IMAGES": "1"}), patch("builtins.print"):
            pack.complete()
        with patch.dict("os.environ", {"INKLING_IMAGES": "0"}):
            with self.assertRaises(ValueError):
                pack.complete()

    def test_bad_copy(self):
        bad = {"sha256": "0"*64}
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            copy_checked(self.root / "02-k.tensorbin", self.root / "bad", bad)

    def test_disabled_by_default(self):
        with patch.dict("os.environ", {}, clear=True):
            p.active_pack.cache_clear()
            self.assertIsNone(p.active_pack())
            p.active_pack.cache_clear()

    def test_standalone(self):
        base = self.root / "runtime"
        base.mkdir()
        (self.root / "native").mkdir()
        native = self.root / "native" / "pack.json"
        native.write_bytes(self.index.read_bytes())
        meta = {}
        for name in run.manifest():
            file = base / name
            file.write_bytes(name.encode())
            meta[name] = p.digest(file)
        pin = self.root / "model.sha256"
        pin.write_text("".join(f"{h}  runtime/{f}\n" for f,h in meta.items()) +
                       f"{p.digest(native)}  native/pack.json\n")
        expected = p.digest(pin)
        files, sha = p.standalone(self.root, expected=expected, manifest=meta)
        self.assertEqual(set(files), set(meta))
        self.assertEqual(sha, p.digest(native))
        with self.assertRaisesRegex(ValueError, "digest"):
            p.standalone(self.root, expected="0"*64, manifest=meta)
        (base / "mtp.safetensors").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum"):
            p.standalone(self.root, expected=expected, manifest=meta)

    def test_duplicate(self):
        self.index.write_text('{"format": 1, "format": 2}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            p.Pack(self.root)


if __name__ == "__main__":
    unittest.main()
