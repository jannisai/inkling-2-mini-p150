# SPDX-License-Identifier: MIT
"""Launcher and guard boundary tests requiring no weights or accelerator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run
from tt.repeat_policy import RepeatHistory


def launch(**kwargs):
    args = dict(name="test", port=8134, cache="cache", profile="text",
                image="inkling-local", detach=True, check=False)
    return run.command(SimpleNamespace(**(args | kwargs)), {})


class TestTextOptions(unittest.TestCase):
    def test_explicit_and_unset(self):
        static = launch()
        self.assertEqual(static, launch(repeat_guard=0))
        self.assertFalse(any("INKLING_REPEAT" in x or "INKLING_DEFAULT_EFFORT" in x for x in static))
        for n in (16, 24, 64):
            args = launch(repeat_guard=n, default_effort="low")
            self.assertIn(f"INKLING_REPEAT_GUARD={n}", args)
            self.assertIn("INKLING_DEFAULT_EFFORT=low", args)
            self.assertIn("127.0.0.1:8134:8100", args)
            self.assertEqual(args[-1], "inkling-local")
        for n in (-1, 15, 65):
            with self.assertRaises(ValueError):
                launch(repeat_guard=n)

    def test_adaptive_request(self):
        with self.assertRaises(ValueError):
            launch(repeat_mode="adaptive")
        opts = launch(repeat_mode="adaptive", repeat_guard=64)
        self.assertIn("INKLING_REPEAT_MODE=adaptive", opts)
        self.assertIn("INKLING_REPEAT_GUARD=64", opts)
        self.assertNotIn("INKLING_REPEAT_MODE=adaptive", launch(repeat_guard=64))

    def test_reject_vision(self):
        with self.assertRaises(ValueError):
            launch(profile="vision", repeat_guard=24)
        with self.assertRaises(ValueError):
            launch(profile="vision", draft_fit=Path("unknown"))

    def test_verified_predictor_only(self):
        pins = {
            "ranked.json": "417243354ca86d94588cc3094062c57ce719fa3825aeecf5400708ad31247a0b",
            "calibration.safetensors": "ab692b212ef0523041193ed22505ccab308fd26dc7fda8cc87e5214243d84bea",
        }
        with TemporaryDirectory() as d:
            root = Path(d)
            for k in pins:
                (root / k).write_bytes(b"fake")
            with self.assertRaises(ValueError):
                launch(draft_fit=root)
            with patch.object(run, "sha256", side_effect=lambda f: pins[f.name]):
                call = launch(draft_fit=root)
                self.assertIn("INKLING_DRAFT_CALIBRATION=/opt/inkling/fit/calibration.safetensors", call)
                for k in pins:
                    self.assertTrue(any(x.endswith("/opt/inkling/fit/"+k+",readonly") for x in call))
                (root / "ranked.json").unlink()
                (root / "ranked.json").symlink_to(root / "calibration.safetensors")
                with self.assertRaises(ValueError):
                    launch(draft_fit=root)

    def test_many_candidate_ids(self):
        prefix = list(range(23))
        h = RepeatHistory(24)
        for i in range(120, 146):
            h.extend(prefix + [i, 200001])
        h.extend(prefix[:-1])
        blocked, = h.preview([22])
        self.assertEqual(blocked, tuple(range(145, 133, -1)))
        self.assertEqual(h.preview([200001]), [()])

    def test_no_old_request_after_reset_and_rollover(self):
        h = RepeatHistory(24)
        p = list(range(24))
        h.extend(p)
        for start in range(1000, 110000, 10):
            h.extend(list(range(start, start + 10)))
        self.assertLessEqual(len(h.text), 2*h.WINDOW)
        h.extend(p[:22])
        self.assertEqual(h.preview([22]), [()])
        h.extend([22, 23] + p[:22])
        self.assertEqual(h.preview([22]), [(23,)])
        h.reset()
        self.assertEqual(h.preview([22]), [()])


if __name__ == "__main__":
    unittest.main()
