# SPDX-License-Identifier: MIT
"""Exercise the TT phase boundary without importing vLLM or opening a device."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture
def scheduler(monkeypatch):
    class TT:
        max_num_scheduled_tokens = 8192
        _prefill_chunk_alignment = 8192
        running = []
        fail = False

        def _schedule_prefill_only(self):
            self.observed = self.max_num_scheduled_tokens, self._prefill_chunk_alignment
            if self.fail:
                raise RuntimeError("no cache pages")
            return self.observed

    root = Path(__file__).resolve().parents[1] / "tt"
    package = ModuleType("schedule_test")
    package.__path__ = [str(root)]
    name = "schedule_test.busy_scheduler"
    spec = importlib.util.spec_from_file_location(name, root/"busy_scheduler.py")
    module = importlib.util.module_from_spec(spec)
    modules = {"schedule_test": package, name: module, "vllm_tt_plugin": ModuleType("vllm_tt_plugin"),
               "vllm_tt_plugin.scheduler": SimpleNamespace(TTScheduler=TT)}
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    monkeypatch.setenv("INKLING_BUSY_PREFILL_ROWS", "4096")
    return module.InklingScheduler()


def test_keep_wide_for_partial_prompts(scheduler, monkeypatch):
    assert scheduler._schedule_prefill_only() == (8192, 8192)
    scheduler.running = [SimpleNamespace(is_prefill_chunk=True)] * 12
    assert scheduler._schedule_prefill_only() == (8192, 8192)
    scheduler.running.append(SimpleNamespace(is_prefill_chunk=False))
    assert scheduler._schedule_prefill_only() == (4096, 4096)
    assert scheduler.max_num_scheduled_tokens == scheduler._prefill_chunk_alignment == 8192
    monkeypatch.setenv("INKLING_BUSY_PREFILL_ROWS", "0")
    assert scheduler._schedule_prefill_only() == (8192, 8192)


def test_recover_if_parent_raises(scheduler):
    scheduler.running = [SimpleNamespace(is_prefill_chunk=False)]
    scheduler.fail = True
    with pytest.raises(RuntimeError, match="cache pages"):
        scheduler._schedule_prefill_only()
    assert scheduler.observed == (4096, 4096)
    assert scheduler.max_num_scheduled_tokens == scheduler._prefill_chunk_alignment == 8192


def test_cannot_relax_lower_limit(scheduler):
    scheduler.running = [SimpleNamespace(is_prefill_chunk=False)]
    scheduler.max_num_scheduled_tokens = 2048
    with pytest.raises(ValueError, match="cannot increase"):
        scheduler._schedule_prefill_only()
    assert scheduler.max_num_scheduled_tokens == 2048
