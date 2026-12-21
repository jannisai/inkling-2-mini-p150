"""Prompt trace lifetime under the runner's successive startup sweeps."""

from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys

import pytest
# Import before the mocked module table so teardown cannot unload torch.
import torch


def test_replay_exposes_live_token_count_separately_from_padded_taps():
    mod, _ = fixture(for_images=True)
    values = ("scores", "t0", "t1", "t2", "t3")
    a, b = mod.MaskedReplay(values, 2560), mod.MaskedReplay(values, 2)
    assert a.real_rows == 2560 and b.real_rows == 2
    assert a.ring_pages_masked and b.ring_pages_masked and tuple(a) == tuple(b) == values


def fixture(*, for_images=False):
    hw = SimpleNamespace(
        begin_trace_capture=Mock(side_effect=range(1, 10)),
        end_trace_capture=Mock(),
        release_trace=Mock(),
        synchronize_device=Mock(),
    )
    region = Mock(return_value=(0, 1 << 30))
    modules = {
        "ttnn": hw,
        "server.kernels.page_swap": SimpleNamespace(swap=None),
        "server.multi_stream": SimpleNamespace(
            StreamBatch=None,
            _corruptible_scope=lambda _: nullcontext(),
            copy_host_to_device=None,
            fork_slot=None,
            program_count=None,
            trace_region=region,
        ),
        "server.trace_guard": SimpleNamespace(allocations=None),
        "server.traced_prefill": SimpleNamespace(host_tensor=None),
        "server.long_context": SimpleNamespace(replay_ring_pages=None),
        "server.prefill_buckets": SimpleNamespace(
            lane_shape=None, replay_counts=None, shared_replay_plan=None
        ),
    }
    path = Path(__file__).resolve().parents[1] / "tt/prompt_lane.py"
    spec = importlib.util.spec_from_file_location("server.prompt_lane", path)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(mod)
    if for_images:
        return mod, hw
    lane = mod.PromptLane.__new__(mod.PromptLane)
    lane.chunks = [mod.Chunk(offset, None, None, None) for offset in (0, 512, 1024)]
    lane.device = object()
    lane.extended = True
    lane._signature = Mock(return_value=("storage", 1))
    lane.signature = None
    lane.captures = 0
    lane.compile = Mock()
    lane._body = Mock()
    return lane, hw, region


def test_preparing_a_subset_then_warming_all_keeps_previous_traces():
    lane, hw, _ = fixture()
    assert lane.prepare(lane.chunks[1:2])
    assert [c.trace for c in lane.chunks] == [None, 1, None]
    assert lane.prepare(lane.chunks[1:2])
    assert lane.captures == 1
    assert lane.prepare()
    assert [c.trace for c in lane.chunks] == [2, 1, 3]
    assert hw.begin_trace_capture.call_count == 3
    assert hw.end_trace_capture.call_count == 3
    hw.release_trace.assert_not_called()


def test_program_change_invalidates_all_shapes():
    lane, hw, region = fixture()
    assert lane.prepare()
    lane._signature.return_value = ("storage", 2)
    assert lane.prepare(lane.chunks[:1])
    assert hw.release_trace.call_count == 3
    assert [c.trace for c in lane.chunks] == [4, None, None]
    region.return_value = (0, 1 << 20)
    assert not lane.prepare()
    assert lane.prepare(lane.chunks[:1])


def test_allocation_during_capture_invalidates_existing_subset_too():
    lane, hw, _ = fixture()
    assert lane.prepare(lane.chunks[:1])
    lane._signature.side_effect = [("storage", 1), ("storage", 1), ("moved", 1)]
    with pytest.raises(RuntimeError, match="live device storage"):
        lane.prepare()
    assert hw.release_trace.call_count == 3
    assert all(c.trace is None for c in lane.chunks)
    assert lane.signature is None


def test_per_chunk_image_buffers_overwrite_every_row_and_reset_for_text():
    from tt.vision import prompt

    mod, hw = fixture(for_images=True)
    hw.TILE_LAYOUT, hw.float32 = "tile", torch.float32
    hw.from_torch = lambda x, **_: x.clone()
    mod.copy_host_to_device = lambda xs, **_: [t.clone() for t in xs]
    buffers = mod.ImageBuffers(None, 128, 4)
    pixels = torch.arange(7 * 4, dtype=torch.float32).reshape(7, 4)
    data = ([(125, 5), (210, 2)], pixels)
    with patch.dict(sys.modules, {"server.vision.prompt": prompt}):
        keep, fill = buffers.inputs(data, 0, 128)
        assert keep.sum() == 125
        assert torch.equal(fill[0, 0, 125:], pixels[:3])
        keep, fill = buffers.inputs(data, 128, 100)
        assert keep.sum() == 124
        assert torch.equal(fill[0, 0, :2], pixels[3:5])
        assert torch.equal(fill[0, 0, 82:84], pixels[5:])
        assert torch.count_nonzero(fill[0, 0, 84:]) == 0
        for fresh in (buffers.inputs(None, 0, 128), buffers.inputs(data, 256, 128)):
            assert fresh[0].sum() == 128 and torch.count_nonzero(fresh[1]) == 0
        with pytest.raises(ValueError, match="shape"):
            buffers.host(torch.zeros((128, 1)), torch.zeros((128, 5)))


def test_global_pages_use_distinct_read_and_write_sentinels():
    mod, _ = fixture(for_images=True)
    pages = torch.tensor([93, 2, 51, 0], dtype=torch.int32)
    for count in (1, 63, 64, 65, 129):
        write, read = mod.pooled_tables(pages, count, 256, 100)
        used = (count + 63) // 64
        assert write[0].tolist() == pages[:used].tolist() + [-1] * (4-used)
        assert read[0].tolist() == pages[:used].tolist() + [100] * (64-used)
    for bad in ([1], [1, 1], [1, -1], [100, 2], [1.5, 0]):
        with pytest.raises(ValueError):
            mod.pooled_tables(torch.tensor(bad), 65, 128, 100)


def test_recapture_disables_writes_to_previous_clients():
    mod, _ = fixture(for_images=True)
    lane = mod.PoolPromptLane.__new__(mod.PoolPromptLane)
    chunk = mod.Chunk(0, SimpleNamespace(shape=(1, 128)), "write",
                      (SimpleNamespace(global_page_map="read"), None))
    lane.chunks, lane.signature = [chunk], None
    lane.records = {(0, 128): chunk}
    lane.blank = {(0, 128): [-1, 100]}
    upload = mod.copy_host_to_device = Mock()
    with patch.object(mod.PromptLane, "prepare", return_value=True):
        assert lane.prepare()
        upload.assert_called_once_with([-1, 100], ["write", "read"])
        upload.reset_mock()
        chunk.trace = 3
        assert lane.prepare([chunk])
        upload.assert_not_called()


def test_only_known_pool_buffers_can_alias():
    mod, _ = fixture(for_images=True)
    mod.StreamBatch = SimpleNamespace(_state=lambda x: x)
    mod.swap = Mock()

    def tensor(where):
        return SimpleNamespace(buffer_address=lambda: where, shape=(32, 128), dtype="float32")

    src, dest = [tensor(3), tensor(4)], [tensor(3), tensor(5)]
    mod.PromptLane._copy(src, dest, shared={3})
    mod.swap.assert_called_once_with([(src[1], dest[1])], copy_only=True)
    with pytest.raises(ValueError):
        mod.PromptLane._copy(src, dest)
    with pytest.raises(ValueError):
        mod.PromptLane._copy(src, dest, shared={3, 4})


def test_unrecorded_prompt_width_skips_all_replay_transfers():
    mod, _ = fixture(for_images=True)
    lane = mod.PoolPromptLane.__new__(mod.PoolPromptLane)
    lane.ready = True
    lane.model = SimpleNamespace(args=SimpleNamespace(prefill_bucket=lambda n: 3072))
    lane.records = {(0, 2048): Mock()}
    lane.prepare = Mock()
    assert lane.first_chunk(SimpleNamespace(numel=lambda: 2049), None, None) == ()
    lane.prepare.assert_not_called()


def test_continuation_reads_prior_pages_and_only_writes_live_tail():
    mod, _ = fixture(for_images=True)
    pages = torch.randperm(320, generator=torch.Generator().manual_seed(402))
    for n in (1, 2, 3, 64, 65, 128, 129, 512, 513, 1536, 2047, 2048):
        live = (n + 63) // 64
        write, read = mod.pooled_tables(pages, n, 2048, 320, start=4096)
        assert write.shape == (1, 32) and read.shape == (2, 64)
        assert write[0].tolist() == pages[64:64+live].tolist() + [-1] * (32-live)
        assert read[0].tolist() == pages[:64].tolist()
        assert read[1].tolist() == pages[64:64+live].tolist() + [320] * (64-live)
        assert write.dtype == read.dtype == torch.int32
    for wrong in (pages[:64], torch.cat((pages[:64], pages[:2])), torch.arange(2, 68) + 319):
        with pytest.raises(ValueError):
            mod.pooled_tables(wrong, 65, 128, 320, start=4096)
    for wrong in (-1, 64, 4095, 12288):
        with pytest.raises(ValueError):
            mod.pooled_tables(pages, 64, 128, 320, start=wrong)


def test_geometric_tail_checkpoints_use_every_live_prefix_id():
    mod, _ = fixture(for_images=True)
    offsets = list(mod.continuation_starts(8192, 262144))
    assert offsets == [8192, 16384, 32768, 65536, 131072]
    shuffled = torch.randperm(4096, generator=torch.Generator().manual_seed(911))
    for start in offsets:
        for count, width in ((1, 128), (65, 128), (143, 512), (512, 512)):
            first, blocks = start//64, (count + 63)//64
            ids = shuffled[:first+blocks]
            write, read = mod.pooled_tables(ids, count, width, 4096, start=start)
            assert write.flatten().tolist() == ids[first:].tolist() + [-1]*(width//64 - blocks)
            assert read.shape == (1+start//4096, 64)
            assert read.flatten().tolist() == ids.tolist() + [4096]*(64-blocks)
            with pytest.raises(ValueError):
                mod.pooled_tables(ids[:-1], count, width, 4096, start=start)
    with pytest.raises(ValueError):
        mod.pooled_tables(shuffled, 512, 512, 4096, start=24576)


def test_replay_uses_owning_slot_and_carries_only_short_continuations():
    from tt.long_context import replay_ring_pages
    mod, hw = fixture(for_images=True)
    hw.uint32 = torch.int32
    mod.host_tensor = lambda x, *_: x
    mod.replay_ring_pages = replay_ring_pages
    lane = mod.PoolPromptLane.__new__(mod.PoolPromptLane)
    lane.ready, lane.replays, lane.captures, lane.device = True, 0, 1, object()
    lane.model = SimpleNamespace(args=SimpleNamespace(prefill_bucket=lambda _: 128), local_blocks=17)
    lane.global_buffers = {30}
    owner = SimpleNamespace(_wide_global_handoff=True, _far_mask_handoff=True)
    descriptors = SimpleNamespace(global_page_map="read", local_pages="ring")
    lane.records = {(start, 128): mod.Chunk(start, "tokens", "write",
                    (descriptors, SimpleNamespace(descriptor="length")), ("out",), str(start))
                    for start in (0, 4096)}
    events = []
    lane._copy = lambda x, y, *, shared: events.append(("copy", x, y, shared))
    lane.prepare = lambda cs: events.append(("prepare", cs[0].start)) or True
    hw.execute_trace = lambda d, tr, **kw: events.append(("replay", tr))
    mod.copy_host_to_device = lambda values, targets: events.append(("upload", *values))
    pages = torch.arange(66)
    lane.zero = 100
    for start, n in ((4096, 1), (4096, 2), (0, 1), (4096, 3), (4096, 65), (0, 128)):
        events.clear()
        out, = lane.replay(torch.arange(n), pages, owner, start=start)
        assert out.real_rows == n and tuple(out) == ("out",)
        assert not owner._wide_global_handoff and not owner._far_mask_handoff
        assert events[0] == ("prepare", start)
        if start:
            assert events[1] == ("copy", owner, lane.model, {30})
        else:
            assert len(events) == 4
        assert events[-2] == ("replay", str(start))
        assert events[-1] == ("copy", lane.model, owner, {30})
        _, ids, write, read, ring, info = events[-3]
        assert ids[0].tolist() == list(range(n)) + [0] * (128-n)
        assert ring[0].tolist() == replay_ring_pages(start, n, 128, 64, 17)
        assert info[0].tolist() == [0, n, int(start != 0 and n < 3), 0, 0, 0, 0, 0]
    events.clear()
    assert lane.replay(torch.arange(3), pages, owner, start=8192) == ()
    assert not events


@pytest.mark.parametrize("length", (3073, 4032, 4095, 4096))
def test_first_4k_chunk_uses_only_live_pages_before_the_queued_tail(length):
    mod, _ = fixture(for_images=True)
    ids = torch.randperm(256, generator=torch.Generator().manual_seed(502))
    write, read = mod.pooled_tables(ids, length, 4096, zero=256)
    blocks = (length+63)//64
    assert write.tolist() == [ids[:blocks].tolist() + [-1]*(64-blocks)]
    assert read.tolist() == [ids[:blocks].tolist() + [256]*(64-blocks)]


def test_pool_reuses_only_same_width_buffers_across_scheduled_calls():
    mod, _ = fixture(for_images=True)
    lane = mod.PoolPromptLane.__new__(mod.PoolPromptLane)
    a, b = (mod.Chunk(0, SimpleNamespace(shape=(1, w)), None, None) for w in (128, 512))
    lane.records = {(0, 128): a, (0, 512): b}
    tail = mod.Chunk(4096, SimpleNamespace(shape=(1, 512)), None, None)
    with patch.object(mod.PromptLane, "_body") as publish:
        with pytest.raises(RuntimeError, match="initial pooled"):
            lane._body(tail)
        a.outputs, b.outputs = ("128",), ("512",)
        lane._body(tail)
        assert tail.outputs is b.outputs and tail.outputs is not a.outputs
        publish.assert_called_once_with(tail)


@pytest.mark.parametrize("length", (4097, 4160, 4161, 4166, 4224))
def test_first_4k_with_a_short_tail_crosses_a_page_table_row(length):
    mod, _ = fixture(for_images=True)
    ids = torch.randperm(256, generator=torch.Generator().manual_seed(509))
    live = (length+63)//64
    write, read = mod.pooled_tables(ids, length, 4224, zero=256)
    assert tuple(read.shape) == (2, 64)
    assert write.tolist() == [ids[:live].tolist() + [-1]*(66-live)]
    assert read.flatten().tolist() == ids[:live].tolist() + [256]*(128-live)
    for bad in (ids[:live-1], ids[:live].clone().fill_(5)):
        with pytest.raises(ValueError):
            mod.pooled_tables(bad, length, 4224, zero=256)


@pytest.mark.parametrize("start,length,width", [(0,4096,4224), (4096,4097,4224), (0,4097,4352), (0,4225,4224)])
def test_short_tail_stays_on_the_initial_replay(start, length, width):
    mod, _ = fixture(for_images=True)
    with pytest.raises(ValueError, match="geometry"):
        mod.pooled_tables(torch.arange(208), length, width, zero=256, start=start)

@pytest.mark.parametrize("free,used_each,count", [
    (64, 32, 2), (96, 32, 3), (128, 32, 4), (80, 24, 3), (96, 16, 4), (79, 24, 2),
])
def test_small_reservation_preserves_normal_pool_captures_and_stable_storage(free, used_each, count):
    mod, hw = fixture(for_images=True)
    lane = mod.PoolPromptLane.__new__(mod.PoolPromptLane)
    lane.device = object()
    lane.extended = True
    lane._signature = Mock(return_value=("storage", 1))
    lane.signature = None
    lane.captures = 0
    lane.compile, lane._body = Mock(), Mock()
    desc = SimpleNamespace(global_page_map="read")
    lane.records = {(start, width): mod.Chunk(start, SimpleNamespace(shape=(1, width)), "write", (desc, None))
                    for start, width in [(0, 4096), (0, 4224), (0, 8192), (4096, 128)]}
    lane.chunks = list(lane.records.values())
    lane.blank = dict.fromkeys(lane.records, "empty")
    mod.copy_host_to_device = Mock()
    def region(_):
        allocated = used_each * (hw.begin_trace_capture.call_count - hw.release_trace.call_count)
        return allocated << 20, (free - allocated) << 20

    mod.trace_region.side_effect = region
    assert lane.prepare()
    assert len(lane.chunks) == 4
    assert ((0, 4224) in lane.records) == (count >= 3)
    assert ((0, 8192) in lane.records) == (count == 4)
    assert hw.begin_trace_capture.call_count == count
    assert all(c.trace is not None for c in lane.records.values())
    lane.release()
    assert hw.release_trace.call_count == count
    assert lane.prepare()
    assert hw.begin_trace_capture.call_count == 2 * count


@pytest.mark.parametrize("n", [6145, 8128, 8191, 8192])
def test_wide_initial_page_maps_exclude_all_future_pages(n):
    mod, _ = fixture(for_images=True)
    ids = torch.randperm(256, generator=torch.Generator().manual_seed(4350))
    write, read = mod.pooled_tables(ids, n, 8192, zero=256)
    active = (n + 63) // 64
    assert write.shape == (1, 128) and read.shape == (2, 64)
    assert write.flatten().tolist() == ids[:active].tolist() + [-1] * (128 - active)
    assert read.flatten().tolist() == ids[:active].tolist() + [256] * (128 - active)
    with pytest.raises(ValueError):
        mod.pooled_tables(ids, n, 8192, zero=256, start=4096)
