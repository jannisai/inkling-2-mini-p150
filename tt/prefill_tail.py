"""Read the real end position on the card, for last-token logits and convolution histories."""
from pathlib import Path

import ttnn


def gather_rows(descriptor, source, outputs, columns, keep, *, offset=0):
    device = source.device()
    grid = device.compute_with_storage_grid_size()
    count = min(columns, grid.x*grid.y)
    coords = [ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coords])
    constants = [columns, keep, len(outputs)]
    for tensor in (descriptor, source, outputs[0]):
        constants.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    tensors = [descriptor, source, *outputs]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).parent/'kernels/prefill_tail/reader.cpp'),
        core_ranges=cores, compile_time_args=constants, config=ttnn.ReaderConfigDescriptor(),
        defines=[("INK_BF16_TAIL", str(int(source.dtype == ttnn.bfloat16))),
                 ("INK_TAIL_START", str(offset)), ("INK_TAIL_STRIDE", str(source.shape[-1] // 32))],
        common_runtime_args=[tensor.buffer_address() for tensor in tensors],
        runtime_args=[(c,[i*columns//count,(i+1)*columns//count]) for i,c in enumerate(coords)])
    buffers = []
    slots=[(0,4096,ttnn.float32),(1,32,ttnn.uint32)]
    if source.dtype==ttnn.bfloat16:
        slots.append((2,4096,ttnn.uint32))
    for index, size, dtype in slots:
        fmt = ttnn.CBFormatDescriptor(buffer_index=index,data_format=dtype,page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=size,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=buffers))


class PrefillTail:
    def __init__(self, descriptor, rows, work_descriptor=None):
        self.descriptor = descriptor
        self.work_descriptor = work_descriptor
        self.rows = rows
        self._padding = {}

    def padding(self, lag, width):
        key = (lag, width)
        if key not in self._padding:
            self._padding[key] = ttnn.zeros((1, 1, lag, width), dtype=ttnn.float32,
                                             layout=ttnn.TILE_LAYOUT, device=self.descriptor.device())
        return self._padding[key]

    def collect(self, source, keep, *destinations):
        columns = source.shape[-1] // 32
        if source.dtype not in (ttnn.float32,ttnn.bfloat16) or source.shape[-2] != self.rows or not 1 <= keep <= 32:
            raise ValueError('Tail gather needs a padded FP32 or BF16 input and 1 to 32 history rows')
        if not destinations:
            destinations = (ttnn.allocate_tensor_on_device(
                ttnn.Shape((1, 1, keep, source.shape[-1])), ttnn.float32, ttnn.TILE_LAYOUT,
                source.device(), ttnn.DRAM_MEMORY_CONFIG),)
        gather_rows(self.descriptor, source, destinations, columns, keep)
        return destinations[0]

    def write_state(self, conv, source, *, offset=0):
        outputs = [conv.state]
        width = conv.state.shape[-1]
        if width == source.shape[-1] and offset == 0:
            self.collect(source, conv.k - 1, *outputs)
        else:
            if (width != 1024 or source.shape[-1] != 2048 or offset not in (0, 32) or conv.k != 4
                    or source.shape[-2] != self.rows or source.dtype != ttnn.float32):
                raise ValueError("Invalid K/V history slice")
            gather_rows(self.descriptor, source, outputs, 32, conv.k - 1, offset=offset)
        if getattr(conv, 'head', None) is not None:
            conv.head.load_state(conv.state)
