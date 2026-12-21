# Kernel source notes

The following Blackhole kernels were written against tt-metal headers. Their source comments also credited designs in StableFluffy/inkling-tt, v0.1.1 (`49472aa`, Apache-2.0). [Upstream source](https://github.com/StableFluffy/inkling-tt/tree/49472aa)

| Local source | Design reference |
|---|---|
| `relbias/reader.cpp` | The idea of deriving the table index and mask from the position inside the reader comes from upstream `relative_io.cpp`. The local reader builds a window in place of a per-slot gather and tilize. |
| `rowproj/reader.cpp` | The local headrows reader and upstream rowvm matvec I/O kernels informed this reader. |
| `sinkcol/sinkcol.cpp` | Upstream `sink_tile` performs the same scatter for BF16 input. |
| `relbias/compute.cpp` | Upstream compute code informed the Dest tile rounding loop and SFPU initialization. |
| `rowproj/compute.cpp` | The two-phase Dest sequencing follows the upstream message-down program. |
| `rowproj.py` | The launcher comments credit the upstream matvec launcher for reference on core grouping, leader coordinates and Dest synchronization. |
