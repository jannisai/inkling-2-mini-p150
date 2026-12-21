# Banded attention on Blackhole

The P150 profile builds a native TTNN extension in the image. At build time,
[build.sh](build.sh) copies the attention sources from the pinned TT Metal
tree, applies the patches in this directory with zero fuzz, marks the
modified files, and links [binding.cpp](binding.cpp) against the matching
TTNN libraries. The generated sources and shared library stay in the image.

For prefill, the reader selects visible key tiles, adds learned relative
bias and accounts for the attention sink. The chunk offset keeps positions
absolute across calls. A strided writer places the two 4,096-row halves of
a text chunk in the same output layout.

The optional bounded decode path stops at the last live 64-token page.
The separate grouped decode kernels live in
[attn_row](../attn_row.py) and [attn_full](../attn_full.py).

These patches target the exact base image in the [Dockerfile](../../../Dockerfile).
If a patch fails on a different TT Metal checkout, build with the pinned
image before adapting the patch. The upstream [license](../../../licenses/tt-metal/LICENSE)
and [notice](../../../licenses/tt-metal/NOTICE) are included.
