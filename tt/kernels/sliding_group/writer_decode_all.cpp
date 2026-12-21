// SPDX-License-Identifier: MIT
#ifdef INKLING_WINDOW_LIVE_PAGES
#include "../band_sdpa/native/decode/writer_decode_all.cpp"
#else
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/writer_decode_all.cpp"
#endif
