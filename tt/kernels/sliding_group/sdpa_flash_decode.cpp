// SPDX-License-Identifier: MIT
#ifdef INKLING_WINDOW_LIVE_PAGES
#include "../band_sdpa/native/decode/sdpa_flash_decode.cpp"
#else
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/compute/sdpa_flash_decode.cpp"
#endif
