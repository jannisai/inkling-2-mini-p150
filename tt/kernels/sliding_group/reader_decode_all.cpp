// SPDX-License-Identifier: MIT
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/dataflow_common.hpp"

// Each request owns its Q shard. A subgrid may have a different reducer, so the
// stock reader must fetch Q from the producer's actual NoC coordinates.
template <auto... parameters, typename... Tail>
inline void read_slot_q(bool local, bool, uint32_t address, uint32_t, uint32_t, Tail&&... tail) {
    read_q<parameters...>(local, false, address, INKLING_Q_NOC_X, INKLING_Q_NOC_Y, tail...);
}

#define read_q read_slot_q
#ifdef INKLING_WINDOW_LIVE_PAGES
#include "../band_sdpa/native/decode/reader_decode_all.cpp"
#else
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/reader_decode_all.cpp"
#endif
#undef read_q
