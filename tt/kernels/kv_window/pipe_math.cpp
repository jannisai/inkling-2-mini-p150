// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t batch = 4;
template<uint32_t input, uint32_t groups>
inline void emit() {
    constexpr uint32_t f32 = (uint32_t)DataFormat::Float32;
    constexpr uint32_t bf = (uint32_t)DataFormat::Float16_b;
    if constexpr (input == 1) reconfig_data_format_srca(1);
    copy_init(input);
    if constexpr (input == 0) typecast_tile_init<f32, bf>();
    for (uint32_t j = 0; j < groups; ++j) {
        cb_wait_front(input, batch);
        tile_regs_acquire();
        for (uint32_t i = 0; i < batch; ++i) copy_tile(input, i, i);
        if constexpr (input == 0) {
            for (uint32_t i = 0; i < batch; ++i) typecast_tile<f32, bf>(i);
        }
        tile_regs_commit();
        cb_pop_front(input, batch);
        cb_reserve_back(16, batch);
        tile_regs_wait();
        for (uint32_t i = 0; i < batch; ++i) pack_tile(i, 16);
        tile_regs_release();
        cb_push_back(16, batch);
    }
}
}

void kernel_main() {
    constexpr uint32_t a = get_compile_time_arg_val(0);
    constexpr uint32_t b = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 16);
    emit<0, a>();
    if constexpr (b) emit<1, b>();
}
