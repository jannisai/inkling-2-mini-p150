// SPDX-License-Identifier: MIT
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0,2);
    compute_kernel_lib::tilize<cols,0,2>(get_arg_val<uint32_t>(0));
}
