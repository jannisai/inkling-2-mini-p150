// SPDX-License-Identifier: MIT
#pragma once
#include "../worker_range.hpp"

#ifdef INK_CONV_REQUESTS
inline uint32_t conv_worker_id() {
    return get_absolute_logical_y() * get_common_arg_val<uint32_t>(2) + get_absolute_logical_x();
}

inline InkWorkerRange conv_request_range() {
    const auto workers = get_common_arg_val<uint32_t>(1);
    const auto columns = get_common_arg_val<uint32_t>(0);
    const auto rank = conv_worker_id() % workers;
    return {rank * columns / workers, (rank + 1) * columns / workers};
}
#endif

inline uint32_t conv_address(uint32_t i) {
#ifdef INK_CONV_REQUESTS
    const auto slot = conv_worker_id() / get_common_arg_val<uint32_t>(1);
    return get_common_arg_val<uint32_t>(4 + slot * get_common_arg_val<uint32_t>(3) + i);
#elif defined(INK_CONV_SHARED)
    return get_common_arg_val<uint32_t>(3 + i);
#else
    return get_arg_val<uint32_t>(i);
#endif
}

inline InkWorkerRange conv_range(uint32_t address_count) {
#ifdef INK_CONV_REQUESTS
    return conv_request_range();
#elif defined(INK_CONV_SHARED)
    return InkWorkerRange::current();
#else
    return {get_arg_val<uint32_t>(address_count), get_arg_val<uint32_t>(address_count + 1)};
#endif
}
