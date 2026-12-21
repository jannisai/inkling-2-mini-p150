// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace relbias {
struct Assignment {
    uint32_t request;
    uint32_t local;
};
inline Assignment assignment(uint32_t worker, uint32_t workers_per_request) {
#ifdef RELBIAS_GROUP_REQUESTS
    return {worker / workers_per_request, worker % workers_per_request};
#else
    (void)workers_per_request;
    return {0, worker};
#endif
}
}
