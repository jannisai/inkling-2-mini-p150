// SPDX-License-Identifier: MIT
#pragma once
// Common arguments carry work and tensor addresses once for the rectangle.
// Firmware supplies the harvested grid's logical coordinates on each worker.
struct InkWorkerRange {
    uint32_t first, stop;
    static inline InkWorkerRange current() {
        const uint32_t jobs=get_common_arg_val<uint32_t>(0);
        const uint32_t workers=get_common_arg_val<uint32_t>(1);
        const uint32_t id=get_absolute_logical_y()*get_common_arg_val<uint32_t>(2)+get_absolute_logical_x();
        return {id*jobs/workers,(id+1)*jobs/workers};
    }
};
