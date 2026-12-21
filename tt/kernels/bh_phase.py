# SPDX-License-Identifier: Apache-2.0
"""Build-time opt-in for the Blackhole BFP4 projection on the pinned TT stack.

Applies a guarded change to Tenstorrent's llk_math_matmul.h in the image.
The file keeps its original license and copyright. No original library
checkout or host SDK is needed.
"""

import argparse
from hashlib import sha256
from pathlib import Path


LIB = Path("tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_matmul.h")
EXPECTED = "c1c07ae7c9c7519131dab0fed0487f4ee218357915b6438c685281cd1cab7480"
INCREMENT = "constexpr std::uint32_t fidelity_increment = is_high_fidelity(math_fidelity) ? 1 : 0;"
COUNT = "to_underlying(math_fidelity)"


def transform(data):
    if sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Unexpected Blackhole matmul header. Review the pinned TT-LLK before enabling phase selection.")
    source = data.decode()
    if source.count(INCREMENT) != 1 or source.count(COUNT) != 3:
        raise ValueError("Unexpected phase loop count")
    result = []
    for line in source.splitlines(keepends=True):
        if line.startswith("#pragma once"):
            result.append("// Modified by the Inkling port for opt-in BFP4 HiFi3 phases 0 and 2.\n")
            result.append("#define INKLING_BH_PHASE02_AVAILABLE 1\n")
        if INCREMENT not in line and COUNT not in line:
            result.append(line)
            continue
        trial = line.replace(
            INCREMENT,
            "constexpr std::uint32_t fidelity_increment = "
            "math_fidelity == MathFidelity::HiFi3 ? 2 : (is_high_fidelity(math_fidelity) ? 1 : 0);",
        ).replace(COUNT, "(math_fidelity == MathFidelity::HiFi3 ? 2u : to_underlying(math_fidelity))")
        result.extend(("#ifdef INKLING_BH_PHASE02\n", trial, "#else\n", line, "#endif\n"))
    return "".join(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metal_root", type=Path)
    args = parser.parse_args()
    header = args.metal_root / LIB
    header.write_text(transform(header.read_bytes()))
    print("Enabled the guarded two-phase variant for Blackhole HiFi3 in", header)


if __name__ == "__main__":
    main()
