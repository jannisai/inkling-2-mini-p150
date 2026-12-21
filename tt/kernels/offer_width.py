# SPDX-License-Identifier: MIT
"""Maximum speculative target rows, including the committed anchor."""
import os


def history_width():
    if os.getenv("INKLING_VERIFY_FOUR") != "1":
        return 3
    return 8 if os.getenv("INKLING_VERIFY_EIGHT") == "1" else 4
