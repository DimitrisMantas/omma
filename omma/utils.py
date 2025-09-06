import os
import sys
from contextlib import contextmanager
from typing import Literal

import supervision as sv


@contextmanager
def disable_stdout():
    stdout = sys.stdout
    try:
        sys.stdout = open(os.devnull, mode="w")
        yield
    finally:
        sys.stdout.close()
        sys.stdout = stdout


# This function has been adapted from:
# https://github.com/Lightning-AI/torchmetrics/blob/b63eabdd088964a04046720e6f913d1ca497d29e/src/torchmetrics/utilities/plot.py#L185
def get_text_color(color: sv.Color) -> Literal["#000000", "#FFFFFF"]:
    # [0, 255] -> [0, 1]
    r, g, b = (c / 255 for c in color.as_rgb())

    # Convert to sRGB.
    r, g, b = (
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)
    )

    # Compute the relative luminance.
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b

    return "#000000" if y > 0.4 else "#FFFFFF"
