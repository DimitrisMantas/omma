import math
from typing import Any

import kornia
import torch
from typing_extensions import override


class AppendCIELAB(kornia.augmentation.IntensityAugmentationBase2D):
    def __init__(self, r: int = 0, g: int = 1, b: int = 2) -> None:
        super().__init__(p=1)
        self.flags = {"r": r, "g": g, "b": b}

    @override
    def apply_transform(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slice = [flags["r"], flags["g"], flags["b"]]

        lab = kornia.color.rgb_to_lab(input[:, slice, ...])
        # Scale channel from [0, 100] to [0, 1].
        lab[:, 0, ...] = lab[:, 0, ...] / 100
        # Scale channel from [-128, 127] to [0, 1].
        lab[:, 1, ...] = (lab[:, 1, ...] + 128) / 255
        lab[:, 2, ...] = (lab[:, 2, ...] + 128) / 255

        return torch.cat((input, lab), dim=1)


class AppendHSV(kornia.augmentation.IntensityAugmentationBase2D):
    def __init__(self, r: int = 0, g: int = 1, b: int = 2) -> None:
        super().__init__(p=1)
        self.flags = {"r": r, "g": g, "b": b}

    @override
    def apply_transform(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slice = [flags["r"], flags["g"], flags["b"]]

        hsv = kornia.color.rgb_to_hsv(input[:, slice, ...])
        # Scale channel from [0, 2π] to [0, 1].
        hsv[:, 0, ...] = hsv[:, 0, ...] / (2 * math.pi)

        return torch.cat((input, hsv), dim=1)
