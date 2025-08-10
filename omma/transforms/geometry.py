from typing import Any

import kornia.augmentation as K
import torch
from kornia.geometry.transform import hflip, rotate, vflip
from torch import Tensor
from typing_extensions import override


# TODO: Test this class.
class RandomDiagonalFlip(K.RandomHorizontalFlip):
    @override
    def compute_transformation(
        self, input: Tensor, params: dict[str, Tensor], flags: dict[str, Any]
    ) -> Tensor:
        flip_mat: Tensor = torch.tensor(
            [[0, 1, 0], [1, 0, 0], [0, 0, 1]], device=input.device, dtype=input.dtype
        )

        return flip_mat.expand(input.shape[0], 3, 3)

    @override
    def apply_transform(
        self,
        input: Tensor,
        params: dict[str, Tensor],
        flags: dict[str, Any],
        transform: Tensor | None = None,
    ) -> Tensor:
        return rotate(vflip(input), angle=torch.tensor([90]))


# TODO: Test this class.
class RandomAntiDiagonalFlip(K.RandomHorizontalFlip):
    @override
    def compute_transformation(
        self, input: Tensor, params: dict[str, Tensor], flags: dict[str, Any]
    ) -> Tensor:
        w: int = int(params["forward_input_shape"][-1])
        h: int = int(params["forward_input_shape"][-2])
        flip_mat: Tensor = torch.tensor(
            [[0, -1, w - 1], [-1, 0, h - 1], [0, 0, 1]],
            device=input.device,
            dtype=input.dtype,
        )

        return flip_mat.expand(input.shape[0], 3, 3)

    @override
    def apply_transform(
        self,
        input: Tensor,
        params: dict[str, Tensor],
        flags: dict[str, Any],
        transform: Tensor | None = None,
    ) -> Tensor:
        return rotate(hflip(input), angle=torch.tensor([90]))
