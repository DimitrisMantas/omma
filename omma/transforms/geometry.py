from typing import Any

import kornia.geometry.transform
import torch
from typing_extensions import override


# TODO: Test this class.
class RandomAntiDiagonalFlip(kornia.augmentation.RandomHorizontalFlip):
    @override
    def compute_transformation(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
    ) -> torch.Tensor:
        w: int = int(params["forward_input_shape"][-1])
        h: int = int(params["forward_input_shape"][-2])
        flip_mat: torch.Tensor = torch.tensor(
            [[0, -1, w - 1], [-1, 0, h - 1], [0, 0, 1]],
            device=input.device,
            dtype=input.dtype,
        )

        return flip_mat.expand(input.shape[0], 3, 3)

    @override
    def apply_transform(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return kornia.geometry.transform.rotate(
            kornia.geometry.transform.hflip(input), angle=torch.Tensor([-90])
        )


# TODO: Test this class.
class RandomDiagonalFlip(kornia.augmentation.RandomHorizontalFlip):
    @override
    def compute_transformation(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
    ) -> torch.Tensor:
        flip_mat: torch.Tensor = torch.tensor(
            [[0, 1, 0], [1, 0, 0], [0, 0, 1]], device=input.device, dtype=input.dtype
        )

        return flip_mat.expand(input.shape[0], 3, 3)

    @override
    def apply_transform(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return kornia.geometry.transform.rotate(
            kornia.geometry.transform.hflip(input), angle=torch.Tensor([+90])
        )
