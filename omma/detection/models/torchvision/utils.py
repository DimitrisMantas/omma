import torch
import torchvision.models.detection.transform
from typing_extensions import override


class GeneralizedRCNNTransformNoOp(
    torchvision.models.detection.transform.GeneralizedRCNNTransform
):
    def __init__(self) -> None:
        super().__init__(min_size=0, max_size=0, image_mean=[0], image_std=[1])

    @override
    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        return image

    @override
    def resize(
        self, image: torch.Tensor, target: dict[str, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | None:
        return image, target
