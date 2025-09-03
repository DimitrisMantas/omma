from typing import Any, Final

import kornia.augmentation as K
import kornia.augmentation.base
from kornia.augmentation import ImageSequential
from kornia.augmentation.base import _AugmentationBase
from kornia.constants import DataKey

IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)


class AugmentationSequential(kornia.augmentation.AugmentationSequential):
    def __init__(
        self,
        *args: _AugmentationBase | ImageSequential,
        same_on_batch: bool | None = None,
        random_apply: int | bool | tuple[int, int] = False,
        random_apply_weights: list[float] | None = None,
        transformation_matrix_mode: str = "silent",
        extra_args: dict[DataKey, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(
            *args,
            # This is necessary when the input is a 'Tensor' dictionary.
            data_keys=None,
            same_on_batch=same_on_batch,
            keepdim=True,
            random_apply=random_apply,
            random_apply_weights=random_apply_weights,
            transformation_matrix_mode=transformation_matrix_mode,
            extra_args=extra_args,
        )


def build_inverse_normalization(
    transform: K.AugmentationSequential,
) -> AugmentationSequential:
    """Construct a denormalization pipeline from an existing sequential transform.

    Args:
        transform:
            The forward transform.

    Returns:
        An 'AugmentationSequential' container which applies to inverse of the normalization operations declared in the original transform in reverse order.

    Examples:
        import kornia.augmentation as K


        forward_transform = K.AugmentationSequential(
            # [0, 255] -> [0, 1]
            K.Normalize(mean=0, std=255),
            K.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )

        # This will first denormalize the image and then convert it to [0, 255].
        backward_transform = build_inverse_normalization(forward_transform)
    """
    normalization = [
        K.Denormalize(mean=module.flags["mean"], std=module.flags["std"])
        for module in transform.modules()
        if isinstance(module, K.Normalize)
    ]

    return AugmentationSequential(*list(reversed(normalization)))
