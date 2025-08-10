import kornia.augmentation as K


def build_inverse_normalization(
    transform: K.AugmentationSequential,
) -> K.AugmentationSequential:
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

    return K.AugmentationSequential(
        *list(reversed(normalization)),
        # This is required when the sample is a Tensor mapping.
        data_keys=None,
        keepdim=True,
    )
