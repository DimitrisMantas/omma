from enum import StrEnum, auto

import lightning
import rfdetr
import rfdetr.config
import rfdetr.models.lwdetr
import torch


class RFDETRSize(StrEnum):
    NANO = auto()
    SMALL = auto()
    MEDIUM = auto()


# TODO: Expose all component arguments.
def build_model(
    size: RFDETRSize = RFDETRSize.MEDIUM, num_classes: int = 90, resolution: int = 576
) -> rfdetr.models.lwdetr.LWDETR:
    lightning.seed_everything(0, workers=True, verbose=False)

    model_cls = getattr(rfdetr, f"RFDETR{size.title()}")
    model = model_cls(num_classes=num_classes, resolution=resolution)

    return model.model.model


if __name__ == "__main__":
    model = build_model().to("cuda")
    model.eval()

    input = torch.randn(1, 3, 576, 576).to("cuda")
    with torch.inference_mode():
        output = model(input)

    print(list(output.keys()))

    _ = 0
