import re
import warnings
from enum import StrEnum, auto
from typing import Final, cast

import torch
import torchvision
import torchvision.models.detection.backbone_utils

from omma.detection.api import BatchPredT, BatchT, ObjectDetectionDataKeys
from omma.detection.dataset import TensorDict
from omma.detection.models.torchvision.utils import GeneralizedRCNNTransformNoOp


def prepare_targets_for_torchvision_model(batch: BatchT) -> list[TensorDict]:
    batch_size = batch[ObjectDetectionDataKeys.IMAGE].shape[0]
    return [
        dict(
            boxes=batch[ObjectDetectionDataKeys.BBOX_XYXY][i],
            labels=batch[ObjectDetectionDataKeys.LABEL][i],
        )
        for i in range(batch_size)
    ]


# TODO: Review this function.
def append_torchvision_model_outputs_to_batch(
    batch: BatchT, outputs: BatchPredT
) -> None:
    # TODO: Refactor this into a single loop.
    batch["prediction_bbox_xyxy"] = [output["boxes"] for output in outputs]
    batch["prediction_label"] = [output["labels"] for output in outputs]
    batch["prediction_score"] = [output["scores"] for output in outputs]


# TODO: Replace this with a model registry once more tasks are implemented.
class ObjectDetectionModels(StrEnum):
    FASTER_RCNN = auto()
    FCOS = auto()
    RETINANET = auto()


class ObjectDetectionModel(torch.nn.Module):
    MODELS: Final[ObjectDetectionModels] = ObjectDetectionModels

    def __init__(
        self,
        model_name: str | ObjectDetectionModels,  # TODO: OCD
        # TODO: I think we are only allowed ResNet and MobileNet...
        backb_name: str,
        num_classes: int,
        model_weights: torchvision.models.WeightsEnum | None = None,
        backb_weights: torchvision.models.WeightsEnum | None = None,
        backb_train_depth: int | None = None,
        model_box_roi_dropout: float | None = None,
    ) -> None:
        super().__init__()

        # Validate the model name.
        try:
            model_name = self.MODELS(model_name)
        except ValueError as e:
            raise ValueError(
                f"The specified model name: '{model_name}' is invalid."
                f" "
                # TODO: Compile this.
                f"Hint: The supported {' '.join(re.findall('[A-Z][^A-Z]*', self.__class__.__name__))} are: '{[model.value for model in self.MODELS]}'."
            ) from e

        if model_name != self.MODELS.FASTER_RCNN:
            raise NotImplementedError("Only Faster R-CNN is currently supported.")

        # Resolve the default arguments regarding the pretrained weights and number of trainable backbone layers.
        # TODO: Let the user mix and match pretrained weights?
        if model_weights is not None:
            if backb_weights is not None:
                warnings.warn(
                    f"The model and corresponding backbone have been provided with separate pretrained weights."
                    f" "
                    f"The model weights will be used.",
                    UserWarning,
                )
            backb_weights = None

            temp_num_classes = len(model_weights.meta["categories"])
        else:
            temp_num_classes = num_classes

        backb_train_depth = (
            torchvision.models.detection.backbone_utils._validate_trainable_layers(
                is_trained=model_weights is not None or backb_weights is not None,
                trainable_backbone_layers=backb_train_depth,
                max_value=5,
                default_value=3,
            )
        )

        # Initialize the backbone.
        backb = cast(
            torchvision.models.ResNet,
            torchvision.models.get_model(
                backb_name, weights=backb_weights, norm_layer=torch.nn.BatchNorm2d
            ),
        )
        # The public equivalent of this function has a bug where the specified normalization layer is not propagated to the FPN, and therefore it gets initialized without one.
        backb = torchvision.models.detection.backbone_utils._resnet_fpn_extractor(
            backbone=backb,
            norm_layer=torch.nn.BatchNorm2d,
            trainable_layers=backb_train_depth,
        )

        # Initialize the model.
        # TODO: Extend the model constructors and move them to separate modules.
        if model_name == self.MODELS.FASTER_RCNN:
            anchor_generator = (
                torchvision.models.detection.faster_rcnn._default_anchorgen()
            )

            model = torchvision.models.detection.FasterRCNN(
                # TODO: Use the MobileNet equivalent if requested.
                backbone=backb,
                num_classes=temp_num_classes,
                rpn_anchor_generator=anchor_generator,
                rpn_head=torchvision.models.detection.rpn.RPNHead(
                    backb.out_channels,
                    anchor_generator.num_anchors_per_location()[0],
                    conv_depth=2,
                ),
                box_head=torchvision.models.detection.faster_rcnn.FastRCNNConvFCHead(
                    (backb.out_channels, 7, 7),
                    [256, 256, 256, 256],
                    [1024],
                    norm_layer=torch.nn.BatchNorm2d,
                ),
            )
        elif model_name == self.MODELS.FCOS:
            raise NotImplementedError
        elif model_name == self.MODELS.RETINANET:
            raise NotImplementedError

        # TODO: Should we throw an error if the weights don't match the model or just let Torchvision handle it?
        if model_weights is not None:
            model.load_state_dict(
                model_weights.get_state_dict(
                    # TODO: Should these parameters be configurable?
                    progress=True,
                    check_hash=True,
                )
            )

        # Replace the prediction head to output the specified number of classes.
        if temp_num_classes != num_classes:
            if model_name == self.MODELS.FASTER_RCNN:
                model.roi_heads.box_predictor = (
                    torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
                        in_channels=model.roi_heads.box_predictor.cls_score.in_features,
                        num_classes=num_classes,
                    )
                )
            else:
                model.head.classification_head.cls_logits = torch.nn.Conv2d(
                    in_channels=model.head.classification_head.cls_logits.in_channels,
                    out_channels=model.anchor_generator.num_anchors_per_location()[0]
                    * num_classes,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )

        # Add dropout at the end of the ROI head.
        if model_box_roi_dropout is not None:
            model.roi_heads.box_head[-1] = torch.nn.Sequential(
                model.roi_heads.box_head[-1], torch.nn.Dropout(model_box_roi_dropout)
            )

        # Disable the internal transform.
        model.transform = GeneralizedRCNNTransformNoOp()

        self.model = model

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
        return self.model(images, targets)
