from abc import ABC, abstractmethod
from enum import StrEnum, auto
from typing import NotRequired, TypedDict

import torch
from typing_extensions import ReadOnly, override

# TODO: Add 'prepare_targets_for_torchvision_model'.

# TODO: Somehow the change in data types when the batch is passed around from/to TorchVision.


# TODO: Rename 'BBOX_XYXY' to 'BBOX' or 'XYXY' when Kornia is replaced.
class ObjectDetectionDataKeys(StrEnum):
    IMAGE = auto()
    BBOX_XYXY = auto()
    LABEL = auto()
    PREDICTION_BBOX_XYXY = auto()
    PREDICTION_LABEL = auto()
    PREDICTION_SCORE = auto()


class ObjectDetectionTargetT(TypedDict):
    # Tensor[(N, 4)]
    bbox_xyxy: ReadOnly[torch.Tensor]
    # Tensor[(N, )]
    label: ReadOnly[torch.Tensor]


# TODO: OCD
class SampleT(TypedDict):
    """The canonical data structure for object detection samples."""

    # Tensor[(C, H, W)]
    image: ReadOnly[torch.Tensor]
    # Tensor[(N, 4)]
    bbox_xyxy: ReadOnly[torch.Tensor]
    # Tensor[(N, )]
    label: ReadOnly[torch.Tensor]
    # Tensor[(M, 4)]
    prediction_bbox_xyxy: NotRequired[ReadOnly[torch.Tensor]]
    # Tensor[(M, )]
    prediction_label: NotRequired[ReadOnly[torch.Tensor]]
    # Tensor[(M, )]
    prediction_score: NotRequired[ReadOnly[torch.Tensor]]


# TODO: OCD
class BatchT(TypedDict):
    """The canonical data structure for object detection batches."""

    # Tensor[(B, C, H, W)]
    image: ReadOnly[torch.Tensor]
    # List[Tensor[(N, 4)]]
    bbox_xyxy: ReadOnly[list[torch.Tensor]]
    # List[Tensor[(N, )]]
    label: ReadOnly[list[torch.Tensor]]
    # List[Tensor[(M, 4)]]
    prediction_bbox_xyxy: NotRequired[ReadOnly[list[torch.Tensor]]]
    # List[Tensor[(M, )]]
    prediction_label: NotRequired[ReadOnly[list[torch.Tensor]]]
    # List[Tensor[(M, )]]
    prediction_score: NotRequired[ReadOnly[list[torch.Tensor]]]


# TODO: OCD
class BatchPredT(TypedDict):
    # List[Tensor[(M, 4)]]
    prediction_bbox_xyxy: ReadOnly[list[torch.Tensor]]
    # List[Tensor[(M, )]]
    prediction_label: ReadOnly[list[torch.Tensor]]
    # List[Tensor[(M, )]]
    prediction_score: ReadOnly[list[torch.Tensor]]


# TODO: Improve type hints.
class ModelVendor(ABC):
    @abstractmethod
    def format_for_model(self, batch: BatchT): ...

    @abstractmethod
    def parse_from_model(self, model_output) -> BatchPredT: ...


class ModelAdapter(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, vendor: ModelVendor) -> None:
        super().__init__()

        self.model = model
        self.format = vendor.format_for_model
        self.parse = vendor.parse_from_model

    def forward(self, batch: BatchT) -> BatchT:
        model_input = self.format(batch)
        raise NotImplementedError


class Torchvision(ModelVendor):
    @override
    def format_for_model(self, batch: BatchT):
        pass

    @override
    def parse_from_model(self, model_output) -> BatchPredT:
        pass
