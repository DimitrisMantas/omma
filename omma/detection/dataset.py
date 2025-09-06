import hashlib
import os
import pathlib
import sys
import warnings
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import StrEnum, auto
from os import PathLike
from typing import ClassVar, Literal, NotRequired, TypedDict

import cv2
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import PIL.ImageColor
import pycocotools.coco
import requests
import supervision as sv
import torch
import tqdm
from matplotlib.figure import Figure
from torch import FloatTensor, LongTensor, Tensor
from typing_extensions import ReadOnly

from omma.utils import disable_stdout, get_text_color

# TODO: Do not repeat keys.
ObjectDetectionSampleKey = Literal[
    "image",
    "bbox_xyxy",
    "label",
    "prediction_bbox_xyxy",
    "prediction_label",
    "prediction_score",
]

TensorDict = dict[str, Tensor]
TensorDictDataset = torch.utils.data.Dataset[TensorDict]


class DatasetSplit(StrEnum):
    TRAIN = auto()
    VALID = auto()
    TEST = auto()


# The required sample keys correspond to Kornia DataKey entries.
# DataKey.BBOX is NOT in XYXY NOR XYWH format!
class ObjectDetectionSample(TypedDict):
    image: ReadOnly[Tensor]
    bbox_xyxy: ReadOnly[FloatTensor]
    label: ReadOnly[LongTensor]
    # TODO: Subclass these to an 'ObjectDetectionModelOutput'?
    prediction_bbox_xyxy: NotRequired[ReadOnly[FloatTensor]]
    prediction_label: NotRequired[ReadOnly[LongTensor]]
    prediction_score: NotRequired[list[FloatTensor]]


# TODO: Do not repeat keys.
class ObjectDetectionBatch(TypedDict):
    image: ReadOnly[Tensor]
    bbox_xyxy: ReadOnly[list[FloatTensor]]
    label: ReadOnly[list[LongTensor]]
    prediction_bbox_xyxy: NotRequired[list[FloatTensor]]
    prediction_label: NotRequired[list[LongTensor]]
    prediction_score: NotRequired[list[FloatTensor]]


# TODO: Automatically unpack the target fields.
class ObjectDetectionTarget(TypedDict):
    bbox_xyxy: ReadOnly[FloatTensor]
    label: ReadOnly[LongTensor]


class ObjectDetectionDataset(TensorDictDataset, ABC):
    @property
    @abstractmethod
    def annotation_filename(self) -> str: ...

    class_names: ClassVar[Sequence[str] | None] = None
    class_colors: ClassVar[Sequence[str] | None] = None

    url: ClassVar[str | None] = None
    md5: ClassVar[str | None] = None

    def __init__(
        self,
        root: str | PathLike[str],
        split: DatasetSplit,
        cache: bool = False,
        debug: bool = False,
    ) -> None:
        """

        Args:
            root:
                The
            split:
            cache:
                Cache the results of 'self.__getitem__()'.
                Set to any positive integer to specify a particular cache size, 'True' for an unlimited cache size, or  'False' to disable sample caching.
            debug:
                Add debug information to samples drawn using 'self.__getitem__()'.
                When set to 'True', each sample will contain an additional 'index' and 'imname' keys, specifying its integer index and corresponding image filename, respectively.
                To enable CUDA serialization, the filename is represented by an integer array containing the Unicode representation of its individual characters.
        """
        self.root = root
        self.split = split
        self.debug = debug

        self.path = os.path.join(self.root, self.split)
        # Force silent dataset initialization.
        with disable_stdout():
            self.coco = pycocotools.coco.COCO(
                annotation_file=os.path.join(self.path, self.annotation_filename),
            )

        if self.class_colors is not None:
            self.class_palette = sv.ColorPalette.from_hex(self.class_colors)
            self.text_palette = sv.ColorPalette.from_hex(
                [get_text_color(color) for color in self.class_palette.colors]
            )

    @classmethod
    def download(
        cls,
        root: str | PathLike[str],
        overwrite: bool = False,
        checksum: bool = False,
    ) -> None:
        if cls.url is None:
            warnings.warn(
                "The 'url' class variable must be implemented for the 'download()' method to be available.",
                UserWarning,
            )
            return None

        os.makedirs(root, exist_ok=True)

        # TODO: Check 'Session' and 'Session.get()' parameters.
        with requests.Session() as session:
            response = session.get(cls.url, stream=True)
            response.raise_for_status()

        content_disposition = response.headers.get("Content-Disposition", "")

        filename = f"{cls.__name__}.zip"
        if "filename" in content_disposition:
            filename = content_disposition.rsplit("filename=", maxsplit=1)[-1].strip(
                '"'
            )

        filepath = os.path.join(root, filename)
        if os.path.isfile(filepath):
            if overwrite:
                warnings.warn(
                    f"The specified path: {filepath} exists in the system and the 'overwrite' flag has been enabled."
                    f" "
                    f"The dataset will be re-downloaded.",
                    UserWarning,
                )
            else:
                if checksum:
                    cls._verify_checksum(filepath)
                return None
        else:
            warnings.warn(
                f"The specified path: {filepath} does not exist in the system."
                f" "
                f"The status of the 'overwrite' flag will be ignored.",
                UserWarning,
            )

        os.makedirs(pathlib.Path(filepath).parent, exist_ok=True)

        with open(filepath, mode="wb") as f:
            with tqdm.tqdm(
                total=int(response.headers.get("Content-Length", 0)),
                unit="iB",
                unit_scale=True,
                desc=cls.url,
                leave=False,
                file=sys.stdout,
                unit_divisor=1024,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=None):
                    if not chunk:
                        continue
                    f.write(chunk)
                    pbar.update(len(chunk))

        if checksum:
            cls._verify_checksum(filepath)

        with zipfile.ZipFile(filepath, mode="r") as f:
            f.extractall(root)

    def __getitem__(self, index: int) -> ObjectDetectionSample:
        fpath, image = self._load_image(index)

        sample = ObjectDetectionSample(image=image, **self._load_target(index))
        if self.debug:
            sample["index"] = index
            sample["fpath"] = fpath

        return sample

    def __len__(self) -> int:
        return len(self.coco.imgs)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"\n\troot={pathlib.Path(self.root).resolve().as_posix()},"
            f"\n\tsplit={self.split},"
            f"\n) with {len(self)} items at {hex(id(self))}."
        )

    @torch.inference_mode()
    def plot(self, sample: ObjectDetectionSample) -> Figure | None:
        if self.class_names is None or self.class_colors is None:
            warnings.warn(
                "The 'class_names' and 'class_colors' class variables must be implemented for the 'plot()' method to be available.",
                UserWarning,
            )
            return None

        # (B) x C x W x H -> C x W x H
        image = sample["image"].detach().clone().cpu().squeeze(dim=0)

        image_min = image.min()
        image_max = image.max()

        # Convert the image to [0, 255] and cast to an unsigned 8-bit integer data type to interface with Supervision.
        # These checks handle potential numerical precision issues.
        num000 = torch.tensor(0).to(image.dtype)
        num001 = torch.tensor(1).to(image.dtype)
        num255 = torch.tensor(255).to(image.dtype)
        if (image_min >= 0 or torch.isclose(image_min, num000)) and (
            image_max <= 1 or torch.isclose(image_max, num001)
        ):
            # [0, 1]
            image = image.clamp(min=0, max=1) * 255
        elif (image_min >= 0 or torch.isclose(image_min, num000)) and (
            image_max <= 255 or torch.isclose(image_max, num255)
        ):
            # [0, 255]
            image = image.clamp(min=0, max=255)
        else:
            warnings.warn(
                f"The image data in the provided sample is not in [0, 1] nor [0, 255] ([{image_min:.2f}, {image_max:.2f}])."
                f" "
                f"The sample will not be plotted.",
                UserWarning,
            )
            return None
        image = image.to(dtype=torch.uint8)

        axes: np.ndarray[tuple[Literal[1, 2]], plt.Axes]
        figure, axes = plt.subplots(
            # TODO: Remove the hardcoded dictionary keys.
            ncols=1
            # There are no model outputs in the sample.
            if not ("prediction_bbox_xyxy" in sample and "prediction_label" in sample)
            else 2,
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        axes = np.asarray(axes).flatten()

        box_key: ObjectDetectionSampleKey
        label_key: ObjectDetectionSampleKey
        for (i, axis), (box_key, label_key) in zip(
            enumerate(axes),
            # TODO: Remove the hardcoded dictionary keys.
            [["bbox_xyxy", "label"], ["prediction_bbox_xyxy", "prediction_label"]],
        ):
            axis: plt.Axes

            labels = [self.class_names[label] for label in sample[label_key]]
            if i == 1:
                labels = [
                    f"{label} ({score:.2f})"
                    # TODO: Remove the hardcoded dictionary keys.
                    for label, score in zip(labels, sample["prediction_score"])
                ]

            imdata = image.numpy()
            # C x W x H -> W x H x C
            imdata = np.moveaxis(imdata, source=0, destination=-1)
            # RGB -> BGR
            # Supervision uses OpenCV under the hood, which expects BGR images.
            imdata = cv2.cvtColor(imdata, cv2.COLOR_RGB2BGR)

            # TODO: Reuse these objects if the image size hasn't changed.
            bbox_annotator = sv.BoxAnnotator(
                # This attribute is conditionally created but must exist at this point of execution.
                color=self.class_palette,
                thickness=sv.calculate_optimal_line_thickness(
                    resolution_wh=(image.shape[-1], image.shape[-2])
                ),
            )
            label_annotator = sv.LabelAnnotator(
                color=self.class_palette,
                text_color=self.text_palette,
                text_scale=sv.calculate_optimal_text_scale(
                    resolution_wh=(image.shape[-1], image.shape[-2])
                ),
                smart_position=True,
            )

            # Do not include the class scores to save time on data conversions.
            detections = sv.Detections(
                xyxy=sample[box_key].detach().clone().cpu().numpy(),
                class_id=sample[label_key].detach().clone().cpu().numpy(),
            )

            imdata = bbox_annotator.annotate(imdata, detections=detections)
            imdata = label_annotator.annotate(
                imdata, detections=detections, labels=labels
            )

            # BGR -> RGB
            imdata = cv2.cvtColor(imdata, cv2.COLOR_BGR2RGB)

            axis.imshow(imdata)

            figure.set_size_inches(
                # TODO: Check the padding size.
                image.shape[1] * 1.1 / figure.get_dpi() * len(axes),
                image.shape[2] * 1.1 / figure.get_dpi(),
            )

            axis.axis("off")
            axis.set_title("Ground Truth" if i == 0 else "Prediction")

        return figure

    @classmethod
    def _verify_checksum(cls, filepath: str) -> bool:
        md5 = hashlib.md5(open(filepath, mode="rb").read()).hexdigest()

        match = True
        if cls.md5 is None:
            warnings.warn(
                "The 'md5' class variable must be implemented for checksum verification to be available.",
                UserWarning,
            )
        elif md5 != cls.md5:
            match = False
            warnings.warn(
                f"The computed MD5 hash: {md5} does not match the expected checksum: {cls.md5}."
                f" "
                f"The dataset may be corrupted."
                f" "
                f"Hint: Consider re-downloading the dataset with the 'overwrite' flag enabled.",
                UserWarning,
            )

        return match

    def _load_image(self, index: int) -> tuple[str, Tensor]:
        path = os.path.join(
            self.path, self.coco.loadImgs(self.coco.getImgIds(index))[0]["file_name"]
        )

        # TODO: Replace with RasterIO?
        # Force 24-bit image format.
        with PIL.Image.open(path).convert("RGB") as f:
            image = np.asarray(f)
            # H x W x C -> C x H x W
            image = np.moveaxis(image, source=-1, destination=0)

            # Force writable tensor.
            return path, torch.tensor(image).float()

    def _load_target(self, index: int) -> ObjectDetectionTarget:
        annotations = self.coco.loadAnns(self.coco.getAnnIds(index))

        if not annotations:
            return ObjectDetectionTarget(
                bbox_xyxy=torch.zeros([0, 4]).float(),
                label=torch.zeros(
                    [
                        0,
                    ]
                ).long(),
            )

        boxes = []
        labels = []
        for annotation in annotations:
            # Do not modify the annotations in-place.
            bbox = list(annotation["bbox"])
            # XYWH -> XYXY
            # This conversion is not required, but is convenient because external libraries (e.g., TorchVision) expect the XYXY format.
            bbox[2] += bbox[0]
            bbox[3] += bbox[1]
            boxes.append(bbox)

            labels.append(annotation["category_id"])

        return ObjectDetectionTarget(
            bbox_xyxy=FloatTensor(boxes), label=LongTensor(labels)
        )


# TODO: Add verification functionality.
class CanalLitterDetectionDataset(ObjectDetectionDataset):
    annotation_filename = "_annotations.coco.json"

    # TODO: Check if this is available in the annotation file.
    class_names = (
        "Background",
        "Cap/Lid",
        "Cigarette Butt",
        "Drinking Can",
        "Food Packaging",
        "Food Wrapping",
        "PET Bottle",
        "Plastic Cup",
        "Plastic Film",
        "Styrofoam",
        "Undefined Hard Plastic",
    )
    class_colors = (
        "#000000",
        "#C7FC00",
        "#8622FF",
        "#FE0056",
        "#00FFCE",
        "#FF8000",
        "#00B7EB",
        "#FFFF00",
        "#FF00FF",
        "#0E7AFE",
        "#FFABAB",
    )

    url = "https://universe.roboflow.com/ds/AlC0AzokXW?key=JsVipTRD8i"
    md5 = "4d3241c2fc08cf8091eb7e5c5e691478"

    # @cache
    # @override
    # def __getitem__(self, index: int) -> ObjectDetectionSample:
    #     return super().__getitem__(index)


if __name__ == "__main__":
    import lightning
    import lightning.pytorch.trainer.states

    from omma.detection.datamodule import (
        CanalLitterDetectionDataModule,
        append_torchvision_model_outputs_to_batch,
        object_detection_unbind_fn,
    )
    from omma.detection.task import ObjectDetectionTask, configure_environment

    configure_environment()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    datamodule = CanalLitterDetectionDataModule(
        root=r"C:\Users\Dimit\PycharmProjects\rfdetr\temp\data\DSAIE-PROJECT-PLASTIC-1",
    )
    datamodule.prepare_data()
    datamodule.setup(stage=lightning.pytorch.trainer.states.TrainerFn.TESTING)

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
        weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
    )

    task: ObjectDetectionTask = ObjectDetectionTask.load_from_checkpoint(
        r"C:\Users\Dimit\PycharmProjects\rfdetr\detection\tests\lightning_logs\version_0\checkpoints\epoch=9-step=2750.ckpt",
        map_location=device,
        model=model,
    )
    task.freeze()

    for i, batch in enumerate(datamodule.test_dataloader()):
        if i > 0:
            break
        batch = datamodule.test_transform(batch)

        with torch.inference_mode():
            images = batch["image"].to(device)
            outputs = task(images)

            append_torchvision_model_outputs_to_batch(batch, outputs)

        datamodule.plot(object_detection_unbind_fn(batch)[0]).show()
