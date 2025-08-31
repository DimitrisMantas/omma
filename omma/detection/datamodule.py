import os
import warnings
from collections.abc import Iterable
from os import PathLike
from typing import ClassVar, Final, Never, cast

import kornia.augmentation as K
import lightning
import lightning.pytorch.trainer.states
import matplotlib.figure
import torch
from kornia.augmentation import ImageSequential
from kornia.augmentation.base import _AugmentationBase
from lightning import LightningDataModule
from torch.utils.data import DataLoader
from typing_extensions import override

from omma.detection.dataset import (
    DatasetSplit,
    ObjectDetectionBatch,
    ObjectDetectionDataset,
    ObjectDetectionSample,
    ObjectDetectionSampleKey,
    PlasticObjectDetectionDataset,
    TensorDict,
)
from omma.transforms.utils import build_inverse_normalization

IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)


# TODO: Compare with TorchGeo implementation.
def object_detection_collate_fn(
    samples: list[ObjectDetectionSample],
) -> ObjectDetectionBatch:
    target_keys = [k for k in samples[0].keys() if k != "image"]
    target_keys = cast(list[ObjectDetectionSampleKey], target_keys)

    targets = {}
    for k in target_keys:
        # Process only the keys which appear in every sample.
        # TODO: The TorchGeo implementation also handles cases where there are no labels.
        if all(k in sample for sample in samples):
            targets[k] = [sample[k] for sample in samples]

    return ObjectDetectionBatch(
        image=torch.stack([sample["image"] for sample in samples]),
        **targets,
    )


# TODO: Compare with TorchGeo implementation.
def object_detection_unbind_fn(
    batch: ObjectDetectionBatch,
) -> list[ObjectDetectionSample]:
    images = batch["image"]
    # TODO: Rename this variable once the OCD goes away...
    batchs = images.shape[0]

    target_keys = [k for k in batch.keys() if k != "image"]
    target_keys = cast(list[ObjectDetectionSampleKey], target_keys)

    samples = []
    for i in range(batchs):
        sample = ObjectDetectionSample(
            image=images[i],
            **{
                k: batch[k][i]
                for k in target_keys
                # Process only the keys which appear in every sample.
                if len(batch[k]) == batchs
            },
        )
        samples.append(sample)

    return samples


# TODO: Review this function.
def append_torchvision_model_outputs_to_batch(
    batch: ObjectDetectionBatch, outputs
) -> None:
    # TODO: Refactor this into a single loop.
    batch["prediction_bbox_xyxy"] = [output["boxes"] for output in outputs]
    batch["prediction_label"] = [output["labels"] for output in outputs]
    batch["prediction_score"] = [output["scores"] for output in outputs]


class ObjectDetectionDataModule(LightningDataModule):
    train_transform: ClassVar[K.AugmentationSequential | None] = None
    valid_transform: ClassVar[K.AugmentationSequential | None] = None
    test_transform: ClassVar[K.AugmentationSequential | None] = None

    train_inverse_transform: ClassVar[K.AugmentationSequential | None] = None
    valid_inverse_transform: ClassVar[K.AugmentationSequential | None] = None
    test_inverse_transform: ClassVar[K.AugmentationSequential | None] = None

    def __init__(
        self,
        dataset_cls: type[ObjectDetectionDataset],
        root: str | PathLike[str],
        debug: bool = False,
        download: bool = False,
        overwrite: bool = False,
        checksum: bool = False,
        batch_size: int = 1,
        num_workers: int | None = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        prefetch_factor: int | None = None,
        persistent_workers: bool | None = None,
    ) -> None:
        super().__init__()

        self.dataset_cls = dataset_cls
        self.root = root
        self.debug = debug
        self.download = download
        self.overwrite = overwrite
        self.checksum = checksum
        self.batch_size = batch_size
        self.num_workers = self._configure_num_workers(num_workers)
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = self._configure_persistent_workers(persistent_workers)

        self.train_dataset: ObjectDetectionDataset | None = None
        self.valid_dataset: ObjectDetectionDataset | None = None
        self.test_dataset: ObjectDetectionDataset | None = None

    @override
    def prepare_data(self) -> None:
        if self.download:
            self.dataset_cls.download(
                self.root,
                overwrite=self.overwrite,
                checksum=self.checksum,
            )

    @override
    def setup(self, stage: str) -> None:
        if self.trainer is None:
            warnings.warn(
                f"The DataModule is not associated with a Trainer."
                f" "
                f"Automatic forward transforms have been disabled.",
                UserWarning,
            )

        if stage == lightning.pytorch.trainer.states.TrainerFn.FITTING:
            self.train_dataset = self.dataset_cls(
                self.root, split=DatasetSplit.TRAIN, debug=self.debug
            )
            self.valid_dataset = self.dataset_cls(
                self.root, split=DatasetSplit.VALID, debug=self.debug
            )
        elif stage == lightning.pytorch.trainer.states.TrainerFn.VALIDATING:
            self.valid_dataset = self.dataset_cls(
                self.root, split=DatasetSplit.VALID, debug=self.debug
            )
        elif stage == lightning.pytorch.trainer.states.TrainerFn.TESTING:
            self.test_dataset = self.dataset_cls(
                self.root, split=DatasetSplit.TEST, debug=self.debug
            )

    @override
    def on_after_batch_transfer(
        self, batch: TensorDict, dataloader_idx: int
    ) -> TensorDict:
        if self.trainer is None:
            raise RuntimeError("The DataModule is not associated with a Trainer.")

        if self.trainer.training:
            transform = self.train_transform
        elif self.trainer.validating or self.trainer.sanity_checking:
            transform = self.valid_transform
        elif self.trainer.testing:
            transform = self.test_transform
        elif self.trainer.predicting:
            self._raise_on_inference()
        else:
            if self.trainer.interrupted:
                raise RuntimeError("The associated Trainer has been interrupted.")
            raise RuntimeError(f"The associated Trainer is not running.")

        if transform is not None:
            batch = transform(batch)

        return batch

    @override
    def train_dataloader(self) -> DataLoader[TensorDict]:
        return self._build_dataloader(DatasetSplit.TRAIN)

    @override
    def val_dataloader(self) -> DataLoader[TensorDict]:
        return self._build_dataloader(DatasetSplit.VALID)

    @override
    def test_dataloader(self) -> DataLoader[TensorDict]:
        return self._build_dataloader(DatasetSplit.TEST)

    @override
    def predict_dataloader(
        self,
    ) -> Never:
        self._raise_on_inference()

    def plot(self, sample: ObjectDetectionSample) -> matplotlib.figure.Figure | None:
        dataset: ObjectDetectionDataset | None = None
        for split in DatasetSplit:
            dataset, transform = (
                getattr(self, f"{split}_dataset"),
                getattr(self, f"{split}_inverse_transform"),
            )
            if dataset is not None:
                break

        if dataset is None:
            warnings.warn(
                f"No associated dataset has been initialized."
                f" "
                f"Hint: If using the DataModule with no associated Trainer, ensure that the 'setup()' hook has been called with 'fit', 'validate', or 'test' as the 'stage argument.",
                UserWarning,
            )
            return None

        # This can happen if the dataset is split using PyTorch utilities.
        if isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset

        if transform is not None:
            #  TODO: We basically do this because the transforms are applied after the batch has been transferred to the correct device, but this hook is called by the Trainer. Hence, when the DataModule is not associated with a Trainer, no forward transforms are applied automatically. Maybe transform on another hook if there is no Trainer?
            if self.trainer is None:
                warnings.warn(
                    "The DataModule is not associated with a Trainer."
                    f" "
                    f"No inverse transform will be applied to the provided sample."
                    f" "
                    f"Hint: When the 'DataModule' is used with no associated Trainer, automatic forward transforms are disabled."
                    f" "
                    f"If the provided sample has been manually transformed, the user is responsible for applying the corresponding inverse before plotting it.",
                    UserWarning,
                )
            sample = transform(sample)

        if not hasattr(dataset, "plot"):
            warnings.warn(
                f"The DataModule is not associated with a Dataset with a 'plot()' method."
                f" "
                f"Plotting has been disabled.",
                UserWarning,
            )
            return None

        return dataset.plot(sample)

    def _build_dataloader(self, split: DatasetSplit) -> DataLoader[TensorDict]:
        dataset = getattr(self, f"{split}_dataset")

        if dataset is None:
            raise RuntimeError(
                f"The associated { {k: v for k, v in zip(DatasetSplit, ['training', 'validation', 'test'])}[split] } dataset has not been initialized."
            )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=split == DatasetSplit.TRAIN,
            num_workers=self.num_workers,
            collate_fn=object_detection_collate_fn,
            pin_memory=self.pin_memory,
            drop_last=split == DatasetSplit.TRAIN and self.drop_last,
            # TODO: Check if this results in the same transforms.
            generator=torch.Generator().manual_seed(0),
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
        )

    def _configure_num_workers(self, num_workers: int | None) -> int:
        max_workers = max(0, os.cpu_count() // 2)
        if num_workers is None:
            return min(self.batch_size, max_workers)
        elif self.batch_size > max_workers:
            warnings.warn(
                f"The specified number of worker processes: {num_workers} is smaller than the corresponding batch size: {self.batch_size}.",
                UserWarning,
            )
        elif self.batch_size < max_workers <= max_workers:
            warnings.warn(
                f"The specified number of worker processes: {num_workers} is larger than the corresponding batch size: {self.batch_size}."
                f" "
                f"Hint: Improved data loading performance due to excess workers is not guaranteed.",
                UserWarning,
            )
        elif max_workers <= max_workers:
            warnings.warn(
                f"The specified number of worker processes: {num_workers} is larger than half the total number of logical CPUs in the system."
                f" "
                f"Hint: Excess workers may lead to OOM errors due to excessive RAM paging."
                f" "
                f"See https://docs.pytorch.org/docs/stable/data.html#multi-process-data-loading for more information.",
                UserWarning,
            )
        return num_workers

    def _configure_persistent_workers(self, persistent_workers: bool | None) -> bool:
        if self.num_workers == 0 and persistent_workers:
            warnings.warn(
                f"No worker processes specified to be persisted.", UserWarning
            )
            return False
        else:
            return persistent_workers if persistent_workers is not None else False

    def _raise_on_inference(self) -> None:
        raise NotImplementedError(f"Inference is not currently supported.")


# TODO: Convert to a class to stop the type checker from complaining?
def AugmentationSequential(
    *transforms: _AugmentationBase | ImageSequential,
) -> K.AugmentationSequential:
    return K.AugmentationSequential(
        *transforms,
        # This is required when the sample is a Tensor mapping.
        data_keys=None,
        keepdim=True,
    )


# TODO: Convert to a class to stop the type checker from complaining?
def MinMaxScaleAndNormalize24BitImage(
    # ImageNet Statistics
    mean: float | Iterable[float] = IMAGENET_MEAN,
    std: float | Iterable[float] = IMAGENET_STD,
) -> K.AugmentationSequential:
    return AugmentationSequential(
        K.Normalize(mean=0, std=255), K.Normalize(mean=mean, std=std)
    )


class PlasticObjectDetectionDataModule(ObjectDetectionDataModule):
    train_transform = MinMaxScaleAndNormalize24BitImage().extend(
        [
            # TODO: Add random resizing and cropping augmentations.
            # https://github.com/roboflow/rf-detr/blob/f6a0ae0f86579b712615f2614cd0ec769e28b084/rfdetr/datasets/coco.py#L99
            # K.RandomHorizontalFlip(p=0.5)
        ]
    )
    valid_transform = MinMaxScaleAndNormalize24BitImage()
    test_transform = MinMaxScaleAndNormalize24BitImage()

    train_inverse_transform = build_inverse_normalization(train_transform)
    valid_inverse_transform = build_inverse_normalization(valid_transform)
    test_inverse_transform = build_inverse_normalization(test_transform)

    def __init__(
        self,
        root: str | PathLike[str],
        debug: bool = False,
        download: bool = False,
        overwrite: bool = False,
        checksum: bool = False,
        batch_size: int = 1,
        num_workers: int | None = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        prefetch_factor: int | None = None,
        persistent_workers: bool | None = None,
    ) -> None:
        super().__init__(
            PlasticObjectDetectionDataset,
            root,
            debug,
            download,
            overwrite,
            checksum,
            batch_size,
            num_workers,
            pin_memory,
            drop_last,
            prefetch_factor,
            persistent_workers,
        )
