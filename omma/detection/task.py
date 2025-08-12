import os
from enum import StrEnum, auto
from typing import Any, Literal

import lightning
import lightning.pytorch.loggers
import torch
import torchmetrics
import torchvision.models.detection
from lightning import LightningDataModule, LightningModule
from pytorch_lightning.utilities.types import OptimizerLRSchedulerConfig
from torch import FloatTensor, LongTensor, Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchmetrics import MetricCollection
from typing_extensions import override

from omma.detection.datamodule import PlasticObjectDetectionDataModule
from omma.detection.dataset import DatasetSplit, ObjectDetectionBatch, TensorDict
from omma.training.callbacks import (
    TensorBoardPlotter,
    create_metric_group,
)


def prepare_targets_for_torchvision_model(
    batch: ObjectDetectionBatch,
) -> list[TensorDict]:
    batch_size = batch["image"].shape[0]
    return [
        dict(boxes=batch["bbox_xyxy"][i], labels=batch["label"][i])
        for i in range(batch_size)
    ]


class TorchVisionObjectDetectionModel(StrEnum):
    FASTER_RCNN = auto()
    FCOS = auto()
    RETINA_NET = auto()
    # TODO: Torchgeo doesnt support ssd and ssd lite
    SSD = auto()
    SSD_LITE = auto()


class ObjectDetectionTask(LightningModule):
    # todo: type hints, especially for the supported modes
    train_monitor_name = f"{create_metric_group(title=DatasetSplit.TRAIN)}loss"
    train_monitor_mode = "min"

    # noinspection PyUnusedLocal
    def __init__(
        self,
        model: torch.nn.Module,
        # # Either a TorchVision detection model name or a previously initialized model.
        # framework: TorchVisionObjectDetectionModel | torch.nn.Module,
        # # The model backbone.
        # # This argument must be specified when a model name is provided.
        # # This argument is ignored when a previously initialized model is provided.
        # backbone: str | None = None,
        # # The pretrained weights to use for the entire model.
        # model_weights: torchvision.models.WeightsEnum | None = None,
        # # The pretrained weights to use for the entire model.
        # # TODO: What happens to the rest of the model?
        # bckbn_weights: torchvision.models.WeightsEnum | None = None,
        # # The number of target classes including the background.
        # num_classes: int | None = None,
        # TODO: Add trainable backbone layers and kwargs?
        optimizer: str | type[torch.optim.Optimizer] = "AdamW",
        optimizer_config: dict[str, Any] | None = None,
        lr_scheduler: str
        | type[torch.optim.lr_scheduler.LRScheduler] = "CosineAnnealingLR",
        lr_scheduler_config: dict[str, Any] | None = None,
        warmup_epochs: int = 0,
    ) -> None:
        super().__init__()
        # TODO: What should we ignore now that we have the model factory?
        self.save_hyperparameters(ignore="model")

        # The model must be an instance variable Lightning to recognise it.
        self.model = model
        self.train_metrics, self.valid_metrics, self.test_metrics = (
            self.configure_metrics()
        )

    @override
    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        super().on_load_checkpoint(checkpoint)

        model = self.model
        if model is None:
            return

        # Ensure the model and task modes are aligned.
        if model.training is not self.training:
            if self.training:
                model.train()
            else:
                model.eval()

    # TODO: Implement this method.
    @override
    def configure_model(self) -> None:
        super().configure_model()

    # noinspection PyMethodMayBeStatic
    def configure_metrics(
        self,
    ) -> tuple[
        torchmetrics.MetricCollection,
        torchmetrics.MetricCollection,
        torchmetrics.MetricCollection,
    ]:
        train_metrics = torchmetrics.MetricCollection(
            {"epoch_total_loss": torchmetrics.MeanMetric(nan_strategy="error")},
            prefix=create_metric_group(title=DatasetSplit.TRAIN),
        )

        valid_metrics = torchmetrics.MetricCollection(
            torchmetrics.detection.MeanAveragePrecision(
                # TODO: Check whether any additional metrics are required.
                # class_metrics=True,
                # extended_summary=True,
            ),
            prefix=create_metric_group(title=DatasetSplit.VALID),
        )
        test_metrics = valid_metrics.clone(
            prefix=create_metric_group(title=DatasetSplit.TEST)
        )

        return train_metrics, valid_metrics, test_metrics

    def resolve_metrics(self, stage: DatasetSplit) -> MetricCollection:
        return getattr(self, f"{stage}_metrics")

    def update_metrics(self, stage: DatasetSplit, predictions, targets) -> None:
        self.resolve_metrics(stage).update(predictions, targets)

    def compute_and_reset_metrics(self, stage: DatasetSplit) -> dict[str, Any] | Tensor:
        metrics = self.resolve_metrics(stage)
        scores = metrics.compute()
        metrics.reset()

        # todo: remove
        assert metrics is self.resolve_metrics(stage)
        assert id(metrics) == id(self.resolve_metrics(stage))

        return scores

    # noinspection PyMethodMayBeStatic
    def resolve_optim_module_cls_and_cfg(
        self,
        cls: str | type[Optimizer | LRScheduler],
        cfg: dict[str, Any] | None,
        parent_package,
    ) -> tuple[type[Optimizer | LRScheduler], dict[str, Any]]:
        cls = getattr(parent_package, cls, cls)
        cfg = cfg if cfg is not None else {}

        return cls, cfg

    def configure_optimizer(self) -> Optimizer:
        cls, cfg = self.resolve_optim_module_cls_and_cfg(
            cls=self.hparams.optimizer,
            cfg=self.hparams.optimizer_config,
            parent_package=torch.optim,
        )
        # Specify the model parameters manually.
        # This allows the user to not declare them in the task initializer unless they want to define parameter groups.
        params = cfg.pop("params", None)

        return cls(self.parameters() if params is None else params, **cfg)

    def configure_scheduler(self, optimizer: Optimizer) -> LRScheduler:
        warmup_epochs: int = self.hparams.warmup_epochs

        cls, cfg = self.resolve_optim_module_cls_and_cfg(
            cls=self.hparams.lr_scheduler,
            cfg=self.hparams.lr_scheduler_config,
            parent_package=torch.optim.lr_scheduler,
        )

        annealing_scheduler = cls(optimizer, **cfg)
        if warmup_epochs == 0:
            return annealing_scheduler

        # TODO: Give the user control of the initial learning rate and automatically infer whether the time unit is epochs or steps based on the corresponding information provided by the trainer.
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-6, total_iters=warmup_epochs
        )

        # TODO: Should the task prepend the warmup automatically or will it cause confusion to the user?
        # The warmup duration is included in the total training duration.
        # To prepend the warmup to the annealing schedule, the user should set the training duration in the trainer to 'N + W', where N and W is the duration of the annealing and warmup schedule, respectively.
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, annealing_scheduler],
            milestones=[warmup_epochs],
        )

    @override
    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        optimizer = self.configure_optimizer()
        scheduler = self.configure_scheduler(optimizer)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": self.train_monitor_name,
            },
        }

    @override
    def forward(
        self, images: Tensor, targets: list[TensorDict] | None = None
    ) -> list[TensorDict]:
        return self.model(images, targets)

    @override
    def training_step(
        self, batch: ObjectDetectionBatch, batch_index: int, dataloader_index: int = 0
    ) -> Tensor:
        # TODO: Refactor batch unpacking into a separate method to use at each step?
        images = batch["image"]
        targets = prepare_targets_for_torchvision_model(batch)

        # TODO: Refactor stepwise loss logging into separate methods?
        outputs = self(images, targets)

        self.log_dict(
            {
                f"{create_metric_group(title=DatasetSplit.TRAIN)}step_{k}": v.detach()
                for k, v in outputs.items()
            },
            sync_dist=True,
        )

        total_loss = sum(outputs.values())
        self.log(
            f"{create_metric_group(title=DatasetSplit.TRAIN)}step_total_loss",
            total_loss,
            prog_bar=True,
            sync_dist=True,
        )

        self.train_metrics.update(total_loss)

        return total_loss

    def inference_step(
        self, batch: ObjectDetectionBatch, stage: DatasetSplit
    ) -> dict[str, list[FloatTensor | LongTensor]]:
        images = batch["image"]
        targets = prepare_targets_for_torchvision_model(batch)

        outputs: dict[str, list[FloatTensor | LongTensor]]
        outputs = self(images)

        self.update_metrics(stage, predictions=outputs, targets=targets)

        # This is useful for plotting.
        return outputs

    @override
    def validation_step(
        self, batch: ObjectDetectionBatch, batch_index: int, dataloader_index: int = 0
    ) -> dict[str, list[FloatTensor | LongTensor]]:
        return self.inference_step(batch, stage=DatasetSplit.VALID)

    @override
    def test_step(
        self, batch: ObjectDetectionBatch, batch_index: int, dataloader_index: int = 0
    ) -> dict[str, list[FloatTensor | LongTensor]]:
        return self.inference_step(batch, stage=DatasetSplit.TEST)

    @override
    def on_train_epoch_end(self) -> None:
        scores = self.compute_and_reset_metrics(stage=DatasetSplit.TRAIN)
        self.log_dict(scores, sync_dist=True)

    def on_inference_epoch_end(self, stage: DatasetSplit) -> None:
        scores = self.compute_and_reset_metrics(stage)
        # Automatic logging is not supported with Metric objects which return nested dictionaries.
        # https://github.com/Lightning-AI/torchmetrics/issues/2683
        # https://github.com/microsoft/torchgeo/blob/ff02be912f8f41cea0eaa7d7252549d6e0898b1a/torchgeo/trainers/detection.py#L287
        scores.pop(f"{create_metric_group(title=stage)}classes", None)

        self.log_dict(scores, sync_dist=True)

    @override
    def on_validation_epoch_end(self) -> None:
        self.on_inference_epoch_end(stage=DatasetSplit.VALID)

    @override
    def on_test_epoch_end(self) -> None:
        self.on_inference_epoch_end(stage=DatasetSplit.TEST)


def enable_16bit_speedups():
    # Matrix Multiplications
    torch.backends.cuda.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.backends.cuda.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True

    # Scaled Dot-Product Attention
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)


def enable_32bit_speedups():
    # Convolutions
    torch.backends.cudnn.allow_tf32 = True

    # Matrix Multiplications
    torch.set_float32_matmul_precision(
        # Use TF32 or 2 x BF16 if supported.
        "high"
    )


def configure_environment() -> None:
    enable_16bit_speedups()
    enable_32bit_speedups()

    lightning.seed_everything(0, workers=True, verbose=False)


def train(
    task: LightningModule,
    datamodule: LightningDataModule,
    ckpt_path: str | os.PathLike | None = None,
    test: Literal["best", "last", False] = "best",
    **kwargs,
) -> lightning.Trainer:
    trainer = lightning.Trainer(**kwargs)
    # TODO: Check https://lightning.ai/docs/pytorch/stable/advanced/model_init.html.
    trainer.fit(task, datamodule=datamodule, ckpt_path=ckpt_path)
    if test:
        trainer.test(task, ckpt_path=test)
        raise NotImplementedError

    return trainer


# def test():
#     raise NotImplementedError


def infer():
    raise NotImplementedError


# We can't use BF/FP16 true-precision training directly because Kornia supports only FP16/32/64 and Matplotlib only FP32/64.
if __name__ == "__main__":
    for version in ["16-mixed", "bf16-mixed"]:
        configure_environment()

        NUM_EPOCHS = 100

        dm = PlasticObjectDetectionDataModule(
            root=r"C:\Users\Dimit\PycharmProjects\rfdetr\temp\data\DSAIE-PROJECT-PLASTIC-1",
            # debug=True,
            batch_size=2,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
        )

        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            # Pretrained weights are not supported when transfer learning.
            # weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            num_classes=len(dm.dataset_cls.class_names),
        )

        task = ObjectDetectionTask(model, lr_scheduler_config=dict(T_max=NUM_EPOCHS))

        train(
            task,
            datamodule=dm,
            test=False,
            precision=version,
            logger=lightning.pytorch.loggers.TensorBoardLogger(
                save_dir="./tests", name="logs"
            ),
            callbacks=[
                lightning.pytorch.callbacks.LearningRateMonitor(),
                # lightning.pytorch.callbacks.ModelCheckpoint(
                #     monitor=task.train_monitor_name,
                #     mode=task.train_monitor_mode,
                #     save_last=True,
                # ),
                # TODO: I don't have to explicitly provide a ModelSummary.
                lightning.pytorch.callbacks.RichModelSummary(),
                lightning.pytorch.callbacks.RichProgressBar(),
                TensorBoardPlotter(),
                # TrainingBatchVariabilityChecker(),
            ],
            # TODO: Check how this is transferred to the scheduler if it is not set.
            max_epochs=NUM_EPOCHS,
            benchmark=True,
        )
