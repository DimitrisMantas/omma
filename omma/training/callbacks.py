import warnings
from typing import Any

import lightning
import matplotlib.pyplot as plt
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.utilities.types import STEP_OUTPUT
from typing_extensions import override

from omma.detection.datamodule import (
    append_torchvision_model_outputs_to_batch,
    object_detection_unbind_fn,
)
from omma.detection.dataset import DatasetSplit


def create_metric_group(title: str, separator: str = "/") -> str:
    """Create a metric group for logging purposes.

    Args:
        title:
            The group title.
        separator:
            The separator between the title and each metric name in the group.

    Returns:
        The group basename,

    Examples:
        group = create_metric_group("train")

        # "train/"
        print(group)
    """
    return f"{title}{separator}"


class TrainingBatchVariabilityChecker(lightning.pytorch.callbacks.Callback):
    """Check whether the first training batch is the same at each epoch.

    The check is performed per input pixel.
    This helps detect frozen shuffle or transform issues stemming from improper random seeding.

    Note:
        For performance reasons, only the first batch is checked.
        Although, this is not an issue for most real-world datasets, the whole batch can be checked be enabling the 'exact' flag.

    Warning:
        Because the check is pixel-based, it is recommended that any training data augmentation pipeline is disabled before using this callback to test upstream components (e.g., the data shuffling order).
    """

    def __init__(self, exact: bool = False) -> None:
        self.prev_epoch = None
        self.prev_images = None

    @override
    def on_train_batch_end(
        self,
        trainer: Trainer,
        lightning_module: LightningModule,
        # TODO: What is the output value in our case?
        outputs: STEP_OUTPUT,
        # TODO: Should we narrow down the batch type?
        batch: Any,
        batch_index: int,
        dataloader_index: int = 0,
    ) -> None:
        curr_epoch = trainer.current_epoch
        curr_images = batch["image"]

        # Epoch 0
        if self.prev_images is None:
            # Initialize the lookup table.
            self.prev_epoch = curr_epoch
            self.prev_images = curr_images
            return

        # Epoch 1, 2,...
        if curr_epoch == self.prev_epoch:
            # Check once per epoch.
            return

        trainer.print(f"Checking batch: {batch_index} at epoch: {curr_epoch}...")
        trainer.print(
            f"Got the same batch in the same order over two consecutive epochs?: {torch.allclose(curr_images, self.prev_images)}"
        )

        self.prev_epoch = curr_epoch
        self.prev_images = curr_images


# TODO: Warn if the user requests more batches than there are in an epoch.
class TensorBoardPlotter(lightning.pytorch.callbacks.Callback):
    def __init__(
        self,
        num_batches: int = 10,
        sample_index: int = 0,
        plot_on_sanity_check: bool = True,
    ) -> None:
        super().__init__()

        self.num_batches = num_batches
        self.sample_index = sample_index
        self.plot_on_sanity_check = plot_on_sanity_check

    def plot_sample(
        self,
        trainer: Trainer,
        lightning_module: LightningModule,
        # TODO: What is the output value in our case?
        outputs: STEP_OUTPUT,
        # TODO: Should we narrow down the batch type?
        batch: Any,
        batch_index: int,
        dataloader_index: int,
        stage: DatasetSplit,
    ):
        # TODO: At this point, plotting is stepwise, with the frequency specified by the Trainer.
        # TODO: Perhaps we should plot only when the current epoch ends?
        # if not trainer._logger_connector.should_update_logs:
        #     return None

        if batch_index >= self.num_batches:
            return None

        logger = trainer.logger
        if logger is None:
            warnings.warn(
                f"The Trainer is not associated with a Logger."
                f" "
                f"Plotting has been disabled."
                f""
                f"Hint: Ensure that the Trainer has been instantiated with the corresponding default or '[.., TensorBoardLogger,...]' (i.e., an 'Iterable' containing 'TensorBoardLogger') as the 'logger' argument.'",
                UserWarning,
            )
            return None

        # Find TensorBoard.
        if not isinstance(logger, TensorBoardLogger):
            for l in trainer.loggers:
                if isinstance(l, TensorBoardLogger):
                    logger = l
                    break
            if not isinstance(logger, TensorBoardLogger):
                warnings.warn(
                    f"The Trainer is not associated with a TensorBoardLogger."
                    f" "
                    f"Plotting has been disabled."
                    f""
                    f"Hint: Ensure that the Trainer has been instantiated with the corresponding default or '[.., TensorBoardLogger,...]' (i.e., an 'Iterable' containing 'TensorBoardLogger') as the 'logger' argument.'",
                    UserWarning,
                )
                return None

        datamodule = getattr(trainer, "datamodule", None)
        # TODO: Use the appropriate Trainer method depending on the current running stage.
        if datamodule is None:
            raise RuntimeError(
                f"The Trainer is not associated with a DataModule."
                f" "
                f"Hint: Use the 'datamodule' instead of '*dataloaders' argument when calling the 'Trainer.fit()' method."
            )

        if not hasattr(datamodule, "plot"):
            warnings.warn(
                f"The Trainer is not associated with a DataModule with a 'plot()' method."
                f" "
                f"Plotting has been disabled.",
                UserWarning,
            )
            return None

        append_torchvision_model_outputs_to_batch(batch, outputs)

        samples = object_detection_unbind_fn(batch)
        sample_index = self.sample_index
        try:
            samples[sample_index]
        except IndexError:
            warnings.warn(
                f"The provided sample index: {self.sample_index} is larger than the corresponding batch size: {len(samples)}."
                f" "
                f"The first sample will be plotted instead."
            )
            sample_index = 0
        sample = samples[sample_index]

        fig = datamodule.plot(sample)
        if fig is not None:
            logger.experiment.add_figure(
                f"{create_metric_group(title='images')}{stage}_batch_{batch_index}_sample_{sample_index}",
                fig,
                global_step=trainer.global_step,
            )

        # TODO: Is this required?
        plt.close()

    @override
    def on_validation_batch_end(
        self,
        trainer: Trainer,
        lightning_module: LightningModule,
        # TODO: What is the output value in our case?
        outputs: STEP_OUTPUT,
        # TODO: Should we narrow down the batch type?
        batch: Any,
        batch_index: int,
        dataloader_index: int = 0,
    ) -> None:
        if trainer.sanity_checking:
            if not self.plot_on_sanity_check:
                return

        self.plot_sample(
            trainer,
            lightning_module,
            outputs,
            batch,
            batch_index,
            dataloader_index,
            DatasetSplit.VALID,
        )

    @override
    def on_test_batch_end(
        self,
        trainer: Trainer,
        lightning_module: LightningModule,
        # TODO: What is the output value in our case?
        outputs: STEP_OUTPUT,
        # TODO: Should we narrow down the batch type?
        batch: Any,
        batch_index: int,
        dataloader_index: int = 0,
    ) -> None:
        self.plot_sample(
            trainer,
            lightning_module,
            outputs,
            batch,
            batch_index,
            dataloader_index,
            DatasetSplit.TEST,
        )
