# Omma: End-to-End Computer Vision Tools

## Introduction

Omma is a PyTorch framework for end-to-end computer vision applications.
It was born out of a desire to build models in a straightforward, reproducible, and data-safe manner, particularly
without having to copy and paste potentially dubious boilerplate code from project to project.
This allows practitioners to focus on the specifics of their particular use case and let Omma handle the rest.

So, does Omma aim to replace the current state of the art?
In short, the answer to this question is an emphatic "no".
The core objective of Omma is to simply integrate relevant tools from various libraries under a common, extensible, and
user-friendly API to facilitate efficient prototyping.

## Features

Have you ever found yourself having to import 10 different libraries just to define your dataset, model, and training
loop, even for relatively standard projects?
How much application-unrelated code did you have to write to get these libraries to cooperate?
Omma does away with most — if not all — of this by providing:

[//]: # (TODO: Should we make the datasets compatible with Torchvision?)

[//]: # (TODO: Check provider names.)

[//]: # (TODO: Mention inference features.)

- Standard dataset implementations for classification, object detection, and semantic segmentation, inspired by
  Torchvision.
- Full-featured accompanying PyTorch Lightning DataModules with built-in augmentation support using Kornia, including
  numerous custom intensity and geometric transforms.
- Full^(*)^ integration with industry-standard model providers, with more to come soon:
    - Torchvision
    - timm
    - Segmentation Models PyTorch
- Full^(*)^ support for pretrained model weights, regardless of the specified number of input and ouput classes and
  input channels.
- Full-featured PyTorch Lightning LightningModules for all supported tasks, with built-in scalar metric and figure
  logging using Torchmetrics and TensorBoard.
- Automatic utilities for efficient and reproducible training.
- Extensive tooling and instrumentation support for hyperparameter tuning using Optuna.

## Object Detection

- Full-featured plotting and tracking tools using Supervision.