"""Pixel segmentation metrics used by ALCNet, including source-wise reports."""

from __future__ import annotations

from collections import defaultdict

import torch


class MetricAccumulator:
    def __init__(self) -> None:
        self.intersection = 0.0
        self.union = 0.0
        self.predicted = 0.0
        self.target = 0.0
        self.sample_iou_sum = 0.0
        self.positive_iou_sum = 0.0
        self.samples = 0
        self.positive_samples = 0
        self.negative_samples = 0
        self.correct_negative_samples = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.bool().flatten(1)
        target = target.bool().flatten(1)
        intersections = (prediction & target).sum(dim=1).double()
        predicted = prediction.sum(dim=1).double()
        targets = target.sum(dim=1).double()
        unions = predicted + targets - intersections
        self.intersection += intersections.sum().item()
        self.union += unions.sum().item()
        self.predicted += predicted.sum().item()
        self.target += targets.sum().item()
        self.sample_iou_sum += torch.where(unions > 0, intersections / unions, 0.0).sum().item()
        positive = targets > 0
        self.positive_iou_sum += torch.where(positive, intersections / unions.clamp_min(1), 0.0).sum().item()
        self.samples += target.shape[0]
        self.positive_samples += positive.sum().item()
        negative = ~positive
        self.negative_samples += negative.sum().item()
        self.correct_negative_samples += (negative & (predicted == 0)).sum().item()

    def compute(self) -> dict[str, float | int]:
        precision = self.intersection / self.predicted if self.predicted else 0.0
        recall = self.intersection / self.target if self.target else 0.0
        return {
            "iou": self.intersection / self.union if self.union else 0.0,
            "niou": self.sample_iou_sum / self.samples if self.samples else 0.0,
            "niou_positive": self.positive_iou_sum / self.positive_samples if self.positive_samples else 0.0,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "negative_image_accuracy": (
                self.correct_negative_samples / self.negative_samples if self.negative_samples else 0.0
            ),
            "samples": self.samples,
            "positive_samples": self.positive_samples,
            "negative_samples": self.negative_samples,
        }


class SourcewiseMetrics:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.accumulators: dict[str, MetricAccumulator] = defaultdict(MetricAccumulator)

    def update(self, logits: torch.Tensor, target: torch.Tensor, sources: list[str] | tuple[str, ...]) -> None:
        prediction = logits.sigmoid() > self.threshold
        self.accumulators["overall"].update(prediction, target)
        for source in set(sources):
            indices = [index for index, value in enumerate(sources) if value == source]
            self.accumulators[source].update(prediction[indices], target[indices])

    def compute(self) -> dict[str, dict[str, float | int]]:
        return {name: accumulator.compute() for name, accumulator in sorted(self.accumulators.items())}
