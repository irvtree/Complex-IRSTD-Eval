"""Overall and source-wise binary segmentation metrics."""

from collections import defaultdict

import torch


class Accumulator:
    def __init__(self) -> None:
        self.intersection = self.union = self.predicted = self.target = 0.0
        self.sample_iou = self.positive_iou = 0.0
        self.samples = self.positive = self.negative = self.correct_negative = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction, target = prediction.bool().flatten(1), target.bool().flatten(1)
        intersection = (prediction & target).sum(1).double()
        predicted, targets = prediction.sum(1).double(), target.sum(1).double()
        union = predicted + targets - intersection
        positives = targets > 0
        self.intersection += intersection.sum().item()
        self.union += union.sum().item()
        self.predicted += predicted.sum().item()
        self.target += targets.sum().item()
        self.sample_iou += torch.where(union > 0, intersection / union, 0).sum().item()
        self.positive_iou += torch.where(positives, intersection / union.clamp_min(1), 0).sum().item()
        self.samples += target.shape[0]
        self.positive += positives.sum().item()
        negatives = ~positives
        self.negative += negatives.sum().item()
        self.correct_negative += (negatives & (predicted == 0)).sum().item()

    def compute(self) -> dict[str, float | int]:
        precision = self.intersection / self.predicted if self.predicted else 0.0
        recall = self.intersection / self.target if self.target else 0.0
        return {
            "iou": self.intersection / self.union if self.union else 0.0,
            "niou": self.sample_iou / self.samples if self.samples else 0.0,
            "niou_positive": self.positive_iou / self.positive if self.positive else 0.0,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "negative_image_accuracy": self.correct_negative / self.negative if self.negative else 0.0,
            "samples": self.samples,
            "positive_samples": self.positive,
            "negative_samples": self.negative,
        }


class SourcewiseMetrics:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.groups = defaultdict(Accumulator)

    def update(self, probabilities: torch.Tensor, target: torch.Tensor, sources: list[str] | tuple[str, ...]) -> None:
        prediction = probabilities > self.threshold
        self.groups["overall"].update(prediction, target)
        for source in set(sources):
            indices = [index for index, value in enumerate(sources) if value == source]
            self.groups[source].update(prediction[indices], target[indices])

    def compute(self) -> dict[str, dict[str, float | int]]:
        return {name: value.compute() for name, value in sorted(self.groups.items())}
