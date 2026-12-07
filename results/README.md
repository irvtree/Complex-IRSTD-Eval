# Result records

This directory contains compact CSV records used to prepare the paper tables.
Checkpoints, prediction masks, and training logs are not stored in Git.

## Single-frame comparison

`single_frame/table5_seed42_best_iou.csv` contains the available seed-42
best-IoU snapshot. Because the checkpoint was selected on the fixed evaluation
split, the file is labelled as an evaluation-selected result. Use the unified
runner's final-epoch, three-seed summaries for protocol-level reproduction.

## High-dynamic-range preprocessing

The files under `dynamic_range/` contain the exported detector comparisons for
the eight preprocessing domains. Machine-local checkpoint and log paths were
removed.

FPS was measured with batch-one FP32 model-forward timing on an NVIDIA A100,
using five warm-up iterations and 15 CUDA-event timed iterations. Input
transfer, preprocessing, postprocessing, and metric computation were outside
the timed region.
