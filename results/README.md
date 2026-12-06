# Result records

This directory contains compact paper-facing records only. Checkpoints,
predictions, and per-epoch logs are deliberately excluded.

`single_frame/table5_seed42_best_iou.csv` is the seed-42 diagnostic snapshot
selected by evaluation-set IoU. It must not be interpreted as an unbiased hidden
test result. The unified runner's formal three-seed protocol instead evaluates
fixed final-epoch checkpoints.

Dynamic-range CSV files were exported from the completed experiment summaries.
Machine-local run directories and checkpoint paths were removed.

FPS uses batch-one FP32 model-forward timing on an NVIDIA A100: five warm-up
iterations followed by 15 CUDA-event timed iterations. Input transfer,
preprocessing, postprocessing, and metric computation are excluded.
