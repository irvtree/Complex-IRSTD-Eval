# Command-line tools

Run every command from the repository root. All long-running launchers support
`--help`; the two experiment orchestrators also support `--dry-run`.

## Single-frame benchmark

| Command | Purpose |
|---|---|
| `irstd_unified.py` | list, check, train, resume, inspect, audit, and summarize the 12 methods |
| `prepare_irstd_combined.py` | combine the four source datasets using a fixed split |
| `resize_irstd_combined.py` | produce the validated 512 × 512 derivative |

## High-dynamic-range study

| Command | Purpose |
|---|---|
| `prepare_flir.py` | validate and normalize the cleaned FLIR layout |
| `prepare_flir_raw_variant.py` | generate one evaluation preprocessing domain |
| `prepare_flir_matched_variant.py` | apply one preprocessing method to train and evaluation splits |
| `run_flir_8method_training_matrix.py` | preview or launch the complete matched-domain matrix |
| `train_flir_yolov8_pconv.py` | train and evaluate one YOLOv8-PConv run |
| `train_flir_rtdetr_matched.py` | train and evaluate one RT-DETR-R18 run |
| `evaluate_flir_raw_preprocess.py` | evaluate frozen baseline detectors on one domain |
| `evaluate_flir_pconv_preprocess.py` | evaluate a supplied YOLOv8-PConv checkpoint across domains |
| `evaluate_coco_small.py` | compute shared COCO and tiny-target metrics |
| `visualize_flir_preprocessing.py` | export preprocessing comparison figures |

Dataset and environment locations may be overridden with `IRSTD_DATA_ROOT`,
`FLIR_DATA_ROOT`, `IRSTD_ENV_ROOT`, and `IRSTD_LOG_ROOT` as documented in
[`../docs/getting_started.md`](../docs/getting_started.md).
