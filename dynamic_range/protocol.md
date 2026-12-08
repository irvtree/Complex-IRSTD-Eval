# High-dynamic-range preprocessing protocol

The preprocessing study preserves the same FLIR ADAS sample identities and
annotations across image domains. Each method is applied to both training and
evaluation splits for matched-domain training. Evaluation shares the same
confidence threshold, maximum-detection setting, category mapping, and COCO
metric implementation.

Prepare the common three-class layout:

```bash
python data/tools/prepare_flir.py \
  --raw-root data/FLIR_ADAS/raw \
  --manifest data/configs/flir_dataset.json \
  --classes person bike car
```

Generate a preprocessing domain:

```bash
python dynamic_range/tools/prepare_flir_raw_variant.py \
  --method percentile_linear \
  --source-split data/FLIR_ADAS/raw/images_thermal_val \
  --output-root data/FLIR_ADAS/derived/percentile_p01_p99
```

`dynamic_range/tools/prepare_flir_matched_variant.py` applies identical parameters to the
training split. Generated manifests record source hashes, parameters, runtime,
and output hashes. `dynamic_range/tools/run_flir_8method_training_matrix.py` orchestrates
matched-domain training; the evaluation scripts implement the corresponding
frozen-detector and matched-domain comparisons.

Preview the full matched-domain matrix before launching it:

```bash
python dynamic_range/tools/run_flir_8method_training_matrix.py \
  --gpus 0,1,2,3 \
  --max-runs-per-gpu 1 \
  --run-tag reproduction \
  --dry-run
```

Remove `--dry-run` to generate missing domains and launch the selected
detectors. Use `--detectors pconv` or `--detectors rtdetr` to run one detector
family. Outputs are isolated by `--run-tag`; an existing historical run is
never selected implicitly.
