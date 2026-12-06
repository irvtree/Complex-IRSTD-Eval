# High-dynamic-range preprocessing protocol

The preprocessing study preserves the same FLIR ADAS sample identities and
annotations across image domains. Each method is applied to both training and
evaluation splits for matched-domain training. Evaluation shares the same
confidence threshold, maximum-detection setting, category mapping, and COCO
metric implementation.

Prepare the common three-class layout:

```bash
python tools/prepare_flir.py \
  --raw-root /path/to/flir/archive \
  --manifest configs/flir_v2_archive.json \
  --classes person bike car
```

Generate a preprocessing domain:

```bash
python tools/prepare_flir_raw_variant.py \
  --method percentile_linear \
  --source-split datasets/FLIR_ADAS/processed/images/val \
  --output-root datasets/FLIR_ADAS/derived/percentile_p01_p99
```

`tools/prepare_flir_matched_variant.py` applies identical parameters to the
training split. Generated manifests record source hashes, parameters, runtime,
and output hashes. `tools/run_flir_8method_training_matrix.py` orchestrates
matched-domain training; the evaluation scripts implement the corresponding
frozen-detector and matched-domain comparisons.
