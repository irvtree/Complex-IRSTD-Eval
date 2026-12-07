# Single-frame unified evaluation protocol

- Complete 512 x 512 frames are used without cross-split sampling.
- The fixed split contains 3,271 training and 1,381 evaluation images.
- Protocol seeds are 42, 1337, and 2727; Table 5 uses the recorded seed-42
  snapshot.
- Every method uses probability threshold 0.5.
- All trainable parameters start from random initialization.
- SAM-SPL alone loads generic SAM2.1 Hiera-Tiny weights into a frozen SAM trunk.
- No IRSTD-trained checkpoint may initialize a benchmark run.
- Negative images remain in the evaluation and contribute to false-alarm
  statistics.

The unified runner evaluates the final-epoch `last.pt`. The paper snapshot also
records best-IoU diagnostic checkpoints; when reported, those values must be
labelled as evaluation-set-selected and not as unbiased test results.

Per-method settings are stored in `configs/single_frame_methods.json`.
