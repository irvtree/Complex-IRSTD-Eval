_base_ = ["DQ_5scale.py"]

# FLIR v2 three-class protocol: person, bike, car (contiguous IDs 0, 1, 2).
num_classes = 3
dn_labelbook_size = 3
# The upstream launcher uses 3 GPUs with batch_size=1 per GPU. A single-GPU
# batch of 3 preserves the original global batch and optimizer-step schedule.
batch_size = 3
train_image_set = "train"
val_image_set = "val"
letterbox_size = 640
val_epoch = list(range(24))
