# Masked Crop ResNet50 Training

This project uses the official UNIMIB train/test split and trains an image classifier on food-instance crops.

## Dataset Preparation

```powershell
python prepare_masked_dataset.py --root . --output-dir processed_masked_resnet50 --overwrite
```

The preprocessing step:

- reads `annotations.mat`, `final_food_list.mat`, `TrainingSet.mat`, and `TestSet.mat`
- keeps the 65 classes from `final_food_list.mat`
- preserves the official test split
- creates a tray-level validation split from the official training split
- applies polygon masks with a black background
- crops by bbox, then pads and resizes each crop to `224x224`

Outputs:

- `processed_masked_resnet50/train`
- `processed_masked_resnet50/val`
- `processed_masked_resnet50/test`
- `processed_masked_resnet50/manifest.csv`
- `processed_masked_resnet50/labels.json`
- `processed_masked_resnet50/summary.json`

## Training

Install dependencies:

```powershell
pip install -r requirements.txt
```

Train ResNet50:

```powershell
python train_resnet50.py --data-dir processed_masked_resnet50 --output-dir runs/resnet50_masked
```

For an RTX 3060 Laptop GPU with 6 GB VRAM, start with:

```powershell
python train_resnet50.py --data-dir processed_masked_resnet50 --output-dir runs/resnet50_masked --batch-size 16 --num-workers 0
```

Default training choices:

- model: ImageNet-pretrained ResNet50
- input size: `224x224`
- augmentation: light crop, flip, rotation, color jitter
- loss: weighted cross entropy
- optimizer: AdamW
- selection metric: validation macro F1

Training outputs:

- `runs/resnet50_masked/best_resnet50.pt`
- `runs/resnet50_masked/metrics.json`
- `runs/resnet50_masked/test_confusion_matrix.csv`
