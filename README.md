# LVG-UAVSeg

[![IEEE Xplore](https://img.shields.io/badge/IEEE-Xplore-00629B)](https://ieeexplore.ieee.org/document/11769228)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICCWAMTIP72078.2026.11769228-blue)](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769228)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900)](https://developer.nvidia.com/cuda-toolkit)

Official implementation of **LVG-UAVSeg: Lightweight Vision–Language Guidance for UAV Semantic Segmentation**.

Published in **IEEE ICCWAMTIP 2026**.

**[IEEE Xplore](https://ieeexplore.ieee.org/document/11769228) | [DOI](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769228) | [Citation](#citation)**

LVG-UAVSeg is a lightweight semantic-segmentation framework for UAV imagery. It extends **SegFormer-B0** with frozen **CLIP-derived class embeddings** and introduces two semantic-guidance paths:

- Pixel–text similarity for semantic residual logits
- Semantic text-context fusion for guided segmentation features

The visual, guided, and similarity outputs are combined through a validation-tuned logit-fusion mechanism. The reported fixed-gate configuration uses $g=0.5$.

---

## Overview

UAV semantic segmentation is challenging because aerial images often contain small objects, large scale variations, visually similar categories, complex backgrounds, and class imbalance.

LVG-UAVSeg introduces frozen language-derived semantic information into a compact SegFormer-B0 segmentation framework without training a complete vision–language backbone.

The framework contains:

1. **SegFormer-B0 visual branch**  
   Extracts multi-scale visual features from UAV imagery.

2. **Frozen CLIP text encoder**  
   Produces semantic embeddings for the 24 segmentation classes.

3. **Pixel–text similarity branch**  
   Projects visual features into the CLIP embedding space and computes similarity with class embeddings.

4. **Semantic text-context fusion branch**  
   Combines text-derived semantic context with multi-scale visual features.

5. **Logit fusion**  
   Combines visual, guided, and similarity outputs for the final segmentation prediction.

The final prediction is expressed as:

$$
L_{\mathrm{final}} = L_v + gL_g + \alpha L_s
$$

where:

- $L_v$: visual logits
- $L_g$: language-guided logits
- $L_s$: similarity residual logits
- $g$: fusion gate
- $\alpha$: similarity-residual weight

For the reported fixed-gate configuration, validation calibration selected $g=0.5$.

---

## LVG-UAVSeg V2

The initial LVG-UAVSeg model was trained from an untrained 24-class SegFormer initialization.

LVG-UAVSeg V2 instead **warm-starts the visual branch from the trained SegFormer-B0 baseline checkpoint**.

The trained V2 checkpoint is evaluated using:

- Adaptive fusion
- Fixed-gate fusion with $g=0.5$

The fixed-gate evaluation uses the same trained V2 checkpoint and does not require separate retraining.

---

## Dataset

Experiments use the public **Semantic Drone Dataset**.

Official dataset:

https://ivc.tugraz.at/research-project/semantic-drone-dataset/

A total of **400 annotated images** are used with a fixed random seed of 42.

| Split | Images |
|---|---:|
| Training | 280 |
| Validation | 60 |
| Test | 60 |
| **Total** | **400** |

All image–mask pairs are resized to:

```text
512 × 512
```

The implementation uses **24 semantic classes**.

Pixels assigned label value `255` are ignored during evaluation.

The validation subset is used for checkpoint selection and fixed-gate calibration. The test subset is reserved for final performance evaluation.

> The raw Semantic Drone Dataset is not included in this repository. Users should obtain the dataset from the official source and place it in the expected directory or update the corresponding YAML configuration.

---

## Main Results

| Model | mIoU | Pixel Acc. | Mean Acc. | Macro Precision | Macro F1 | Time (ms/image) | Throughput (img/s) | Trainable Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SegFormer-B0 | 0.3795 | 0.8669 | 0.4386 | **0.7882** | 0.4522 | **51.13** | **19.56** | **3.72** |
| Adaptive LVG-UAVSeg V2 | 0.4061 | 0.8756 | 0.4766 | 0.7863 | 0.4791 | 71.24 | 14.04 | 4.19 |
| **Fixed-Gate LVG-UAVSeg** | **0.4087** | **0.8759** | **0.4887** | 0.7543 | **0.4847** | 71.23 | 14.04 | 4.19 |

Compared with the controlled SegFormer-B0 baseline, the fixed-gate configuration provides:

- **Absolute mIoU gain:** +0.0292
- **Relative mIoU improvement:** 7.70%
- **Mean Accuracy improvement:** 11.42%
- **Macro F1 improvement:** 7.18%

The accuracy improvement is accompanied by:

- Higher inference time
- Lower throughput
- More trainable parameters
- Lower Macro Precision

The reported results are based on one fixed 280/60/60 train–validation–test split.

---

## Checkpoint-Level Ablation

| Configuration | Val. mIoU | Test mIoU | Macro F1 (Test) |
|---|---:|---:|---:|
| Visual branch only | 0.3926 | 0.3871 | 0.4596 |
| Without guided branch | 0.3952 | 0.3896 | 0.4620 |
| Without similarity residual | 0.4141 | 0.4055 | 0.4782 |
| Adaptive fusion gate | 0.4150 | 0.4061 | 0.4791 |
| **Fixed gate (g = 0.5)** | **0.4224** | **0.4087** | **0.4847** |

These are checkpoint-level evaluations of components from the trained LVG-UAVSeg V2 checkpoint rather than independently retrained ablation models.

---

## Repository Structure

```text
LVG-UAVSeg/
│
├── configs/
│   ├── lvg_uavseg.yaml
│   ├── lvg_uavseg_v2.yaml
│   ├── lvg_uavseg_v2_fixed_gate.yaml
│   ├── lvg_uavseg_v2_val_ablation.yaml
│   ├── segformer_b0_baseline.yaml
│   └── requirements.txt
│
├── dataset/
│   └── splits/
│       ├── train.txt
│       ├── val.txt
│       └── test.txt
│
├── experiments/
│   └── lvg_uavseg_v1/
│       ├── evaluate_lvg_uavseg.py
│       ├── model_lvg_uavseg.py
│       ├── train_lvg_uavseg.py
│       ├── lvg_uavseg.yaml
│       └── lvg_uavseg/
│           ├── architecture_report.json
│           ├── best_validation_metrics.json
│           ├── experiment_config.yaml
│           ├── test_metrics.json
│           ├── test_per_class_metrics.csv
│           └── training_history.csv
│
├── scripts/
│   ├── dataset.py
│   ├── model_lvg_uavseg.py
│   ├── train_baseline.py
│   ├── train_lvg_uavseg.py
│   ├── evaluate_baseline.py
│   ├── evaluate_lvg_uavseg.py
│   └── evaluate_lvg_uavseg_ablation.py
│
├── .gitignore
├── LICENSE
└── README.md
```

---

# Setup and Reproduction

The following instructions describe the experimental workflow for reproducing the controlled SegFormer-B0 baseline and LVG-UAVSeg V2 evaluations.

The environment setup commands assume a Linux system with a compatible NVIDIA GPU and CUDA driver.

All commands should be executed from the repository root unless otherwise specified.

---

## 1. Clone the Repository

```bash
git clone https://github.com/rafrio99/LVG-UAVSeg.git
cd LVG-UAVSeg
```

---

## 2. Create a Python Environment

Create an isolated Python environment.

For example, using Conda:

```bash
conda create -n lvg_uavseg python=3.11 -y
conda activate lvg_uavseg
```

Python 3.11 is a suggested environment version. The original Python interpreter version is not specified in the published paper.

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages using the PyTorch CUDA 12.8 package index:

```bash
python -m pip install -r configs/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

The experiments were developed with:

```text
PyTorch:       2.11.0
CUDA:          12.8
Transformers:  5.14.1
```

The supplied requirements file contains the CUDA-enabled PyTorch and TorchVision packages:

```text
torch==2.11.0+cu128
torchvision==0.26.0+cu128
transformers==5.14.1
```

Verify the installation:

```bash
python -c "import torch, torchvision, transformers; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('Transformers:', transformers.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
```

Check package dependencies:

```bash
python -m pip check
```

Check GPU availability:

```bash
nvidia-smi
```

A compatible NVIDIA driver and CUDA-enabled PyTorch installation are required for the supplied GPU training and evaluation scripts.

> The requirements file records pinned experimental dependencies. Package availability and compatibility may vary across operating systems, Python versions, and hardware configurations.

---

## 3. Prepare the Semantic Drone Dataset

Download the dataset from the official source:

[Semantic Drone Dataset](https://ivc.tugraz.at/research-project/semantic-drone-dataset/)

Place the Semantic Drone Dataset training set at:

```text
dataset/raw/semantic_drone_dataset/training_set
```

The expected directory structure is:

```text
dataset/
│
├── raw/
│   └── semantic_drone_dataset/
│       └── training_set/
│           ├── images/
│           │   └── *.jpg
│           │
│           └── gt/
│               └── semantic/
│                   ├── class_dict.csv
│                   └── label_images/
│                       └── *.png
│
└── splits/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

The original RGB images and semantic label masks must have matching sample IDs.

The supplied V2 configuration expects:

```yaml
dataset:
  root: dataset/raw/semantic_drone_dataset/training_set
  class_csv: dataset/raw/semantic_drone_dataset/training_set/gt/semantic/class_dict.csv
  train_split: dataset/splits/train.txt
  val_split: dataset/splits/val.txt
  test_split: dataset/splits/test.txt
  num_classes: 24
  image_size: 512
  ignore_index: 255
```

The repository already contains the fixed dataset split files:

```text
dataset/splits/train.txt
dataset/splits/val.txt
dataset/splits/test.txt
```

These correspond to:

```text
Training:    280 images
Validation:   60 images
Test:         60 images
Total:       400 images
```

Verify the dataset and split files:

```bash
python - <<'PY'
from pathlib import Path

root = Path("dataset/raw/semantic_drone_dataset/training_set")

expected_counts = {
    "train": 280,
    "val": 60,
    "test": 60,
}

split_ids = {}

for split, expected_count in expected_counts.items():
    split_file = Path(f"dataset/splits/{split}.txt")

    assert split_file.is_file(), f"Missing split file: {split_file}"

    ids = [
        line.strip()
        for line in split_file.read_text().splitlines()
        if line.strip()
    ]

    assert len(ids) == expected_count, (
        f"{split}: expected {expected_count}, found {len(ids)}"
    )

    assert len(ids) == len(set(ids)), (
        f"Duplicate sample IDs found in {split}"
    )

    for sample_id in ids:
        image = root / "images" / f"{sample_id}.jpg"
        mask = root / "gt" / "semantic" / "label_images" / f"{sample_id}.png"

        assert image.is_file(), f"Missing image: {image}"
        assert mask.is_file(), f"Missing mask: {mask}"

    split_ids[split] = set(ids)

    print(f"{split}: {len(ids)} image-mask pairs verified")

assert not split_ids["train"] & split_ids["val"]
assert not split_ids["train"] & split_ids["test"]
assert not split_ids["val"] & split_ids["test"]

class_csv = root / "gt" / "semantic" / "class_dict.csv"

assert class_csv.is_file(), f"Missing class dictionary: {class_csv}"

print("Dataset structure: PASS")
print("Split counts: PASS")
print("Split overlap: NONE")
print("Image-mask pairing: PASS")
PY
```

If your dataset is stored elsewhere, update the dataset paths in the relevant YAML configurations, including `root` and `class_csv` where applicable.

Preserve the provided split files to reproduce the reported experimental protocol.

---

## 4. Prepare Local Model Resources

The baseline and LVG-UAVSeg V2 configurations expect local SegFormer and CLIP model resources.

Create the model directory:

```bash
mkdir -p models
```

The expected model locations are:

```text
models/
├── segformer_b0_24class_init/
└── clip_text_vit_b32/
```

These paths are defined in:

```text
configs/segformer_b0_baseline.yaml
configs/lvg_uavseg_v2.yaml
configs/lvg_uavseg_v2_fixed_gate.yaml
configs/lvg_uavseg_v2_val_ablation.yaml
```

The baseline configuration expects:

```yaml
model:
  name: models/segformer_b0_24class_init
  pretrained: true
```

The LVG-UAVSeg V2 configuration expects:

```yaml
model:
  visual_model_path: models/segformer_b0_24class_init
  text_model_path: models/clip_text_vit_b32
  visual_warm_start_checkpoint: checkpoints/segformer_b0_baseline/best.pt
  local_files_only: true
```

### SegFormer-B0 Requirements

The local SegFormer-B0 resource must:

- Be compatible with the Hugging Face Transformers SegFormer implementation.
- Contain the model configuration and model weights.
- Use a segmentation head with 24 output classes.
- Preserve compatibility with the baseline and LVG-UAVSeg V2 architecture.

### CLIP Requirements

The local CLIP resource must:

- Contain compatible CLIP text encoder weights.
- Include the required tokenizer and model configuration files.
- Provide 512-dimensional text embeddings.
- Support the frozen class-embedding extraction used by LVG-UAVSeg.

Relevant model resources:

- [SegFormer-B0](https://huggingface.co/nvidia/mit-b0)
- [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)

These links identify relevant upstream model families. They do not establish the exact original model revisions or initialization procedure used in the published experiments.

The original prepared local model resources are required for strict reproduction of the experimental initialization.

Large pretrained model files are intentionally excluded from GitHub.

If your model files are stored in another location, update the corresponding paths in all relevant YAML configurations.

Verify that both local model directories exist:

```bash
python - <<'PY'
from pathlib import Path

paths = [
    Path("models/segformer_b0_24class_init"),
    Path("models/clip_text_vit_b32"),
]

for path in paths:
    assert path.is_dir(), f"Missing model directory: {path}"
    assert (path / "config.json").is_file(), (
        f"Missing config.json: {path}"
    )
    print(f"Model directory found: {path}")

print("Basic model directory checks: PASS")
PY
```

This check verifies directory and configuration-file availability only. It does not verify the compatibility or identity of the model weights.

---

## 5. Train the SegFormer-B0 Baseline

The controlled baseline should be trained before LVG-UAVSeg V2 because the V2 visual branch is warm-started from the trained baseline.

The default baseline configuration uses:

```text
Epochs:          50
Batch size:       8
Learning rate:    6e-5
Weight decay:     0.01
Random seed:      42
```

Run:

```bash
python scripts/train_baseline.py \
  --config configs/segformer_b0_baseline.yaml
```

To select a specific GPU, for example GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_baseline.py \
  --config configs/segformer_b0_baseline.yaml
```

To resume baseline training from the latest available checkpoint:

```bash
python scripts/train_baseline.py \
  --config configs/segformer_b0_baseline.yaml \
  --resume
```

The expected baseline checkpoint directory is:

```text
checkpoints/segformer_b0_baseline/
```

The baseline checkpoint used by LVG-UAVSeg V2 is expected at:

```text
checkpoints/segformer_b0_baseline/best.pt
```

Verify that the checkpoint exists:

```bash
ls -lh checkpoints/segformer_b0_baseline/best.pt
```

The baseline training script supports overriding the number of epochs using `--epochs`.

However, the default configuration should be preserved when reproducing the reported experimental settings.

---

## 6. Evaluate the SegFormer-B0 Baseline

Run:

```bash
python scripts/evaluate_baseline.py \
  --config configs/segformer_b0_baseline.yaml \
  --checkpoint checkpoints/segformer_b0_baseline/best.pt
```

The baseline results are stored under:

```text
results/segformer_b0_baseline/
```

Reported baseline performance:

```text
mIoU:                 0.3795
Pixel Accuracy:       0.8669
Mean Accuracy:        0.4386
Macro Precision:      0.7882
Macro F1:             0.4522
```

---

## 7. Train LVG-UAVSeg V2

Once the baseline checkpoint is available, train LVG-UAVSeg V2:

```bash
python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml
```

To select a specific GPU, for example GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml
```

The V2 configuration warm-starts the visual branch using:

```yaml
visual_warm_start_checkpoint: checkpoints/segformer_b0_baseline/best.pt
```

The default LVG-UAVSeg V2 configuration uses:

```text
Epochs:                    30
Batch size:                32
Visual learning rate:      1e-5
Fusion learning rate:      5e-5
Weight decay:              0.01
Random seed:               42
```

To resume LVG-UAVSeg V2 training from the latest available checkpoint:

```bash
python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml \
  --resume
```

The number of epochs can also be explicitly specified:

```bash
python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml \
  --epochs 30
```

The expected checkpoint directory is:

```text
checkpoints/lvg_uavseg_v2/
```

Verify that the best checkpoint exists:

```bash
ls -lh checkpoints/lvg_uavseg_v2/best.pt
```

The same trained V2 checkpoint is used for adaptive-gate evaluation, fixed-gate evaluation, and checkpoint-level ablation.

---

## 8. Adaptive-Gate Evaluation

Evaluate the trained LVG-UAVSeg V2 model using its learned adaptive fusion gate:

```bash
python scripts/evaluate_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml \
  --checkpoint checkpoints/lvg_uavseg_v2/best.pt
```

The adaptive-gate results are stored under:

```text
results/lvg_uavseg_v2/
```

Reported adaptive-gate performance:

```text
mIoU:                 0.4061
Pixel Accuracy:       0.8756
Mean Accuracy:        0.4766
Macro Precision:      0.7863
Macro F1:             0.4791
```

---

## 9. Fixed-Gate Evaluation

The evaluation script supports replacing the learned adaptive gate with a fixed value through:

```text
--fixed-fusion-gate
```

For the reported fixed-gate result with $g=0.5$, use the dedicated fixed-gate configuration:

```bash
python scripts/evaluate_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2_fixed_gate.yaml \
  --checkpoint checkpoints/lvg_uavseg_v2/best.pt \
  --fixed-fusion-gate 0.5
```

The fixed-gate results are stored under:

```text
results/lvg_uavseg_v2_fixed_gate/
```

Using the dedicated fixed-gate configuration keeps the adaptive and fixed-gate evaluation results in separate directories.

| Evaluation | Output Directory |
|---|---|
| Adaptive gate | `results/lvg_uavseg_v2/` |
| Fixed gate | `results/lvg_uavseg_v2_fixed_gate/` |

Reported fixed-gate performance:

```text
mIoU:                 0.4087
Pixel Accuracy:       0.8759
Mean Accuracy:        0.4887
Macro Precision:      0.7543
Macro F1:             0.4847
```

The fixed-gate evaluation uses the same trained LVG-UAVSeg V2 checkpoint.

No additional training is performed.

The gate value of 0.5 was selected using validation performance before final test evaluation.

---

## 10. Run Checkpoint-Level Ablation

The ablation script evaluates component settings from the trained LVG-UAVSeg V2 checkpoint.

The evaluated configurations include:

- Full LVG-UAVSeg V2 with adaptive fusion
- Visual branch only
- Without similarity residual
- Without guided branch
- Fixed fusion gate with g = 0.5

Both validation and test evaluations are required to reproduce the reported checkpoint-level ablation table.

### 10.1 Validation Ablation

The supplied validation-ablation configuration directs the evaluation script to the validation split.

Run:

```bash
python scripts/evaluate_lvg_uavseg_ablation.py \
  --config configs/lvg_uavseg_v2_val_ablation.yaml \
  --checkpoint checkpoints/lvg_uavseg_v2/best.pt
```

The ablation script writes its outputs to:

```text
results/lvg_uavseg_v2/ablation/
```

Preserve the validation results before running test ablation:

```bash
mkdir -p results/lvg_uavseg_v2/ablation_validation

cp -a results/lvg_uavseg_v2/ablation/. \
  results/lvg_uavseg_v2/ablation_validation/
```

### 10.2 Test Ablation

Run the same ablation script using the standard V2 configuration:

```bash
python scripts/evaluate_lvg_uavseg_ablation.py \
  --config configs/lvg_uavseg_v2.yaml \
  --checkpoint checkpoints/lvg_uavseg_v2/best.pt
```

Preserve the test results:

```bash
mkdir -p results/lvg_uavseg_v2/ablation_test

cp -a results/lvg_uavseg_v2/ablation/. \
  results/lvg_uavseg_v2/ablation_test/
```

### 10.3 Ablation Output Structure

```text
results/
└── lvg_uavseg_v2/
    │
    ├── ablation/
    │   ├── checkpoint_component_ablation.csv
    │   ├── checkpoint_component_ablation.json
    │   └── checkpoint_component_ablation.txt
    │
    ├── ablation_validation/
    │   ├── checkpoint_component_ablation.csv
    │   ├── checkpoint_component_ablation.json
    │   └── checkpoint_component_ablation.txt
    │
    └── ablation_test/
        ├── checkpoint_component_ablation.csv
        ├── checkpoint_component_ablation.json
        └── checkpoint_component_ablation.txt
```

> The current ablation implementation uses the same output directory for validation and test evaluations. Therefore, preserve the validation outputs before starting the test evaluation. Use additional backup directories if results from multiple experimental runs need to be retained.

All ablation configurations are evaluated using the trained LVG-UAVSeg V2 checkpoint rather than independently retrained models.

---

## Main Configuration Files

### Baseline

```text
configs/segformer_b0_baseline.yaml
```

### Initial LVG-UAVSeg

```text
configs/lvg_uavseg.yaml
```

### LVG-UAVSeg V2

```text
configs/lvg_uavseg_v2.yaml
```

### Fixed-Gate Configuration

```text
configs/lvg_uavseg_v2_fixed_gate.yaml
```

### Validation Ablation

```text
configs/lvg_uavseg_v2_val_ablation.yaml
```

Users can modify dataset paths, model paths, learning rates, batch size, number of epochs, and output directories through these YAML files.

For reproduction of the reported results, preserve the original experimental settings.

---

## Training Configuration

### SegFormer-B0 Baseline

The supplied baseline configuration uses:

```text
Epochs:                    50
Batch size:                 8
Random seed:               42
Data-loading workers:       4
Learning rate:             6e-5
Weight decay:              0.01
Mixed precision:           Enabled
Checkpoint interval:       1
```

### LVG-UAVSeg V2

The LVG-UAVSeg V2 configuration uses:

```text
Epochs:                    30
Batch size:                32
Random seed:               42
Data-loading workers:       4
Optimizer:                 AdamW
Weight decay:              0.01
Visual learning rate:      1e-5
Fusion learning rate:      5e-5
Fusion dropout:            0.05
Mixed precision:           Enabled
Gradient clipping:         Max norm = 1.0
Similarity weight init.:   0.0
Adaptive-gate bias init.: -2.0
Checkpoint interval:       1
```

The learning rate is adjusted using `LambdaLR` with polynomial decay.

### Training Configuration Comparison

| Parameter | SegFormer-B0 | LVG-UAVSeg V2 |
|---|---:|---:|
| Epochs | 50 | 30 |
| Batch size | 8 | 32 |
| Random seed | 42 | 42 |
| Data-loading workers | 4 | 4 |
| Visual learning rate | 6e-5 | 1e-5 |
| Fusion learning rate | N/A | 5e-5 |
| Weight decay | 0.01 | 0.01 |
| Fusion dropout | N/A | 0.05 |
| Mixed precision | Enabled | Enabled |
| Checkpoint interval | 1 | 1 |

---

## Data Augmentation

Training uses random horizontal flipping and `ColorJitter`.

The ColorJitter configuration is:

```text
Brightness:  0.20
Contrast:    0.20
Saturation:  0.20
Hue:         0.05
```

Image resizing uses bilinear interpolation, while semantic mask resizing uses nearest-neighbor interpolation.

Validation and test evaluation do not apply training augmentation.

---

## Hardware

The experimental workstation is equipped with:

```text
8 × NVIDIA GeForce RTX 3090
24 GB memory per GPU
```

The experimental software environment includes:

```text
PyTorch:       2.11.0
CUDA:          12.8
Transformers:  5.14.1
```

The supplied training and evaluation scripts use a single CUDA device per process. The eight-GPU workstation specification describes the available experimental hardware and does not imply that distributed eight-GPU training is required or implemented.

A specific GPU can be selected using:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml
```

GPU memory requirements depend on the selected batch size, model configuration, and software environment.

Large datasets, checkpoints, model weights, logs, and generated result directories are intentionally excluded from this GitHub repository.

---

## Reproduction Workflow

The recommended experimental workflow is:

```text
Clone repository
        |
        v
Prepare Python and CUDA environment
        |
        v
Prepare Semantic Drone Dataset
        |
        v
Prepare local SegFormer and CLIP resources
        |
        v
Train SegFormer-B0 baseline
        |
        v
Evaluate SegFormer-B0 baseline
        |
        v
Warm-start and train LVG-UAVSeg V2
        |
        v
Validation-based gate calibration
        |
        v
Adaptive-gate evaluation
        |
        v
Fixed-gate evaluation
        |
        v
Validation and test checkpoint-level ablation
        |
        v
Compare experimental results
```

The fixed gate must be selected using validation performance rather than test-set performance.

---

## Reproducibility Resources

The repository includes:

- Fixed train/validation/test splits
- Baseline configuration
- LVG-UAVSeg configurations
- Fixed-gate evaluation configuration
- Validation-ablation configuration
- Baseline training script
- LVG-UAVSeg training script
- Baseline evaluation script
- Adaptive/fixed-gate evaluation script
- Ablation evaluation script
- Training history
- Validation metrics
- Test metrics
- Per-class test metrics
- Architecture report

Historical LVG-UAVSeg V1 experiment resources are retained in:

```text
experiments/lvg_uavseg_v1/
```

These historical resources should not be confused with the final LVG-UAVSeg V2 results reported in the published paper.

Strict numerical reproduction also requires the original local model initialization resources and a compatible software and hardware environment.

---

## Evaluation Metrics

The implementation reports:

- Mean Intersection over Union (mIoU)
- Pixel Accuracy
- Mean Accuracy
- Macro Precision
- Macro F1
- Per-class IoU
- Inference time
- Throughput
- Trainable parameter count

---

## Limitations

The current evaluation has several limitations:

- Results are based on one fixed dataset split.
- The final test subset contains 60 images.
- The fixed gate $g=0.5$ was selected using validation performance.
- Ablation configurations are evaluated from the trained V2 checkpoint rather than independently retrained models.
- LVG-UAVSeg requires more computation than SegFormer-B0.
- Macro Precision is lower than the controlled baseline.
- Exact numerical reproduction depends on the original model initialization resources and compatible experimental environment.

Evaluation on additional UAV datasets and repeated splits would provide stronger evidence of generalization.

The reported improvements are relative to the controlled SegFormer-B0 baseline and should not be interpreted as a state-of-the-art performance claim.

---

## Paper

**LVG-UAVSeg: Lightweight Vision–Language Guidance for UAV Semantic Segmentation**

**Authors:**

- Bayarkhuu Odgarig
- Yeasin Arafat (Corresponding Author)
- Al-Dhaibi Ammar Mohammed Abdullah
- Andre Tomas Joao

**Affiliation:**

School of Computer Science and Engineering,  
University of Electronic Science and Technology of China (UESTC),  
Chengdu, Sichuan, China.

**Conference:**

2026 23rd International Computer Conference on Wavelet Active Media Technology and Information Processing (ICCWAMTIP).

**Publisher:** IEEE

**Publication Status:** Published

**Publication Year:** 2026

**DOI:** [10.1109/ICCWAMTIP72078.2026.11769228](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769228)

**Published Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11769228)

The work investigates whether frozen language-derived semantic information can complement a compact SegFormer-B0 backbone for UAV semantic segmentation.

The proposed framework demonstrates the potential of vision–language guidance for UAV environmental perception under a controlled experimental protocol.

If you use this repository in your research, please cite our published paper.

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{lvg_uavseg2026,
  title     = {{LVG-UAVSeg}: Lightweight Vision--Language Guidance for {UAV} Semantic Segmentation},
  author    = {Bayarkhuu Odgarig and Yeasin Arafat and Al-Dhaibi Ammar Mohammed Abdullah and Andre Tomas Joao},
  booktitle = {2026 23rd International Computer Conference on Wavelet Active Media Technology and Information Processing (ICCWAMTIP)},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ICCWAMTIP72078.2026.11769228},
  url       = {https://ieeexplore.ieee.org/document/11769228}
}
```

---

## License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

The software license applies to the repository code. External datasets, pretrained models, and the published IEEE paper remain subject to their respective licenses and copyright conditions.

---

## Contact

For questions, reproducibility issues, or bug reports, please open an issue in this GitHub repository.

**Corresponding Author:** Yeasin Arafat

**Affiliation:** School of Computer Science and Engineering, University of Electronic Science and Technology of China (UESTC).

**Academic Email:** yeasinarafat@std.uestc.edu.cn

**Personal Email:** rafrio99@gmail.com

**GitHub:** https://github.com/rafrio99

**Published Paper:** https://ieeexplore.ieee.org/document/11769228
