# LVG-UAVSeg

[![IEEE Xplore](https://img.shields.io/badge/IEEE-Xplore-00629B)](https://ieeexplore.ieee.org/document/11769228)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICCWAMTIP72078.2026.11769228-blue)](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769228)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of **LVG-UAVSeg: Lightweight Vision–Language Guidance for UAV Semantic Segmentation**.

Published in **IEEE ICCWAMTIP 2026** | [Paper](https://ieeexplore.ieee.org/document/11769228) | [DOI](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769228)

LVG-UAVSeg is a lightweight semantic-segmentation framework for UAV imagery. It extends **SegFormer-B0** with frozen **CLIP-derived class embeddings** and introduces two semantic-guidance paths:

- Pixel–text similarity for semantic residual logits
- Semantic text-context fusion for guided segmentation features

The visual, guided, and similarity outputs are combined through a validation-tuned logit-fusion mechanism. The reported fixed-gate configuration uses \(g=0.5\).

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

The final prediction is expressed as

\[
L_{\mathrm{final}} = L_v + gL_g + \alpha L_s,
\]

where:

- \(L_v\): visual logits
- \(L_g\): language-guided logits
- \(L_s\): similarity residual logits
- \(g\): fusion gate
- \(\alpha\): similarity-residual weight

For the reported fixed-gate configuration, validation calibration selected \(g=0.5\).

---

## LVG-UAVSeg V2

The initial LVG-UAVSeg model was trained from an untrained 24-class SegFormer initialization.

LVG-UAVSeg V2 instead **warm-starts the visual branch from the trained SegFormer-B0 baseline checkpoint**.

The trained V2 checkpoint is evaluated using:

- Adaptive fusion
- Fixed-gate fusion with \(g=0.5\)

The fixed-gate evaluation uses the same trained V2 checkpoint and does not require separate retraining.

---

## Dataset

Experiments use the public **Semantic Drone Dataset**.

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

| Configuration | Val. mIoU | Test mIoU | Macro F1 |
|---|---:|---:|---:|
| Visual branch only | 0.3926 | 0.3871 | 0.4596 |
| Without guided branch | 0.3952 | 0.3896 | 0.4620 |
| Without similarity residual | 0.4141 | 0.4055 | 0.4782 |
| Adaptive fusion gate | 0.4150 | 0.4061 | 0.4791 |
| **Fixed gate \(g=0.5\)** | **0.4224** | **0.4087** | **0.4847** |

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
└── .gitignore
```

---

# Setup and Reproduction

## 1. Clone the Repository

```bash
git clone https://github.com/rafrio99/LVG-UAVSeg.git
cd LVG-UAVSeg
```

---

## 2. Create a Python Environment

Create and activate a Python environment of your choice.

Then install the required packages:

```bash
pip install -r configs/requirements.txt
```

The experiments were developed with:

```text
PyTorch:       2.11.0
CUDA:          12.8
Transformers:  5.14.1
```

---

## 3. Prepare the Semantic Drone Dataset

Place the Semantic Drone Dataset training set at:

```text
dataset/raw/semantic_drone_dataset/training_set
```

The supplied V2 configuration expects:

```yaml
dataset:
  root: dataset/raw/semantic_drone_dataset/training_set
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
```

If your dataset is stored elsewhere, update the `root` field in the relevant YAML configuration.

---

## 4. Prepare Local Model Resources

The provided LVG-UAVSeg V2 configuration expects the SegFormer and CLIP resources at:

```text
models/segformer_b0_24class_init
models/clip_text_vit_b32
```

These paths are defined in:

```text
configs/lvg_uavseg_v2.yaml
```

Example:

```yaml
model:
  visual_model_path: models/segformer_b0_24class_init
  text_model_path: models/clip_text_vit_b32
  local_files_only: true
```

Large pretrained model files are intentionally excluded from GitHub.

If your model files are stored in another location, update these paths in the YAML configuration.

---

## 5. Train the SegFormer-B0 Baseline

The controlled baseline should be trained before LVG-UAVSeg V2 because the V2 visual branch is warm-started from the trained baseline.

Run:

```bash
python scripts/train_baseline.py \
  --config configs/segformer_b0_baseline.yaml
```

To resume baseline training from the latest available checkpoint:

```bash
python scripts/train_baseline.py \
  --config configs/segformer_b0_baseline.yaml \
  --resume
```

The number of epochs can be temporarily overridden:

```bash
python scripts/train_baseline.py \
  --config configs/segformer_b0_baseline.yaml \
  --epochs 30
```

The baseline checkpoint used by LVG-UAVSeg V2 is expected at:

```text
checkpoints/segformer_b0_baseline/best.pt
```

---

## 6. Evaluate the SegFormer-B0 Baseline

Run:

```bash
python scripts/evaluate_baseline.py \
  --config configs/segformer_b0_baseline.yaml \
  --checkpoint checkpoints/segformer_b0_baseline/best.pt
```

---

## 7. Train LVG-UAVSeg V2

Once the baseline checkpoint is available, train LVG-UAVSeg V2:

```bash
python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml
```

The V2 configuration warm-starts the visual branch using:

```yaml
visual_warm_start_checkpoint: checkpoints/segformer_b0_baseline/best.pt
```

To resume LVG-UAVSeg V2 training from `latest.pt`:

```bash
python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml \
  --resume
```

The number of epochs can also be overridden:

```bash
python scripts/train_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml \
  --epochs 30
```

---

## 8. Adaptive-Gate Evaluation

Evaluate the trained LVG-UAVSeg V2 model using its learned adaptive fusion gate:

```bash
python scripts/evaluate_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml \
  --checkpoint checkpoints/lvg_uavseg_v2/best.pt
```

---

## 9. Fixed-Gate Evaluation

The evaluation script supports replacing the learned adaptive gate with a fixed value through:

```text
--fixed-fusion-gate
```

For the reported fixed-gate result with \(g=0.5\):

```bash
python scripts/evaluate_lvg_uavseg.py \
  --config configs/lvg_uavseg_v2.yaml \
  --checkpoint checkpoints/lvg_uavseg_v2/best.pt \
  --fixed-fusion-gate 0.5
```

The fixed-gate evaluation uses the same trained LVG-UAVSeg V2 checkpoint. No additional training is performed.

---

## 10. Run Checkpoint-Level Ablation

Run:

```bash
python scripts/evaluate_lvg_uavseg_ablation.py \
  --config configs/lvg_uavseg_v2_val_ablation.yaml \
  --checkpoint checkpoints/lvg_uavseg_v2/best.pt
```

The ablation script evaluates component settings from the trained LVG-UAVSeg V2 checkpoint.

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

---

## Training Configuration

The LVG-UAVSeg V2 configuration uses:

```text
Epochs:                    30
Batch size:                32
Random seed:               42
Data-loading workers:      4
Optimizer:                 AdamW
Weight decay:              0.01
Visual learning rate:      1e-5
Fusion learning rate:      5e-5
Fusion dropout:            0.05
Mixed precision:           Enabled
Gradient clipping:         Max norm = 1.0
Similarity weight init.:   0.0
Adaptive-gate bias init.:  -2.0
```

The learning rate is adjusted using `LambdaLR` with polynomial decay.

---

## Data Augmentation

Training uses `ColorJitter` with:

```text
Brightness:  0.20
Contrast:    0.20
Saturation:  0.20
Hue:         0.05
```

---

## Hardware

The experimental workstation is equipped with:

```text
8 × NVIDIA GeForce RTX 3090
24 GB memory per GPU
```

Large datasets, checkpoints, model weights, logs, and generated result directories are intentionally excluded from this GitHub repository.

---

## Reproducibility Resources

The repository includes:

- Fixed train/validation/test splits
- Baseline configuration
- LVG-UAVSeg configurations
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
- The fixed gate \(g=0.5\) was selected using validation performance.
- Ablation configurations are evaluated from the trained V2 checkpoint rather than independently retrained models.
- LVG-UAVSeg requires more computation than SegFormer-B0.
- Macro Precision is lower than the controlled baseline.

Evaluation on additional UAV datasets and repeated splits would provide stronger evidence of generalization.

---

## Paper

**LVG-UAVSeg: Lightweight Vision–Language Guidance for UAV Semantic Segmentation**

**Authors:** Bayarkhuu Odgarig, Yeasin Arafat (Corresponding Author), Al-Dhaibi Ammar Mohammed Abdullah, and Andre Tomas Joao.

**Affiliation:** School of Computer Science and Engineering, University of Electronic Science and Technology of China (UESTC), Chengdu, China.

**Conference:** 2026 23rd International Computer Conference on Wavelet Active Media Technology and Information Processing (ICCWAMTIP).

**Publisher:** IEEE

**Publication Status:** Published

**Publication Year:** 2026

**DOI:** [10.1109/ICCWAMTIP72078.2026.11769228](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769228)

**Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11769228)

The work investigates whether frozen language-derived semantic information can complement a compact SegFormer-B0 backbone for UAV semantic segmentation.

If you use this repository in your research, please cite our published paper.

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{lvg_uavseg2026,
  title     = {LVG-UAVSeg: Lightweight Vision--Language Guidance for UAV Semantic Segmentation},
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

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## Contact

For questions, reproducibility issues, or bug reports, please open an issue in this GitHub repository.

**Corresponding Author:** Yeasin Arafat  
**Affiliation:** University of Electronic Science and Technology of China (UESTC)  
**Email:** yeasinarafat@std.uestc.edu.cn  
**Personal Email:** rafrio99@gmail.com
