# LVG-UAVSeg

Official implementation of **LVG-UAVSeg: Lightweight Vision–Language Guidance for UAV Semantic Segmentation**.

LVG-UAVSeg is a lightweight semantic-segmentation framework for UAV imagery. It extends **SegFormer-B0** with frozen **CLIP-derived class embeddings** and introduces two semantic-guidance paths:

- Pixel–text similarity for semantic residual logits
- Semantic text-context fusion for guided segmentation features

The visual, guided, and similarity outputs are combined through a validation-tuned logit-fusion mechanism. The reported fixed-gate configuration uses \(g=0.5\).

---

## Overview

Semantic segmentation is important for UAV-based environmental perception, where aerial imagery often contains small objects, large scale variations, visually similar categories, complex backgrounds, and class imbalance.

LVG-UAVSeg introduces language-derived semantic information into a compact SegFormer-B0 segmentation framework without training a complete vision–language backbone.

The main components are:

1. **SegFormer-B0 visual branch**  
   Extracts multi-scale visual features from UAV imagery.

2. **Frozen CLIP text encoder**  
   Generates semantic embeddings for the 24 segmentation classes.

3. **Pixel–text similarity branch**  
   Projects visual features into the CLIP embedding space and computes similarity with the class embeddings.

4. **Semantic text-context fusion branch**  
   Combines language-derived semantic context with multi-scale visual features.

5. **Logit fusion**  
   Combines visual logits, guided logits, and similarity residual logits for final segmentation.

The final prediction is formulated as

\[
L_{\mathrm{final}} = L_v + gL_g + \alpha L_s,
\]

where:

- \(L_v\) denotes visual logits,
- \(L_g\) denotes language-guided logits,
- \(L_s\) denotes similarity residual logits,
- \(g\) is the fusion gate,
- \(\alpha\) is the similarity-residual weight.

For the reported fixed-gate model, validation calibration selected \(g=0.5\).

---

## LVG-UAVSeg V2

The initial LVG-UAVSeg configuration was trained from an untrained 24-class SegFormer initialization.

LVG-UAVSeg V2 instead **warm-starts the visual branch from the trained SegFormer-B0 baseline checkpoint**.

The same trained V2 checkpoint is evaluated using:

- Adaptive fusion
- Validation-selected fixed-gate fusion with \(g=0.5\)

The fixed-gate evaluation does not require an independently retrained model.

---

## Dataset

Experiments use the public **Semantic Drone Dataset**.

A total of **400 annotated images** are used with a fixed random seed of 42.

| Split | Number of Images |
|---|---:|
| Training | 280 |
| Validation | 60 |
| Test | 60 |
| **Total** | **400** |

All image–mask pairs are resized to:

```text
512 × 512
