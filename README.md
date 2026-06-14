# Serengeti Camera Trap Classifier

An end-to-end image classification project that takes raw camera trap data from the
[Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) dataset, builds a
preprocessing pipeline grounded in exploratory analysis, fine-tunes a ResNet18 on a
GPU cluster, and deploys the result as a live API.

The goal was not just to train a model, but to practice the full cycle a real ML
project requires: messy data, deliberate cleaning decisions, experiments with honest
results (including the ones that didn't work), and a deployed system at the end.

---

## Live demo

- **API (FastAPI, Docker, HuggingFace Spaces):** [link to Space]
- **Frontend:** coming soon

---

## Project overview

| Stage | What happens |
|---|---|
| **Data audit** | 2.6M+ annotated camera trap captures explored via metadata only, before downloading a single image |
| **Class selection** | 11 classes chosen from data (10 species + `blank`), balanced at 5,000 samples each |
| **Preprocessing** | Timestamp cropping, CLAHE contrast enhancement (LAB space), blur filtering via Laplacian variance |
| **Training** | ResNet18 fine-tuned on NTU's SLURM GPU cluster, tracked with Weights & Biases |
| **Evaluation** | Group-based train/val/test split (by camera site) to prevent location leakage |
| **Deployment** | FastAPI backend in Docker, served via HuggingFace Spaces |

---

## Dataset

[Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) — millions of
camera trap images from the Serengeti, labeled by citizen scientists. ~76% of all
captures are labeled `blank` (no animal), and label noise (e.g. `gazelleThomsons` vs
`gazellethomsons`) is common — both had to be handled explicitly.

**Classes used:** `blank`, `buffalo`, `elephant`, `gazelleThomsons`, `giraffe`,
`guineaFowl`, `hippopotamus`, `hyenaSpotted`, `lionFemale`, `wildebeest`, `zebra`

**Why `blank` is included:** a deployed model will see empty frames in production. A
model that's never seen one will confidently misclassify it. Capping `blank` at the
same size as other classes keeps it informative without dominating training.

---

## Preprocessing decisions

Each preprocessing step was derived from actually looking at the data, not assumed
upfront.

**Timestamp cropping** — every image has a camera-brand/timestamp bar burned into the
bottom ~10%. Cropped during training preprocessing only (see [Limitations](#limitations)
for why this matters at inference).

**CLAHE (Contrast Limited Adaptive Histogram Equalization)** — many images are
unevenly exposed (bright sky, dark foreground animal). CLAHE is applied in LAB color
space to the luminance channel only, preserving real color information.

**Blur filtering** — images with very low Laplacian variance (effectively zero
visual signal — pitch-black night shots) are dropped. The threshold is deliberately
conservative: hazy, distant, or low-light-but-visible images are *kept*, since a
production model needs to handle exactly these conditions.

**Day/night handling — tried and reverted.** An earlier version zeroed out color
channels for night-time captures (IR images have meaningless false color). A
literature search showed this kind of night-specific preprocessing often doesn't
help and can introduce a train/inference mismatch, since uploaded images at
inference time have no reliable "is this IR" signal. This was removed in favor of
uniform preprocessing — documented here because the negative result is as useful as
the positive ones.

---

## Train / val / test split

A **random split would leak information** — multiple images from the same camera
site share backgrounds, lighting, and terrain. A model could learn "this background
= wildebeest" rather than learning what a wildebeest looks like.

Instead, splits are grouped by camera **site**, using `GroupShuffleSplit`, with an
assertion that no site appears in more than one split:

```
Train: 43,554 images
Val:    4,769 images
Test:   6,675 images
No site overlap confirmed ✅
```

---

## Results

| Model | Val Acc | Test Acc | Notes |
|---|---|---|---|
| **ResNet18 (full fine-tune)** | 81.2% | **84.0%** | Final model |
| ResNet18 (frozen backbone) | ~63% | — | Confirms ImageNet features alone are insufficient for this domain |
| ResNet50 (full fine-tune) | 82.1% | — | Marginal gain over ResNet18; model capacity was not the bottleneck |

### Confusion matrix

The model's mistakes are largely biologically explainable:

- **buffalo ↔ wildebeest** (12% confusion) — both large, dark, similarly-shaped
  grazing animals
- **lionFemale → blank** (5%) — lions resting in grass are visually close to an
  empty frame
- **guineaFowl → blank** (9%) — small birds in dense vegetation are easy to miss
- **hippopotamus ↔ buffalo** — both large grey/brown animals; the model appears to
  rely heavily on body silhouette, which overlaps between these classes in certain
  poses

---

## Experiments

Three experiments were run with full results logged to Weights & Biases:

1. **Frozen backbone vs. full fine-tuning** — frozen backbone plateaus at ~63% val
   accuracy vs. 81% for full fine-tuning. ImageNet pretraining alone doesn't transfer
   well enough to this domain; the backbone needs to adapt.

2. **ResNet18 vs. ResNet50** — ResNet50 gives +0.9% val accuracy at roughly 2x the
   parameters. Model capacity isn't the limiting factor here — the bottleneck is
   elsewhere (likely data volume/diversity per class, and inherent class overlap).

3. **(Planned) Dropout + extended training** — val loss was still decreasing at
   epoch 20 and the train/val gap (~10%) suggests some overfitting. A follow-up run
   with dropout and more epochs is a natural next step.

---

## Deployment

The trained model is served via a FastAPI backend, containerized with Docker, and
deployed on HuggingFace Spaces.

```
POST /predict
  → image file
  ← top-3 predicted species with confidence scores
```

Preprocessing at inference deliberately differs slightly from training (see
[Limitations](#limitations)) — this is documented rather than hidden.

---

## Limitations

This section is here because an honest account of where a model fails is more
useful than pretending it doesn't.

- **Domain shift on non-camera-trap images.** The model was trained exclusively on
  fixed-camera, motion-triggered wildlife photography — distant subjects, natural
  lighting, consistent framing. Tested against professional wildlife photography
  (close-up, posed, different backgrounds/lighting), predictions degrade
  significantly — e.g. a clear hippopotamus photo was classified as buffalo with 88%
  confidence. The model has learned features specific to its training distribution,
  not general "what does a hippo look like" knowledge.

- **Timestamp cropping is training-only.** Camera trap images have a burned-in
  timestamp bar; uploaded photos do not. Cropping is applied during training
  preprocessing but skipped at inference — applying it uniformly would cut into real
  image content for non-camera-trap photos.

- **Hippopotamus and buffalo confusion.** The smallest classes (hippo, lion,
  eland — ~5-6k captures) have less pose diversity in training data, and the model
  appears to lean on body silhouette as a feature, which overlaps between these
  classes in certain postures.

- **No hyperparameter sweep.** Results reflect sensible defaults (Adam, LR 1e-3,
  ReduceLROnPlateau), not a tuned configuration. A systematic sweep (learning rate,
  augmentation strength, regularization) would likely close some of the train/val
  gap.

---

## Repository structure

```
serengeti/
├── data/
│   └── processed/           # train/val/test manifests
├── src/
│   ├── config.py             # baseline config
│   ├── config_frozen.py      # frozen-backbone experiment
│   ├── config_resnet50.py    # ResNet50 experiment
│   ├── dataset.py             # PyTorch Dataset + transforms
│   ├── download_and_preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── run.py                 # single entry point for all training runs
├── jobs/                       # SLURM job scripts
├── checkpoints/
│   ├── baseline/
│   ├── frozen_backbone/
│   └── resnet50/
└── backend/                     # deployed FastAPI app
    ├── main.py
    ├── utils/preprocessing_utils.py
    ├── model/best_model.pth
    └── Dockerfile
```

---

## Tech stack

PyTorch · torchvision · OpenCV · pandas · scikit-learn · Weights & Biases ·
FastAPI · Docker · HuggingFace Spaces · NTU CCDS GPU Cluster (SLURM, A40 GPUs)
