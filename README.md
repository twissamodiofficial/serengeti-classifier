# Serengeti Camera Trap Classifier — Training Pipeline

An end-to-end image classification project: raw camera trap data from
[Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti), a
preprocessing pipeline built from exploratory analysis rather than assumption,
a ResNet18 fine-tuned on a university GPU cluster, and a deployed system at
the end of it.

This repo covers the **data → training → experiments** side. The deployed
system lives in two companion repos:

- **Backend (FastAPI + Docker, on HuggingFace Spaces):** [serengeti-classifier-api](https://github.com/twissamodi/serengeti-classifier-api) · [live API](https://huggingface.co/spaces/twissamodi/serengeti-classifier-api)
- **Frontend (React, on Vercel):** [serengeti-frontend](https://github.com/twissamodi/serengeti-frontend) · [live demo](https://serengeti-frontend.vercel.app)

Full write-up: [blog post](#) *(link once published)*

---

## What this project actually practices

Not just "train a model" — the full cycle a real project requires: messy
data, deliberate cleaning decisions backed by evidence, experiments with
honest results (including the ones that didn't help), and a system at the
end that someone else can actually use.

## Pipeline

| Stage | What happens |
|---|---|
| **Data audit** | 2.6M+ annotated camera trap captures explored via metadata only, before downloading a single image |
| **Class selection** | 11 classes chosen from data (10 species + `blank`), balanced at 5,000 samples each |
| **Preprocessing** | Timestamp cropping, CLAHE contrast enhancement (LAB space), blur filtering via Laplacian variance |
| **Training** | ResNet18 fine-tuned on NTU's SLURM GPU cluster, tracked with Weights & Biases |
| **Evaluation** | Group-based train/val/test split (by camera site) to prevent location leakage |
| **Deployment** | FastAPI backend in Docker on HuggingFace Spaces, React frontend on Vercel |

## Dataset

[Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) —
millions of camera trap images, labeled by citizen scientists. ~76% of all
captures are labeled `blank`, and label noise (`gazelleThomsons` vs
`gazellethomsons`) is common — both handled explicitly rather than ignored.

**Classes used:** `blank`, `buffalo`, `elephant`, `gazelleThomsons`, `giraffe`,
`guineaFowl`, `hippopotamus`, `hyenaSpotted`, `lionFemale`, `wildebeest`, `zebra`

`blank` is included deliberately — a deployed model will see empty frames in
production, and a model that's never trained on one will confidently
misclassify it.

## Preprocessing decisions

Every step here was derived from looking at the data, not assumed upfront.

**Timestamp cropping** — every image has a camera-brand/timestamp bar burned
into the bottom ~10%, cropped during training preprocessing.

**CLAHE** — applied in LAB color space to the luminance channel only,
correcting uneven exposure (bright sky, dark foreground animal) while
preserving real color information.

**Blur filtering** — a conservative Laplacian-variance threshold drops only
genuinely unrecoverable images (near-pitch-black night shots). Hazy, distant,
or low-light-but-visible images are deliberately *kept*, since a production
model needs to handle exactly those conditions.

**Day/night color handling — tried and reverted.** An earlier version zeroed
out color channels for night-time IR captures (which have meaningless false
color). A literature check showed this can introduce a train/inference
mismatch — uploaded images at inference time have no reliable "is this IR"
signal — so it was removed in favor of uniform preprocessing. The negative
result is documented here because it's as useful as the positive ones.

## Train / val / test split

A random split would leak information — multiple images from the same camera
site share backgrounds and lighting, so a model could learn "this background
= wildebeest" instead of learning what a wildebeest looks like.

Splits are grouped by camera **site** using `GroupShuffleSplit`, with an
explicit assertion that no site appears in more than one split:

```
Train: 43,554 images
Val:    4,769 images
Test:   6,675 images
No site overlap confirmed ✅
```

## Results

| Model | Val Acc | Test Acc | Notes |
|---|---|---|---|
| **ResNet18 (full fine-tune)** | 81.2% | **84.0%** | Final model, deployed |
| ResNet18 (frozen backbone) | ~63% | — | Confirms ImageNet features alone are insufficient for this domain |
| ResNet50 (full fine-tune) | 82.1% | — | Marginal gain over ResNet18; model capacity was not the bottleneck |

### Confusion matrix

Mistakes are largely biologically explainable:

- **buffalo ↔ wildebeest** (12%) — both large, dark, similarly-shaped grazing
  animals
- **lionFemale → blank** (5%) — lions resting in grass resemble an empty frame
- **guineaFowl → blank** (9%) — small birds in dense vegetation are easy to
  miss
- **hippopotamus ↔ buffalo** — the model appears to rely heavily on body
  silhouette, which overlaps between these classes in certain poses

## Experiments

1. **Frozen backbone vs. full fine-tuning** — frozen plateaus at ~63% val
   accuracy vs. 81% for full fine-tuning. ImageNet pretraining alone doesn't
   transfer well enough to this domain.
2. **ResNet18 vs. ResNet50** — ResNet50 gives +0.9% val accuracy at ~2x the
   parameters. Model capacity isn't the limiting factor.
3. *(Documented as a next step, not yet run)* Dropout + extended training —
   val loss was still decreasing at epoch 20 and the train/val gap (~10%)
   suggests room to close with regularization.

## Explainability: GradCAM

Implemented GradCAM from scratch (forward/backward hooks on
`model.layer4[-1]`, gradient-weighted activation maps) rather than using a
library, specifically to build — and verify — intuition about what the
network is actually responding to.

This turned out to be more than an add-on: it gave direct visual evidence
for the hippo/buffalo confusion described above. Testing on fresh,
never-seen hippo images, the model confidently predicted "buffalo" — and the
heatmap showed it was focusing on overall body silhouette rather than
species-specific texture, exactly the failure mode the confusion matrix
predicted.

GradCAM is wired into the deployed app — every prediction returns an
attention-map overlay alongside the top-3 species. Check backend-classifier-api repo for this.

## Limitations

- **Domain shift on non-camera-trap images.** Trained exclusively on fixed
  camera, motion-triggered wildlife photography. Tested against professional
  wildlife photography (close-up, posed, different lighting/backgrounds),
  predictions degrade significantly — e.g. a clear hippo photo classified as
  buffalo with 88% confidence. The model learned features specific to its
  training distribution, not general "what does a hippo look like" knowledge.
- **Timestamp cropping is training-only.** Uploaded photos have no burned-in
  timestamp bar; applying the same crop at inference would cut into real
  image content.
- **No hyperparameter sweep.** Results reflect sensible defaults, not a tuned
  configuration.

## Repository structure

```
serengeti/
├── data/processed/             # train/val/test manifests
├── src/
│   ├── config.py                 # baseline config
│   ├── config_frozen.py          # frozen-backbone experiment
│   ├── config_resnet50.py        # ResNet50 experiment
│   ├── dataset.py                  # PyTorch Dataset + transforms
│   ├── download_and_preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── run.py                      # single entry point for all training runs
├── jobs/                           # SLURM job scripts
└── checkpoints/
    ├── baseline/
    ├── frozen_backbone/
    └── resnet50/
```

## Tech stack

PyTorch · torchvision · OpenCV · pandas · scikit-learn · Weights & Biases ·
NTU CCDS GPU Cluster (SLURM, A40 GPUs)