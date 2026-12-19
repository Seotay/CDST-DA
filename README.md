# Cross-Domain Style Transfer-Augmented Learning via Adaptive Instance Normalization

## 적응형 인스턴스 정규화를 통한 도메인 간 스타일 전이 증강 학습

`Master's Thesis (2027.02)` · `Domain Adaptation`

**A cross-domain style transfer-augmented learning** framework for image classification under **domain shift**. It uses **AdaIN** to exchange visual styles between a data-rich source domain and a label-scarce target domain, and trains a **ResNet18** classifier jointly on the original and the stylized images.

---

## Workflow Overview

<p align="center">
  <img src="./figures/workflow.png" alt="Workflow" width="800"/>
  <br/>
  <em>Figure: Cross-domain style transfer (AdaIN) and joint optimization with the classification task.</em>
</p>

---

## Overview

### Problem
- **Domain Shift**: a model trained on one data distribution loses accuracy when it is deployed in an environment with a different distribution.
- **Scarce data in the deployment environment**: a model is usually trained on plenty of data collected in advance (**source domain**), but in the actual deployment environment (**target domain**) only a few labeled samples can be collected. Collecting and labeling new data for every new environment is costly, so transfer learning has to work with very little target data.

### Approach
- **Cross-domain style transfer**: use **AdaIN** to transfer visual characteristics such as **color and texture** between domains, and generate synthetic images that add to and complement the scarce target data.
- **Joint optimization**: train the style transfer decoder and the classifier together on **original and synthetic images**, so that the generated images stay useful for classification.

### Goal
- **Stable classification with limited data**: keep classification accurate in a new environment even with **limited target training data**.
- **Reduce the domain gap**: improve target-domain performance without losing what the model learned from the source domain.

---

## Key Contributions
- **Bidirectional style transfer**: source images are re-rendered in the target style and target images in the source style, using a shared frozen VGG19 encoder and a shared decoder.
- **Joint training**: a ResNet18 classifier is trained on the original and the stylized images of both domains, with content, style and classification losses together.
- **Evaluation with limited target data**: evaluated on **OfficeHome** where only a small part of the target domain is used for training (`TARGET_TRAIN_RATIO` = 0.1 / 0.3 / 0.5).

---

## Method

### Architecture

| Module | Network | Training |
|---|---|---|
| Style Encoder $E$ | VGG19 up to `relu4_1` (ImageNet-pretrained) | Frozen |
| Decoder $G$ | Mirror of the VGG19 encoder | Trainable (shared by both directions) |
| Classifier $f, h$ | ResNet18 encoder + linear head (65 classes) | Trainable |

### Adaptive Instance Normalization
AdaIN keeps the **content** (shape) of image $x$ and swaps in the **style** (color, texture) of image $y$ by replacing the channel-wise mean $\mu$ and standard deviation $\sigma$ of the features:

```math
\mathrm{AdaIN}(x, y) = \sigma(y)\left(\frac{x - \mu(x)}{\sigma(x)}\right) + \mu(y)
```

- Applied in **both directions**: source → target style, and target → source style.
- The style strength is set by $\alpha \in [0, 1]$ (`MIXING_WEIGHT`): $\alpha = 0$ keeps the original style, and $\alpha = 1$ fully applies the other domain's style.

### Loss Functions

```math
\mathcal{L}_{total} = \lambda_{cls}\,\mathcal{L}_{cls} + \lambda_{c}\,\mathcal{L}_{content} + \lambda_{s}\,\mathcal{L}_{style}
```

| Loss | Role |
|---|---|
| $\mathcal{L}_{content}$ | Keeps the content of the original image in the stylized image |
| $\mathcal{L}_{style}$ | Matches the style (feature mean / std) of the stylized image to the other domain |
| $\mathcal{L}_{cls}$ | Cross entropy on the original and stylized images of both domains |

---

## Results

### Quantitative Results

Average over the 12 OfficeHome adaptation tasks with 10% labeled target data. The baseline is the same classifier trained without style transfer. The H-score is the harmonic mean of the source and target accuracy.

| Metric | Baseline | Ours | Gain |
|---|:---:|:---:|:---:|
| Source Accuracy | 74.76% | **76.92%** | **+2.16%p** |
| Target Accuracy | 61.28% | **64.50%** | **+3.22%p** |
| H-score | 66.52% | **69.58%** | **+3.06%p** |

### Qualitative Results


#### t-SNE Feature Visualization
Features of the source test set (▲) and the target test set (●), extracted by the classifier trained with `TARGET_TRAIN_RATIO` = 0.1. Samples of the same class from the two domains form shared clusters, which shows that the two domains are aligned at the class level.

<p align="center">
  <img src="./figures/tsne_AdaIN_cls_ratio_0.1_source_target_part1_test.png" alt="t-SNE" width="800"/>
  <br/>
  <em>Figure: t-SNE of source / target test features (Clipart → Real-World, Product → Clipart; 10 classes).</em>
</p>

#### Style Transfer Strength
Synthetic images generated with different $\alpha$. With $\alpha = 0$ the source statistics are kept, and with $\alpha = 1$ the target statistics are used.

<p align="center">
  <img src="./figures/synthetic_images_coco_wikiart.png" alt="AdaIN style transfer" width="650"/>
  <br/>
  <em>Figure: AdaIN style transfer with MS-COCO content (Source) and WikiArt style (Target) at different α.</em>
</p>

<p align="center">
  <img src="./figures/synthetic_images_officehome.png" alt="Art to Clipart" width="650"/>
  <br/>
  <em>Figure: Cross-domain style transfer on OfficeHome (Source: Art → Target: Clipart) with different α.</em>
</p>

---

## Data Preparation

<p align="center">
  <img src="./figures/office-home.png" alt="OfficeHome" width="800"/>
  <br/>
  <em>Figure: OfficeHome, 4 domains (Art, Clipart, Product, Real_World) and 65 object classes.</em>
</p>

#### Step 1. Download and preprocess OfficeHome
Download OfficeHome, put the four domain folders under `./data/OfficeHome/`, and create one image list per domain named `{Domain}_filtered.txt`, in the format below. Each line holds an image path relative to `./data/OfficeHome/` and its class label:

```
./Art/Drill/00014.jpg 0
./Art/Drill/00005.jpg 0
```

#### Step 2. Download the VGG19 weights
Put the ImageNet-pretrained VGG19 weights at `./checkpoints/vgg19_weights/vgg19-dcbb9e9d.pth`.


#### Data & Checkpoint Folder Configuration
```
data/
└── OfficeHome/
    ├── Art/  Clipart/  Product/  Real_World/
    └── Art_filtered.txt  Clipart_filtered.txt  Product_filtered.txt  Real_World_filtered.txt
checkpoints/
└── vgg19_weights/
    └── vgg19-dcbb9e9d.pth
```

#### Data Split

| Domain | Train | Validation | Test |
|---|---|---|---|
| Source | 75% | 15% | 10% |
| Target | `TARGET_TRAIN_RATIO` (labeled) | 10% | 10% |

- Image size: 224 × 224

---

## How to Train

Hyperparameters are set as constants at the top of each script. There are no command-line arguments.

#### Step 1. Train AdaIN style transfer (Stage 1)
Set `SOURCE`, `TARGET` and `TARGET_TRAIN_RATIO` in `main_adain.py`, then run:
```bash
python main_adain.py
```

#### Step 2. Joint training with classification (Stage 2)
Set `ADAIN_CHECKPOINT` in `main.py` to the Stage 1 checkpoint, then run:
```bash
python main.py
```

---

## Key Arguments

| Argument | Description |
|---|---|
| `DATASET` | Dataset name (default: `OfficeHome`) |
| `SOURCE` / `TARGET` | Source and target domains: `Art`, `Clipart`, `Product`, `Real_World` |
| `TARGET_TRAIN_RATIO` | Ratio of labeled target training data (Stage 1 default: 0.3, Stage 2 default: 0.1) |
| `MIXING_WEIGHT` | Style transfer strength $\alpha$ (default: 1.0) |
| `BATCH_SIZE` | Training batch size (Stage 1: 64, Stage 2: 8) |
| `EPOCHS` / `PATIENCE` | Max epochs and early stopping patience (Stage 1: 500 / 50, Stage 2: 100 / 20) |
| `LEARNING_RATE` | Stage 1 decoder learning rate, Adam (default: 1e-4) |
| `DECODER_LR` / `ENCODER_LR` / `CLASSIFIER_LR` | Stage 2 learning rates for decoder / ResNet18 / head, AdamW (default: 1e-5 / 3e-5 / 1e-3) |
| `WEIGHT_DECAY` | Weight decay (default: 5e-5) |
| `CONTENT_WEIGHT` / `STYLE_WEIGHT` | $\lambda_c$ / $\lambda_s$ (Stage 1: 0.5 / 0.5, Stage 2: 0.1 / 0.1) |
| `CLS_WEIGHT` | $\lambda_{cls}$, Stage 2 only (default: 1.0) |
| `ADAIN_CHECKPOINT` | Path to the Stage 1 checkpoint loaded in Stage 2 (required) |

Both stages use a CosineAnnealingLR scheduler and mixed precision (AMP).

---

## Example Outputs
```
checkpoints/OfficeHome/ratio_{TARGET_TRAIN_RATIO}/
├── AdaIN/{SOURCE}_{TARGET}_adain.pt         # Stage 1 decoder
└── AdaIN_cls/{SOURCE}_{TARGET}_joint.pt     # Stage 2 decoder + classifier
log/OfficeHome/ratio{TARGET_TRAIN_RATIO}/
└── .../{SOURCE}_{TARGET}.out                # Training log
```
- **Every epoch**: loss, accuracy and F1 for training, source validation and target validation.
- **After training**: the best model is evaluated on the source / target validation and test sets.

---

## Repository Structure
```
AdaIN_pytorch/
├── main_adain.py          # Stage 1: AdaIN style transfer training
├── main.py                # Stage 2: AdaIN + classification joint training
├── dataset/
│   ├── config.py          # Class lists (OfficeHome, DomainNet)
│   └── dataset.py         # Source / target dataset split
├── model/
│   ├── model_pytorch.py   # VGG19 encoder + decoder (AdaIN)
│   ├── model.py           # AdaIN + ResNet18 classifier
│   └── mixstyle.py        # AdaIN statistics mixing (α)
├── utils/
│   ├── trainer_adain.py   # Stage 1 trainer
│   ├── trainer.py         # Stage 2 trainer (bidirectional)
│   ├── losses.py          # Content / style losses
│   └── utils.py           # Seed, early stopping, metrics
├── log/                   # Training logs
├── checkpoints/           # Model weights (not tracked)
└── data/                  # Datasets (not tracked)
```

---

## Reference
- Xun Huang and Serge Belongie. *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization.* ICCV 2017.
- Hemanth Venkateswara et al. *Deep Hashing Network for Unsupervised Domain Adaptation.* CVPR 2017. (OfficeHome)
