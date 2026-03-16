# TE-MBT: Temporally-Enhanced Multi-Branch Transformer for Hate Speech Detection

A novel deep learning architecture that combines **three specialized transformer branches**, a **temporal embedding module**, a **learned router network**, and **Elastic Weight Consolidation (EWC)** to detect hate speech across diverse datasets spanning multiple years. The model achieves robust cross-domain performance and includes a full **Explainable AI (XAI)** pipeline for interpretability.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Explainability (XAI)](#explainability-xai)
- [Project Structure](#project-structure)
- [License](#license)

---

## Overview

Online hate speech evolves over time — new slang, coded language, and sarcastic phrasing make static models less effective on newer data. **TE-MBT** addresses this by:

1. **Multi-Branch Processing** — Three pre-trained transformer branches, each specialized for a different aspect of hate speech (sarcasm, coded language, long-range context).
2. **Temporal Awareness** — A sinusoidal temporal embedding with a learnable gate injects year-level information, allowing the model to adapt to language drift.
3. **Dynamic Routing** — A lightweight router network learns which branches to activate per sample, reducing unnecessary computation.
4. **Continual Learning** — EWC regularization prevents catastrophic forgetting when fine-tuning the router and temporal modules on new data.

---

## Architecture

```
Input Text
    │
    ├──► Tokenizer 1 (RoBERTa)  ──► [Branch 1: Sarcasm Detection]     ──► Bottleneck MLP ──┐
    ├──► Tokenizer 2 (DeHateBERT)──► [Branch 2: Coded Language/Hate]   ──► Bottleneck MLP ──┤
    └──► Tokenizer 3 (Longformer)──► [Branch 3: Long-Range Context]    ──► Bottleneck MLP ──┤
                                                                                             │
    Input Text ──► EmbeddingBag ──► Router Network ──► Branch Mask (ON/OFF per branch) ──────┘
                                                                                             │
                                                                        ┌────────────────────┘
                                                                        ▼
                                                            Cross-Attention Fusion (4 heads)
                                                                        │
                                                            TransformerEncoder (2 layers)
                                                                        │
                                                            Self-Attention Pooling
                                                                        │
                                                            Temporal Gate  ◄── Temporal Embedding (year)
                                                                        │
                                                              Classifier Head ──► [Not Hate | Hate]
```

### Key Components

| Component | Description |
|---|---|
| **Sarcasm Branch** | `cardiffnlp/twitter-roberta-base-sentiment` — captures sentiment and sarcastic tone |
| **Coded Language Branch** | `Hate-speech-CNERG/dehatebert-mono-english` — specializes in hate speech and coded language |
| **Context Branch** | `allenai/longformer-base-4096` — handles long-range context and document-level understanding |
| **Bottleneck MLPs** | 768 → 384 → 768 per branch; forces each branch to distil its most relevant features |
| **Cross-Attention Fusion** | `nn.MultiheadAttention` (4 heads) — each branch attends to all other branches |
| **TransformerEncoder Fusion** | 2-layer encoder (`dim_feedforward=1536`) with stochastic depth (drop rate 0.1) |
| **Self-Attention Pooling** | Learnable weighted average over the sequence dimension |
| **Temporal Embedding** | Sinusoidal encoding of normalized year values, projected through a 2-layer MLP with learnable scale |
| **Temporal Gate** | Sigmoid gate that blends the temporal signal with the fused representation |
| **Router Network** | Lightweight MLP that produces per-sample ON/OFF masks for each branch (soft during training, hard at inference) |
| **EWC** | Elastic Weight Consolidation — computes a Fisher Information Matrix on the original task to penalize large parameter changes during fine-tuning |

---

## Datasets

The model is trained and evaluated on four publicly available datasets sourced from Kaggle:

| # | Dataset | Source | Year | Task |
|---|---------|--------|------|------|
| 1 | Dynamically Generated Hate Speech | [Kaggle](https://www.kaggle.com/datasets/usharengaraju/dynamically-generated-hate-speech-dataset) | 2020 | Binary: hate vs. not-hate |
| 2 | HASOC English 2021 | [Kaggle](https://www.kaggle.com/datasets/ritankardas/hasoc-english-dataset-2021) | 2021 | Binary: HOF (hateful/offensive) vs. NOT |
| 3 | Hate Speech and Offensive Language | [Kaggle](https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset) | 2017 | Binary: hate (class 0) vs. not-hate (classes 1, 2) |
| 4 | Sarcasm Detection (News Headlines) | [Kaggle](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection) | 2018 | Binary: sarcastic vs. not-sarcastic |

> **Note on Dataset 4:** Sarcasm detection is included because sarcastic and ironic text is frequently misclassified as hate speech by standard models. Training the sarcasm branch on this dataset teaches the model to distinguish genuinely hateful content from text that is merely sarcastic or provocative.

All datasets are split 80/20 (train/test) with `random_state=42`.

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (T4 or better recommended; ~16 GB VRAM for 3 transformer branches)
- [Kaggle API credentials](https://www.kaggle.com/docs/api) configured for dataset download

### Dependencies

```bash
pip install torch torchvision
pip install transformers datasets kagglehub timm
pip install scikit-learn pandas numpy seaborn matplotlib tqdm
# For the XAI pipeline (optional)
pip install captum shap lime
```

---

## Usage

The project is implemented as a single Jupyter notebook (`TE-MBT.ipynb`). It is designed to run end-to-end on [Kaggle Notebooks](https://www.kaggle.com/) with GPU acceleration.

### Running the Notebook

1. **Upload** `TE-MBT.ipynb` to Kaggle or open it in Jupyter/Colab.
2. **Enable GPU** in the notebook settings (Session → Accelerator → GPU).
3. **Run all cells** sequentially. The notebook will:
   - Download all four datasets via `kagglehub`
   - Load and clean the data
   - Tokenize text with three separate tokenizers
   - Instantiate the `MultiBranchTransformer` and load pre-trained weights
   - Run baseline evaluation (MultiBranchTransformer with all 3 branches active but without temporal/router/EWC components)
   - Smoke-test each novel component (Temporal Embedding, Router, EWC)
   - Train the Router via `train_with_ewc_lite()`
   - Evaluate the full TE-MBT model with timestamps
   - Run the complete XAI explainability pipeline

### Key Functions

| Function | Purpose |
|---|---|
| `evaluate_model(df_test, dataset_name, timestamps=None)` | Runs inference and returns accuracy + macro F1 |
| `train_with_ewc_lite(model, dataloader, ewc, epochs)` | Fine-tunes only the router, temporal gate, and classifier with EWC regularization |
| `normalize_timestamp(years)` | Converts raw years to normalized `[0, 1]` range for temporal embedding |
| `tokenize_data(batch)` | Tokenizes a batch with all three tokenizers simultaneously |

---

## Results

### Baseline (MultiBranchTransformer — all 3 branches active, no temporal/router/EWC components)

| Dataset | Accuracy |
|---|---|
| Combined Test Set | 0.9002 |
| Dataset 1 (Dyn. Hate Speech) | 0.8818 |
| Dataset 2 (HASOC 2021) | 0.7334 |
| Dataset 3 (Hate & Offensive) | 0.9435 |
| Dataset 4 (Sarcasm Headlines) | 0.9118 |

### TE-MBT (with Temporal Embedding + Router + EWC)

After training the router with `train_with_ewc_lite()`, the full TE-MBT model incorporates temporal timestamps, dynamic branch routing, and EWC regularization. Exact accuracy values depend on the training run; run the notebook end-to-end to reproduce the comparison heatmap that benchmarks TE-MBT against the baseline and other models.

The notebook produces a side-by-side heatmap visualization comparing all model variants (including published baselines loaded from `evaluation_results.csv`) across every dataset.

---

## Explainability (XAI)

The notebook includes a comprehensive XAI pipeline built with [LIME](https://github.com/marcotcr/lime), [SHAP](https://github.com/shap/shap), and [Captum](https://captum.ai/):

| Method | What It Shows |
|---|---|
| **Cross-Attention Heatmap** | Which branches attend to each other during fusion — reveals inter-branch information flow |
| **Router Decision Map** | Which branches the router activates for each sample — visualizes computational routing |
| **LIME** | Local word-level feature importance for individual predictions |
| **SHAP** | Global TF-IDF feature importance across multiple samples |
| **Captum Integrated Gradients** | Token-level attribution scores via gradient integration on the sarcasm branch embedding |
| **Branch Ablation Study** | Accuracy/F1 drop when each branch is zeroed out — quantifies branch contribution |

---

## Project Structure

```
TE-MBT-for-Hate-Speech/
├── TE-MBT.ipynb       # Complete notebook: model definition, training, evaluation, and XAI
└── README.md          # This file
```

---

## License

This project is provided for academic and research purposes.