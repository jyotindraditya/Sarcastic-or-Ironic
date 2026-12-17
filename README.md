# Sarcastic-or-Ironic
Sarcasm and Irony Detection in tweets
# Label-Aware Contrastive Representation Learning for Multi-Label Sarcasm and Irony Detection in Tweets

A deep learning approach for detecting sarcasm and irony in tweets using **RoBERTa, Transformer-based contextual representations, and label-aware contrastive learning**.

## Overview

Sarcasm and irony frequently overlap in social media text, making their detection challenging for conventional single-label classification models.

This project explores a multi-label classification framework that independently predicts whether a tweet expresses sarcasm, irony, both, or neither.

The proposed architecture combines a pretrained RoBERTa encoder, an additional Transformer layer, a multi-label classification head, and a contrastive projection head. It jointly optimizes classification and label-aware contrastive objectives to learn more discriminative representations.

## Key Features

- Multi-label sarcasm and irony detection.
- RoBERTa-based contextual text representation.
- Additional Transformer layer for contextual feature refinement.
- Independent sigmoid-based predictions for sarcasm and irony.
- Label-aware contrastive representation learning.
- Joint Binary Cross-Entropy and contrastive loss optimization.
- Comparative evaluation against multiple deep learning architectures.
- Ablation studies examining individual architectural components.

## Model Architecture

The proposed architecture consists of the following components:

1. **RoBERTa Encoder:** Extracts contextual representations from input tweets.
2. **Additional Transformer Layer:** Further processes contextual features through self-attention.
3. **Classification Head:** Predicts independent probabilities for sarcasm and irony.
4. **Contrastive Projection Head:** Projects representations into an embedding space for contrastive learning.
5. **Combined Loss:** Optimizes classification and contrastive objectives jointly.

### Architecture Flow

```text
              Input Tweet
                   |
                   v
             RoBERTa Encoder
                   |
                   v
         Additional Transformer
                   |
                   v
          Shared Representation
              /          \
             /            \
            v              v
    Classification     Contrastive
        Head           Projection Head
            |              |
            v              v
     Sigmoid Outputs   Contrastive Loss
            |              |
            v              |
     Sarcasm / Irony        |
       Predictions         |
            |              |
            +-------+------+
                    |
                    v
             Combined Loss
```

### Training Objective

The Proposed Model uses the following combined objective:

\[
L_{total}=L_{BCE}+\lambda L_{contrastive}
\]

Where:

- \(L_{BCE}\): Binary Cross-Entropy classification loss.
- \(L_{contrastive}\): Label-aware contrastive loss.
- \(\lambda\): Contrastive loss weighting coefficient.

The implemented contrastive loss is weighted using:

\[
\lambda = 0.1
\]

## Dataset

The project uses the Kaggle dataset **Tweets with Sarcasm and Irony**.

The original four categories are converted into two independent binary labels.

| Original Label | Sarcasm | Irony |
|---|---:|---:|
| Regular | 0 | 0 |
| Sarcasm | 1 | 0 |
| Irony | 0 | 1 |
| Figurative | 1 | 1 |

This representation allows the model to identify overlapping sarcasm and irony instead of treating them as mutually exclusive categories.

## Experimental Setup

All evaluated models share the same:

- Dataset.
- Training and testing split.
- Preprocessing pipeline.
- Testing data.
- Evaluation metrics.

Different architectures may use model-specific training configurations.

### Prediction Thresholds

| Label | Threshold |
|---|---:|
| Sarcasm | 0.46 |
| Irony | 0.45 |

## Results

### Model Comparison

The following table presents the performance of the evaluated models.

| Model | Macro F1 | Micro F1 | Hamming Loss | Exact Match |
|---|---:|---:|---:|---:|
| CNN-LSTM | 0.7967 | 0.7967 | 0.2583 | 0.4886 |
| RCNN-RoBERTa | 0.8012 | 0.8011 | 0.2453 | 0.5164 |
| SarcasmNet-inspired Hybrid | 0.8006 | 0.8006 | 0.2478 | 0.5092 |
| RoBERTa + BCE | 0.8374 | 0.8380 | 0.1988 | 0.6026 |
| RoBERTa + Contrastive | 0.8363 | 0.8369 | 0.2008 | 0.5985 |
| RoBERTa + Transformer + Contrastive | 0.8330 | 0.8298 | 0.1828 | 0.6344 |
| **Proposed Model** | **0.8473** | **0.8467** | **0.1444** | **0.7112** |

### Proposed Model: Per-Label Performance

| Label | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Sarcasm | 0.8678 | 0.8072 | 0.8364 |
| Irony | 1.0000 | 0.7515 | 0.8581 |

### Improvement over RoBERTa + BCE

| Metric | Relative Improvement |
|---|---:|
| Macro F1 | +1.18% |
| Micro F1 | +1.04% |
| Hamming Loss | 27.36% reduction |
| Exact Match | +18.02% |

The Proposed Model achieves improvements across all four reported aggregate evaluation metrics compared with the RoBERTa + BCE baseline.

## Ablation Study

The project also evaluates different architectural configurations to investigate the contribution of individual components.

| Configuration | Macro F1 | Micro F1 | Hamming Loss | Exact Match |
|---|---:|---:|---:|---:|
| RoBERTa Only | 0.8078 | 0.8079 | 0.2115 | 0.5841 |
| RoBERTa + Transformer + BCE | 0.8470 | 0.8464 | 0.1450 | 0.7100 |
| RoBERTa + BCE | 0.8374 | 0.8380 | 0.1988 | 0.6026 |
| RoBERTa + Contrastive | 0.8363 | 0.8369 | 0.2008 | 0.5985 |
| **Proposed Model** | **0.8473** | **0.8467** | **0.1444** | **0.7112** |
| Incongruity-Aware Attention + BCE | 0.8308 | 0.8283 | 0.1849 | 0.6301 |
| Incongruity-Aware Attention + BCE + Contrastive | 0.8294 | 0.8256 | 0.1914 | 0.6172 |
| RoBERTa + Transformer + Contrastive | 0.8330 | 0.8298 | 0.1828 | 0.6344 |

## Evaluation Metrics

The models are evaluated using four metrics:

- **Macro F1:** Measures the average F1-score across labels.
- **Micro F1:** Calculates aggregate precision and recall across all label predictions.
- **Hamming Loss:** Measures the fraction of incorrectly predicted labels.
- **Exact Match Ratio:** Measures the proportion of samples for which all predicted labels match the ground truth.

Higher Macro F1, Micro F1, and Exact Match values indicate better performance. Lower Hamming Loss indicates better performance.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch / Hugging Face Transformers (verify against implementation)
- **Pretrained Model:** RoBERTa
- **Libraries:** NumPy, Pandas, Scikit-learn
- **Development Environment:** Jupyter Notebook / Google Colab
- **Dataset:** Kaggle

## Project Structure

```text
.
├── notebooks/
│   ├── proposed_model.ipynb
│   ├── model_comparison.ipynb
│   └── ablation_study.ipynb
│
├── results/
│   ├── model_comparison/
│   ├── ablation_study/
│   └── figures/
│
├── README.md
└── requirements.txt
```

*Note: Update the structure to match the actual repository contents.*

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/jyotindraditya/<repository-name>.git
cd <repository-name>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

Download the **Tweets with Sarcasm and Irony** dataset from Kaggle and place the CSV files in the dataset directory expected by the notebooks.

### 4. Run the Notebooks

Open the notebooks using Jupyter Notebook or Google Colab.

Execute the preprocessing, training, and evaluation cells to reproduce the experiments.

*The exact dataset paths, dependency versions, and execution order should be checked against the notebooks.*

## Research Contributions

This project investigates:

- Multi-label formulation of overlapping sarcasm and irony detection.
- Contextual representation learning using RoBERTa.
- Additional Transformer-based feature refinement.
- Label-aware contrastive representation learning.
- Joint optimization of classification and contrastive objectives.
- Comparative evaluation and architectural ablation.

## Limitations and Future Work

Potential directions for further research include:

- Evaluating generalization across different social media datasets.
- Incorporating conversational context.
- Exploring alternative contrastive learning strategies.
- Investigating class imbalance and annotation ambiguity.
- Evaluating robustness across multiple random seeds.
- Exploring multilingual sarcasm and irony detection.

## Authors

- [First Author](#) 
- [Second Author](#)
- Pragya

## License

This repository is intended for academic and research purposes. Add an appropriate open-source license if you intend to permit reuse and redistribution.

## Acknowledgements

We acknowledge the creators of the dataset and the open-source research community behind Transformer architectures and contrastive learning.
