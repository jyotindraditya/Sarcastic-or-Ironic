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
- \(L_{contrastive}\
