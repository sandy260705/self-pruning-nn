# Self-Pruning Neural Network (Tredence Case Study)

## Overview

This project implements a self-pruning neural network where each weight is associated with a learnable gate. The model learns to automatically remove less important connections during training.

## Key Idea

Each weight has a gate value between 0 and 1 (using sigmoid). If a gate approaches 0, the corresponding weight is effectively pruned.

## Sparsity Mechanism

We use L1 regularization on gate values:

Total Loss = Classification Loss + λ × Sparsity Loss

L1 regularization encourages many gate values to become zero, resulting in a sparse network.

## Results

| Lambda | Accuracy | Sparsity |
| ------ | -------- | -------- |
| 0.0001 | 47.94%   | 52.83%   |
| 0.001  | 45.31%   | 58.24%   |
| 0.01   | XX%      | XX%      |

## Observations

* Increasing λ increases sparsity
* Higher sparsity reduces accuracy
* Demonstrates trade-off between model size and performance

## Gate Distribution

The histogram shows most gate values concentrated near 0, indicating successful pruning.

![Gate Distribution](gate_distribution.png)

## Technologies Used

* Python
* PyTorch
* Matplotlib

## How to Run

```bash
pip install torch torchvision matplotlib numpy
python self_pruning_nn.py
```
