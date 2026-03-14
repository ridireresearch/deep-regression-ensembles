# Deep Regression Ensembles

Deep Regression Ensembles (DRE) is an implementation of the methodology described in the 2022 paper **"Deep Regression Ensembles"** by Antoine Didisheim, Bryan Kelly, and Semyon Malamud.

## Overview

DRE bridges the gap between deep neural networks (DNNs) and two-layer neural networks trained with random feature regression. It achieves state-of-the-art predictive performance par with or exceeding DNNs, but at a computational cost that is orders of magnitude smaller because it bypasses Stochastic Gradient Descent (SGD) entirely. DRE is analytically tractable and features highly parallelizable sub-models.

Each layer of DRE consists of two components:
1. **Random Features**: Randomly drawn input weights transforming the previous layer's output using a non-linear activation (ReLU). 
2. **Ridge Regression Ensemble**: Output weights trained myopically using linear ridge regression over a diverse grid of Ridge penalties ($\lambda$). Fast eigenvalue decomposition makes evaluating the grid of penalties extremely fast.

A single DRE layer produces an ensemble of predictions from different non-linear subsets and different penalty regularization strengths, which is then batch-normalized and passed to the next layer. The final layer tunes the only hyperparameter, the ultimate $\lambda^*$, via a validation set.

## Installation

You can install the dependencies via `pip`:

```bash
pip install -r requirements.txt
```

Prerequisites:
- `numpy >= 1.20.0`
- `scipy >= 1.7.0`
- `scikit-learn >= 1.0.0`

## Quick Start

The DRE API is designed to be fully compatible with `scikit-learn` and is simple to integrate.

```python
import numpy as np
from dre.model import DREModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 1. Generate Synthetic Data
X = np.random.normal(0, 1, size=(2000, 50))
true_w = np.random.normal(0, 1, size=(50,))
y = np.maximum(0, X @ true_w) + np.random.normal(0, 0.1, size=(2000,))

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# 2. Initialize DRE
# M=1 means one hidden non-linear layer, total depth = M + 1 = 2
dre = DREModel(M=1, K=10, P=20, random_state=123)

# 3. Train
# Pass X_val and y_val for final layer hyperparameter tuning
dre.fit(X_train, y_train, X_val=X_val, y_val=y_val)

# 4. Evaluate
y_pred = dre.predict(X_test)
print(f"Test MSE: {mean_squared_error(y_test, y_pred):.4f}")
```

You can run a full demonstration using the provided example script:
```bash
python -m examples.simple_regression
```

## Abstract
*From the paper:*
"We introduce a methodology for designing and training deep neural networks (DNN) that we call “Deep Regression Ensembles" (DRE)... Each layer of DRE has two components, randomly drawn input weights and output weights trained myopically... Our experiments show that a single DRE architecture is at par with or exceeds state-of-the-art DNN in many data sets. Yet, because DRE neural weights are either known in closed-form or randomly drawn, its computational cost is orders of magnitude smaller than DNN."

## Citation
Didisheim, A., Kelly, B., & Malamud, S. (2022). Deep Regression Ensembles. Swiss Finance Institute Research Paper No. 22-26.
