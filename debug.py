import numpy as np
from dre.model import DREModel

n_samples = 200
n_features = 10
X = np.random.normal(0, 1, size=(n_samples, n_features))
y = np.maximum(0, X @ np.random.normal(0, 1, size=(n_features,)))

# Track values inside
import warnings
warnings.filterwarnings('error')

try:
    model = DREModel(M=1, K=5, P=10, random_state=42)
    model.fit(X, y)
    print("Fit completed without warning")
except Exception as e:
    print(f"Error during fit: {e}")

try:
    preds = model.predict(X)
    print("Predict completed without warning")
except Exception as e:
    print(f"Error during predict: {e}")
