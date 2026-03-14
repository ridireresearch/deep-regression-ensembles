import numpy as np
from dre.model import DREModel
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

def run_example():
    # 1. Generate Synthetic Data
    # ----------------------------------------------------
    # A simple non-linear generative process (Single ReLU neuron) as mentioned in the paper:
    # y = ReLU(X @ w) + noise
    
    np.random.seed(42)
    n_samples = 3000
    n_features = 50
    noise_level = 0.1
    
    X = np.random.normal(0, 1, size=(n_samples, n_features))
    true_w = np.random.normal(0, 1, size=(n_features,))
    y = np.maximum(0, X @ true_w) + np.random.normal(0, noise_level, size=(n_samples,))
    
    # 2. Split Data
    # ----------------------------------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # 3. Initialize the DRE Model
    # ----------------------------------------------------
    # Setting K (number of sub-models per layer), P (random features per subset)
    # Using 1 non-linear layer, meaning depth 2 (M=1).
    dre = DREModel(M=1, K=10, P=20, random_state=123)
    
    print("Training Deep Regression Ensembles (DRE)...")
    # 4. Train
    # ----------------------------------------------------
    dre.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    
    # 5. Predict & Evaluate
    # ----------------------------------------------------
    y_pred = dre.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"Test MSE: {mse:.4f}")
    
    # Compare against simple linear model (Ridge)
    from sklearn.linear_model import RidgeCV
    ridge = RidgeCV()
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    ridge_mse = mean_squared_error(y_test, ridge_pred)
    
    print(f"Standard Ridge MSE: {ridge_mse:.4f}")
    
if __name__ == "__main__":
    run_example()
