import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge

class DRELayer:
    def __init__(self, K=500, P=100, gamma_range=(0.25, 1.25), a=1.0, ridge_penalties=None, random_state=None):
        self.K = K
        self.P = P
        self.gamma_range = gamma_range
        self.a = a
        if ridge_penalties is None:
            self.ridge_penalties = [0.0001, 0.001, 0.01, 0.1, 1.0, 5.1, 10.1, 15.1, 20.1, 25.1, 
                                    30.1, 35.1, 40.1, 45.1, 50.1, 55.1, 60.1, 65.1, 70.1, 75.1,
                                    80.1, 85.1, 90.1, 95.1, 100.1, 1000.0, 2000.0, 5000.0, 10000.0]
        else:
            self.ridge_penalties = ridge_penalties
        self.L = len(self.ridge_penalties)
        self.random_state = random_state
        self.gammas = None
        self.weights = []  # List of K arrays of shape (D, P)
        self.biases = []   # List of K arrays of shape (1, P)
        self.layer_models = [] # List of K tuples, each containing U, mu, and U^T Z^T y / n for training
        self.betas = [] # K x L list of beta vectors

    def _relu(self, x):
        return np.maximum(0, x)

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        n, D = X.shape
        self.gammas = rng.uniform(self.gamma_range[0], self.gamma_range[1], size=self.K)
        
        self.weights = []
        self.biases = []
        self.betas = []
        self.uncentered_stds = []
        
        y_pred_ensemble = np.zeros((n, self.K * self.L))
        col_idx = 0
        
        for k in range(self.K):
            # Draw random weights and biases
            gamma_k = self.gammas[k]
            # w shape (D, P) drawn from N(0, gamma_k * I)
            w_k = rng.normal(0, np.sqrt(gamma_k), size=(D, self.P))
            # b shape (1, P) drawn from U(-a, a)
            b_k = rng.uniform(-self.a, self.a, size=(1, self.P))
            
            self.weights.append(w_k)
            self.biases.append(b_k)
            
            # Form random features
            # Z dimension is (n, P)
            Z_k = self._relu(X @ w_k * (D ** -0.5) + b_k)
            
            # Fast ridge using eigenvalue decomposition
            cov_Z = (Z_k.T @ Z_k) / n
            mu, U = np.linalg.eigh(cov_Z)
            # Clip small negative eigenvalues due to numerical errors
            mu = np.maximum(mu, 0.0)
            
            Zty_n = (Z_k.T @ y) / n
            U_T_Zty_n = U.T @ Zty_n
            
            betas_k = []
            stds_k = []
            for l, lam in enumerate(self.ridge_penalties):
                # beta_lam = U diag(mu + lam)^{-1} U^T (Z^T y / n)
                beta_lam = U @ (U_T_Zty_n / (mu + lam))
                betas_k.append(beta_lam)
                
                # Predict
                y_hat = Z_k @ beta_lam
                
                # Batch normalize by uncentered standard deviation
                uncentered_std = np.sqrt(np.mean(y_hat ** 2))
                stds_k.append(uncentered_std)
                
                if uncentered_std > 1e-8:
                    y_hat = y_hat / uncentered_std
                
                y_pred_ensemble[:, col_idx] = y_hat
                col_idx += 1
            
            self.betas.append(betas_k)
            self.uncentered_stds.append(stds_k)
            
        return y_pred_ensemble

    def transform(self, X):
        # Predict on new data
        n, D = X.shape
        y_pred_ensemble = np.zeros((n, self.K * self.L))
        col_idx = 0
        
        for k in range(self.K):
            w_k = self.weights[k]
            b_k = self.biases[k]
            Z_k = self._relu(X @ w_k * (D ** -0.5) + b_k)
            
            for l in range(self.L):
                beta_lam = self.betas[k][l]
                y_hat = Z_k @ beta_lam
                
                uncentered_std = self.uncentered_stds[k][l]
                if uncentered_std > 1e-8:
                    y_hat = y_hat / uncentered_std
                    
                y_pred_ensemble[:, col_idx] = y_hat
                col_idx += 1
                
        return y_pred_ensemble


class DREModel(BaseEstimator, RegressorMixin):
    def __init__(self, M=1, K=500, P=100, gamma_range=(0.25, 1.25), a=1.0, ridge_penalties=None, random_state=None):
        """
        Deep Regression Ensembles
        
        Parameters:
        - M: number of intermediate non-linear layers (network depth = M + 1). If M=0, only a linear layer.
        - K: number of random feature groups per layer
        - P: number of random features per group
        - gamma_range: uniform distribution range for random weights variance
        - a: bound for uniform distribution of biases
        - ridge_penalties: list of lambda penalties to consider.
        """
        self.M = M
        self.K = K
        self.P = P
        self.gamma_range = gamma_range
        self.a = a
        self.ridge_penalties = ridge_penalties
        self.random_state = random_state
        self.layers = []
        self.final_ridge = None
        
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Fits DRE layer by layer myopically using the training data.
        The final layer's ridge penalty is chosen based on X_val, y_val.
        If X_val, y_val are not provided, it falls back to LOOCV or standard RidgeCV on training data.
        """
        X_curr = X_train
        
        if self.ridge_penalties is None:
            self.ridge_penalties = [0.0001, 0.001, 0.01, 0.1, 1.0, 5.1, 10.1, 15.1, 20.1, 25.1, 
                                    30.1, 35.1, 40.1, 45.1, 50.1, 55.1, 60.1, 65.1, 70.1, 75.1,
                                    80.1, 85.1, 90.1, 95.1, 100.1, 1000.0, 2000.0, 5000.0, 10000.0]
        
        # Train layers
        for m in range(self.M):
            # Seed varies by layer
            layer_seed = self.random_state + m if self.random_state is not None else None
            layer = DRELayer(K=self.K, P=self.P, gamma_range=self.gamma_range, a=self.a, 
                             ridge_penalties=self.ridge_penalties, random_state=layer_seed)
            X_curr = layer.fit(X_curr, y_train)
            self.layers.append(layer)
            
        # Final layer selects optimal lambda from self.ridge_penalties
        # using the validation set
        if X_val is not None and y_val is not None:
            X_val_curr = X_val
            for layer in self.layers:
                X_val_curr = layer.transform(X_val_curr)
                
            best_lam = None
            best_val_loss = float('inf')
            best_ridge = None
            
            for lam in self.ridge_penalties:
                # Train on train
                ridge = Ridge(alpha=lam * X_curr.shape[0], fit_intercept=False) # standard sklearn alpha relates to our lam by n
                ridge.fit(X_curr, y_train)
                # Predict on val
                preds = ridge.predict(X_val_curr)
                loss = np.mean((preds - y_val)**2)
                
                if loss < best_val_loss:
                    best_val_loss = loss
                    best_lam = lam
                    best_ridge = ridge
                    
            self.final_ridge = best_ridge
        else:
            from sklearn.linear_model import RidgeCV
            alphas = np.array(self.ridge_penalties) * X_curr.shape[0]
            self.final_ridge = RidgeCV(alphas=alphas, fit_intercept=False)
            self.final_ridge.fit(X_curr, y_train)
            
        return self

    def predict(self, X):
        X_curr = X
        for layer in self.layers:
            X_curr = layer.transform(X_curr)
            
        return self.final_ridge.predict(X_curr)
