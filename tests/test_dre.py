import unittest
import numpy as np
from dre.model import DREModel

class TestDREModel(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        noise_level = 0.1
        
        self.X = np.random.normal(0, 1, size=(n_samples, n_features))
        true_w = np.random.normal(0, 1, size=(n_features,))
        self.y = np.maximum(0, self.X @ true_w) + np.random.normal(0, noise_level, size=(n_samples,))

    def test_dre_model_fit_predict(self):
        # Scale down parameters for fast testing
        model = DREModel(M=1, K=5, P=10, random_state=42)
        model.fit(self.X, self.y)
        
        preds = model.predict(self.X)
        self.assertEqual(preds.shape, self.y.shape)
        
        # MSE should be somewhat reasonable
        mse = np.mean((preds - self.y)**2)
        self.assertLess(mse, 2.0)

    def test_dre_model_with_validation(self):
        X_train, X_val = self.X[:150], self.X[150:]
        y_train, y_val = self.y[:150], self.y[150:]
        
        model = DREModel(M=1, K=5, P=10, random_state=42)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        
        preds = model.predict(X_val)
        self.assertEqual(preds.shape, y_val.shape)

if __name__ == '__main__':
    unittest.main()
