import numpy as np
X = np.random.normal(0, 1, size=(200, 10))
w = np.random.normal(0, 1, size=(10,))
import warnings
warnings.filterwarnings('error')
try:
    y = X @ w
    print(np.isnan(y).any())
except Exception as e:
    print("Caught:", type(e))
    # run without error to check nan
    warnings.filterwarnings('ignore')
    y_again = X @ w
    print("Has NaNs:", np.isnan(y_again).any())
    print("Has Infs:", np.isinf(y_again).any())
