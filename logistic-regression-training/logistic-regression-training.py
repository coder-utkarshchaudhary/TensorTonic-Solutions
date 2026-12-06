import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    n,m = X.shape
    W, b = np.zeros(m, dtype=np.float64), np.float64(0.0)
    for epoch in range(steps):
        forward = _sigmoid(X@W + b)
        dl_dW = X.T@(forward-y)/n
        dl_db = np.mean(forward-y)
        W-=lr*dl_dW
        b-=lr*dl_db

    return (W,b)