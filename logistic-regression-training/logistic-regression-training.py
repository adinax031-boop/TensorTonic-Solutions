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
    pass
    
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    t = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + t), t / (1 + t))


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 1000
) -> tuple[np.ndarray, float]:

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    N, D = X.shape

    w = np.zeros(D, dtype=np.float64)
    b = 0.0

    for _ in range(steps):
        # Forward pass
        p = _sigmoid(X @ w + b)

        # Prediction error
        error = p - y

        # Compute gradients
        dw = (X.T @ error) / N
        db = np.mean(error)

        # Gradient descent update
        w -= lr * dw
        b -= lr * db

    return w, float(b)
    