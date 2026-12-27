import numpy as np

def frechet_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """
    Returns the squared Frechet distance between Gaussian fits of the two feature sets as a Python float.
    """
    pass
import numpy as np

def frechet_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    a = np.asarray(features_a, dtype=np.float64)
    b = np.asarray(features_b, dtype=np.float64)

    ma, mb = a.mean(axis=0), b.mean(axis=0)
    x, y = a - ma, b - mb

    A = x.T @ x / (len(a) - 1)
    B = y.T @ y / (len(b) - 1)

    w, v = np.linalg.eigh(A)
    S = (v * np.sqrt(np.maximum(w, 0))) @ v.T

    C = S @ B @ S
    C = (C + C.T) * 0.5

    e = np.linalg.eigvalsh(C)

    d = np.sum((ma - mb)**2)
    d += np.trace(A) + np.trace(B)
    d -= 2 * np.sqrt(np.maximum(e, 0)).sum()

    return float(d)