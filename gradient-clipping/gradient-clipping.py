import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    # Write code here
    pass
    
import numpy as np

def clip_gradients(g: np.ndarray, max_norm: float) -> np.ndarray:
    g = np.asarray(g, dtype=float)
    norm = np.sqrt(np.sum(g ** 2))

    if norm > max_norm:
        g = g * (max_norm / norm)

    return g
    