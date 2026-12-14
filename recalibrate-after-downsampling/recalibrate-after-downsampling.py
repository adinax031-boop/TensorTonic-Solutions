import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    """
    Returns the corrected probabilities for a model trained after keeping only
    a fraction of the negatives.
    """
    p_arr = np.asarray(p, dtype=float)
    w = negative_keep_rate
    return (p_arr * w) / (p_arr * w + (1.0 - p_arr))
    