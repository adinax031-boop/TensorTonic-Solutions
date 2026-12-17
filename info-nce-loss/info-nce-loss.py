import numpy as np

def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    pass
    import numpy as np

def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    Z1 = np.asarray(Z1, dtype=np.float64)
    Z2 = np.asarray(Z2, dtype=np.float64)
    
    # 1. Compute similarity logits: (N, N)
    logits = (Z1 @ Z2.T) / temperature
    
    # 2. Subtract row-wise maximum for numerical stability (Log-Sum-Exp trick)
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted_logits = logits - row_max
    
    # 3. Compute log probabilities for the positive pairs along the diagonal
    positive_logits = np.diag(shifted_logits)
    log_sum_exp = np.log(np.sum(np.exp(shifted_logits), axis=1))
    
    # 4. Compute mean negative log-likelihood and return as a Python float
    loss = -np.mean(positive_logits - log_sum_exp)
    return float(loss)
    