import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = 0 for an empty batch. Otherwise use max_len or, if omitted, the longest sequence length.
    """
    # Your code here
    pass
    import numpy as np

def pad_sequences(seqs, pad_value=0, max_len=None):
    if len(seqs) == 0:
        return np.empty((0, 0), dtype=int)

    if max_len is None:
        max_len = max(map(len, seqs))

    out = np.full((len(seqs), max_len), pad_value, dtype=int)

    for i, s in enumerate(seqs):
        n = min(len(s), max_len)
        out[i, :n] = s[:n]

    return out