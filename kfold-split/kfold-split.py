import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    # Write code here
    pass
    
import numpy as np


def kfold_split(
    N: int,
    k: int,
    shuffle: bool = True,
    seed: int = 0
) -> list:

    indices = np.arange(N, dtype=np.int64)

    if shuffle:
        indices = np.random.default_rng(seed).permutation(indices)

    folds = np.array_split(indices, k)

    return [
        {
            "train_idx": np.concatenate(folds[:i] + folds[i + 1:]),
            "val_idx": folds[i].copy()
        }
        for i in range(k)
    ]
    