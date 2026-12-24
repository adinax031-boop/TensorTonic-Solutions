import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    pass

import numpy as np


def matrix_transpose(A: list) -> np.ndarray:
    A = np.asarray(A)
    N, M = A.shape

    result = np.empty((M, N), dtype=A.dtype)

    for i in range(N):
        result[:, i] = A[i, :]

    return result
    