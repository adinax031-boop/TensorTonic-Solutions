import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    # Write code here
    pass
    
import numpy as np


def gini_impurity(y_left: list, y_right: list) -> float:

    def gini(y):
        if len(y) == 0:
            return 0.0

        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)

        return 1.0 - np.sum(p ** 2)

    n_left = len(y_left)
    n_right = len(y_right)
    n = n_left + n_right

    if n == 0:
        return 0.0

    result = (
        n_left * gini(y_left)
        + n_right * gini(y_right)
    ) / n

    return float(result)
    