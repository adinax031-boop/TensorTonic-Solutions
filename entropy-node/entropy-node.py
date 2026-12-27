import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    pass
    import numpy as np


def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    if len(y) == 0:
        return 0.0

    # Count occurrences of each unique class label
    _, counts = np.unique(y, return_counts=True)

    # Calculate the probability of each class
    probabilities = counts / len(y)

    # Compute Shannon entropy (base 2) and cast to standard Python float
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return float(entropy)
