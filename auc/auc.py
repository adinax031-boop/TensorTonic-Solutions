import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """
    Returns the area as a float.
    """
    # Write code here
    pass
    import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """
    Returns the area as a float.
    """
    # Ensure points are sorted by fpr in ascending order
    sorted_pairs = sorted(zip(fpr, tpr))
    fpr_sorted = [p[0] for p in sorted_pairs]
    tpr_sorted = [p[1] for p in sorted_pairs]
    
    # Calculate area using the trapezoidal rule
    return float(np.trapezoid(tpr_sorted, fpr_sorted))
    