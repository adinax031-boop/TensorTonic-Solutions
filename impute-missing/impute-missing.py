import numpy as np


def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    # Convert input list to a float NumPy array (turns None into np.nan)
    arr = np.array(X, dtype=float)

    # Handle 1D arrays
    if arr.ndim == 1:
        if strategy == "mean":
            fill_val = np.nanmean(arr)
        elif strategy == "median":
            fill_val = np.nanmedian(arr)
        elif strategy == "zero":
            fill_val = 0.0
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # If the entire array is NaN, fallback to 0.0
        if np.isnan(fill_val):
            fill_val = 0.0

        arr[np.isnan(arr)] = fill_val
        return arr

    # Handle 2D arrays (imputing column-by-column)
    elif arr.ndim == 2:
        if strategy == "mean":
            col_vals = np.nanmean(arr, axis=0)
        elif strategy == "median":
            col_vals = np.nanmedian(arr, axis=0)
        elif strategy == "zero":
            col_vals = np.zeros(arr.shape[1])
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Replace any all-NaN column statistics with 0.0
        col_vals = np.where(np.isnan(col_vals), 0.0, col_vals)

        # Find indices where values are NaN and fill with the corresponding column statistic
        nan_rows, nan_cols = np.where(np.isnan(arr))
        arr[nan_rows, nan_cols] = col_vals[nan_cols]
        return arr

    return arr
    