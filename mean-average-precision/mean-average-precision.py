import numpy as np

def mean_average_precision(y_true_list: list, y_score_list: list, k: int | None = None) -> dict:
    """
    Returns a dictionary with map_value and ap_per_query.
    """
    ap_per_query = []

    for y_true, y_score in zip(y_true_list, y_score_list):
        y_true = np.asarray(y_true)
        y_score = np.asarray(y_score)

        # Sort indices by descending predicted score
        sorted_indices = np.argsort(y_score)[::-1]
        y_true_sorted = y_true[sorted_indices]

        # Apply top-k cutoff if k is provided
        if k is not None:
            y_true_sorted = y_true_sorted[:k]

        # Total number of relevant items (or min(total_relevant, k) depending on convention)
        # Standard definition uses total relevant items in the ground truth for the query
        num_relevant = np.sum(y_true)

        if num_relevant == 0:
            ap_per_query.append(0.0)
            continue

        # Calculate precision at each rank where a relevant item occurs
        precisions = []
        relevant_hits = 0

        for i, is_relevant in enumerate(y_true_sorted, start=1):
            if is_relevant == 1:
                relevant_hits += 1
                precisions.append(relevant_hits / i)

        # Average precision for this query
        ap = sum(precisions) / num_relevant
        ap_per_query.append(float(ap))

    # Mean Average Precision across all queries
    map_value = float(np.mean(ap_per_query)) if ap_per_query else 0.0

    return {
        "map_value": map_value,
        "ap_per_query": ap_per_query
    }
    