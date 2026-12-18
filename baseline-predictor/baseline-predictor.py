def baseline_predict(ratings_matrix: list, target_pairs: list) -> list:
    """
    Returns the baseline predictions for the requested user-item pairs.
    """
    # Write code here
    pass
    
def baseline_predict(ratings_matrix: list, target_pairs: list) -> list:
    m = len(ratings_matrix)
    n = len(ratings_matrix[0])

    user_sum = [0] * m
    user_count = [0] * m
    item_sum = [0] * n
    item_count = [0] * n

    total = 0
    count = 0

    for u, row in enumerate(ratings_matrix):
        for i, rating in enumerate(row):
            if rating != 0:
                total += rating
                count += 1

                user_sum[u] += rating
                user_count[u] += 1

                item_sum[i] += rating
                item_count[i] += 1

    mu = total / count

    user_bias = [
        user_sum[u] / user_count[u] - mu
        if user_count[u] else 0.0
        for u in range(m)
    ]

    item_bias = [
        item_sum[i] / item_count[i] - mu
        if item_count[i] else 0.0
        for i in range(n)
    ]

    return [
        mu + user_bias[u] + item_bias[i]
        for u, i in target_pairs
    ]
    