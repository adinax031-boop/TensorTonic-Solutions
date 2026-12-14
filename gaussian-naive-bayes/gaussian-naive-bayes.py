import math


def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    if not X_train or not X_test:
        return []

    classes = {}
    for x, y in zip(X_train, y_train):
        classes.setdefault(y, []).append(x)

    n_samples = len(X_train)
    n_features = len(X_train[0])
    eps = 1e-9

    stats = {}
    for label, rows in classes.items():
        log_prior = math.log(len(rows) / n_samples)
        means = []
        variances = []
        for col_idx in range(n_features):
            col = [row[col_idx] for row in rows]
            mean = sum(col) / len(col)
            var = sum((val - mean) ** 2 for val in col) / len(col) + eps
            means.append(mean)
            variances.append(var)
        stats[label] = (log_prior, means, variances)

    predictions = []
    for sample in X_test:
        best_label = None
        best_score = -math.inf

        for label, (log_prior, means, variances) in stats.items():
            score = log_prior
            for col_idx in range(n_features):
                val = sample[col_idx]
                mean = means[col_idx]
                var = variances[col_idx]
                log_pdf = -0.5 * math.log(2 * math.pi * var) - ((val - mean) ** 2) / (2 * var)
                score += log_pdf

            if score > best_score:
                best_score = score
                best_label = label

        predictions.append(best_label)

    return predictions
    