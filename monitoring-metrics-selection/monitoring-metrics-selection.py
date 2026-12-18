def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """
    Returns a dictionary of metrics.
    """
    # Write code here
    pass
    
def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    n = len(y_true)

    if system_type == "classification":
        tp = fp = tn = fn = 0

        for t, p in zip(y_true, y_pred):
            if t == 1 and p == 1:
                tp += 1
            elif t == 0 and p == 0:
                tn += 1
            elif t == 0 and p == 1:
                fp += 1
            elif t == 1 and p == 0:
                fn += 1

        return {
            "accuracy": (tp + tn) / n,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        }

    elif system_type == "regression":
        errors = [t - p for t, p in zip(y_true, y_pred)]

        return {
            "mae": sum(abs(e) for e in errors) / n,
            "rmse": (sum(e ** 2 for e in errors) / n) ** 0.5
        }

    elif system_type == "ranking":
        ranked = sorted(range(n), key=lambda i: -y_pred[i])
        hits = sum(y_true[i] == 1 for i in ranked[:3])
        total = sum(t == 1 for t in y_true)

        return {
            "precision_at_3": hits / 3,
            "recall_at_3": hits / total if total else 0.0
        }
        