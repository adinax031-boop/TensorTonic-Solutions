import torch

def pairwise_elo_fit(
    num_models: int, model_a: torch.Tensor, model_b: torch.Tensor,
    outcomes: torch.Tensor, steps: int, learning_rate: int | float,
) -> dict:
    """
    Returns a dict: ratings, rankings, fitted_probabilities, component_ids (tensors), connected (bool).
    """
    pass

import torch
import math


def pairwise_elo_fit(
    num_models: int,
    model_a: torch.Tensor,
    model_b: torch.Tensor,
    outcomes: torch.Tensor,
    steps: int,
    learning_rate: int | float,
) -> dict:

    device = outcomes.device
    N = num_models
    M = outcomes.numel()

    ratings = torch.zeros(
        N, dtype=torch.float64, device=device
    )

    a = model_a
    b = model_b
    y = outcomes.detach().to(torch.float64)

    scale = math.log(10.0) / 400.0

    # Full-batch Elo gradient updates
    if M > 0:
        for _ in range(steps):
            probabilities = torch.sigmoid(
                scale * (ratings[a] - ratings[b])
            )

            residuals = y - probabilities

            gradient = torch.zeros_like(ratings)

            gradient.index_add_(0, a, residuals)
            gradient.index_add_(0, b, -residuals)

            gradient *= scale / M

            ratings = ratings + learning_rate * gradient

            # Global mean centering
            ratings = ratings - ratings.mean()

    # Probabilities from the final ratings
    fitted_probabilities = torch.sigmoid(
        scale * (ratings[a] - ratings[b])
    )

    # Descending rating; lower index wins exact ties
    rankings = torch.argsort(
        ratings, descending=True, stable=True
    )

    # Union-find for connected components
    parent = list(range(N))
    size = [1] * N

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx = find(x)
        ry = find(y)

        if rx == ry:
            return

        if size[rx] < size[ry]:
            rx, ry = ry, rx

        parent[ry] = rx
        size[rx] += size[ry]

    for u, v in zip(a.tolist(), b.tolist()):
        union(u, v)

    # Assign component IDs by smallest model index
    root_to_id = {}
    components = []

    for i in range(N):
        root = find(i)

        if root not in root_to_id:
            root_to_id[root] = len(root_to_id)

        components.append(root_to_id[root])

    component_ids = torch.tensor(
        components,
        dtype=torch.int64,
        device=device,
    )

    return {
        "ratings": ratings,
        "rankings": rankings,
        "fitted_probabilities": fitted_probabilities,
        "component_ids": component_ids,
        "connected": len(root_to_id) == 1,
    }
