import torch

def fit_data_power_law(data_sizes: torch.Tensor, losses: torch.Tensor, target_sizes: torch.Tensor, floor_candidates: torch.Tensor) -> dict:
    """
    Returns a dict: floor, coefficient, exponent, predictions (float64 tensor), rmse.
    """
    pass
import torch

def fit_data_power_law(
    data_sizes: torch.Tensor,
    losses: torch.Tensor,
    target_sizes: torch.Tensor,
    floor_candidates: torch.Tensor
) -> dict:
    x = torch.log(data_sizes.to(torch.float64))
    losses = losses.to(torch.float64)
    targets = target_sizes.to(torch.float64)

    xc = x - x.mean()
    denom = torch.sum(xc.square())

    best = None
    best_rmse = float("inf")

    for E in floor_candidates.to(torch.float64):
        residual = losses - E

        if torch.any(residual <= 0):
            continue

        y = torch.log(residual)

        b = torch.sum(xc * (y - y.mean())) / denom
        a = y.mean() - b * x.mean()

        A = torch.exp(a)
        alpha = -b

        if not (
            torch.isfinite(A)
            and torch.isfinite(alpha)
            and A > 0
            and alpha > 0
        ):
            continue

        fitted = E + A * torch.exp(-alpha * x)
        rmse = torch.sqrt(
            torch.mean((fitted - losses).square())
        ).item()

        if best is None or rmse < best_rmse:
            best_rmse = rmse
            best = {
                "floor": E.item(),
                "coefficient": A.item(),
                "exponent": alpha.item(),
                "predictions": E + A * torch.exp(
                    -alpha * torch.log(targets)
                ),
                "rmse": rmse
            }

    return best