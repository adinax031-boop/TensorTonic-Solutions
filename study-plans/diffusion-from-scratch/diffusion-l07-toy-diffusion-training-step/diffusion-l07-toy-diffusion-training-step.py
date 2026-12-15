import math
import torch

def toy_diffusion_training_step(
    x0: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor,
    alpha_bars: torch.Tensor,
    params: dict,
    embed_dim: int,
    learning_rate: float,
    max_grad_norm: float,
) -> dict:
    """
    Returns a dict with "loss" (float), "grad_norm" (float, before clipping)
    and "params" (dict of updated tensors).
    """
    dtype = x0.dtype
    device = x0.device
    B = x0.shape[0]

    # 1. Forward diffusion: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
    ab_t = alpha_bars[timesteps].to(dtype=dtype).unsqueeze(-1)  # (B, 1)
    x_t = torch.sqrt(ab_t) * x0 + torch.sqrt(1.0 - ab_t) * noise

    # 2. Sinusoidal timestep embedding: e(t) = [cos(t * f), sin(t * f)]
    half = embed_dim // 2
    if half > 0:
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=dtype, device=device) / half
        )
        args = timesteps.to(dtype=dtype).unsqueeze(-1) * freqs.unsqueeze(0)
        t_emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    else:
        t_emb = torch.empty((B, 0), dtype=dtype, device=device)

    if embed_dim % 2 == 1:
        t_emb = torch.cat([t_emb, torch.zeros((B, 1), dtype=dtype, device=device)], dim=-1)

    # 3. Clone parameters with requires_grad=True so input dict tensors stay unmodified
    keys = ["W1", "b1", "W2", "b2"]
    w = {k: params[k].detach().clone().requires_grad_(True) for k in keys}

    # 4. Time-conditioned MLP forward pass: [x_t, t_emb] -> Linear -> SiLU -> Linear
    inp = torch.cat([x_t, t_emb], dim=-1)
    h = torch.nn.functional.silu(inp @ w["W1"] + w["b1"])
    eps_pred = h @ w["W2"] + w["b2"]

    # 5. MSE loss averaged over all B * D entries
    loss = torch.mean((eps_pred - noise) ** 2)
    loss.backward()

    # 6. Global L2 norm before clipping & gradient clipping
    grad_sq_sum = sum(torch.sum(w[k].grad ** 2) for k in keys)
    grad_norm = torch.sqrt(grad_sq_sum).item()

    clip_coef = min(1.0, max_grad_norm / (grad_norm + 1e-12))

    # 7. SGD parameter update
    updated_params = {}
    with torch.no_grad():
        for k in keys:
            clipped_grad = w[k].grad * clip_coef
            updated_params[k] = (w[k] - learning_rate * clipped_grad).detach()

    return {
        "loss": float(loss.item()),
        "grad_norm": float(grad_norm),
        "params": updated_params,
    }
    