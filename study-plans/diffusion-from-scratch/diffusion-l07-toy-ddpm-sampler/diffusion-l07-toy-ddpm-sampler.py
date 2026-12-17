import math
from typing import Optional

import torch

def toy_ddpm_sample(x_T: torch.Tensor, betas: torch.Tensor, noise: torch.Tensor, params: dict, embed_dim: int, clip_value: Optional[float]) -> dict:
    """
    Returns a dict with "samples" of shape (N, D) and "pred_x0" of shape (T, N, D).
    """
    pass
import math
from typing import Optional
import torch


def toy_ddpm_sample(
    x_T: torch.Tensor,
    betas: torch.Tensor,
    noise: torch.Tensor,
    params: dict,
    embed_dim: int,
    clip_value: Optional[float],
) -> dict:
    """
    Returns a dict with "samples" of shape (N, D) and "pred_x0" of shape (T, N, D).
    """
    orig_dtype = x_T.dtype
    device = x_T.device
    
    # Perform intermediate math in float32 (or float64 if x_T is float64) for precision
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    x_t = x_T.to(dtype=work_dtype)
    betas = betas.to(device=device, dtype=work_dtype)
    noise = noise.to(device=device, dtype=work_dtype)

    W1 = params["W1"].to(device=device, dtype=work_dtype)
    b1 = params["b1"].to(device=device, dtype=work_dtype)
    W2 = params["W2"].to(device=device, dtype=work_dtype)
    b2 = params["b2"].to(device=device, dtype=work_dtype)

    T = betas.shape[0]
    N, D = x_t.shape

    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    half = embed_dim // 2
    if half > 0:
        idx = torch.arange(half, device=device, dtype=work_dtype)
        freqs = torch.exp(-math.log(10000.0) * idx / half)
    else:
        freqs = torch.empty(0, device=device, dtype=work_dtype)

    pred_x0_list = []

    for k in range(T):
        t = T - 1 - k

        # Sinusoidal timestep embedding e(t)
        if half > 0:
            args = float(t) * freqs
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=0)
        else:
            emb = torch.empty(0, device=device, dtype=work_dtype)

        if embed_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(1, device=device, dtype=work_dtype)], dim=0)

        emb_batch = emb.unsqueeze(0).expand(N, embed_dim)

        # Forward pass through 2-layer MLP noise predictor
        inp = torch.cat([x_t, emb_batch], dim=-1)
        h = inp @ W1 + b1
        h = h * torch.sigmoid(h)  # SiLU activation
        eps_hat = h @ W2 + b2

        # Compute predicted x_0
        alpha_bar_t = alpha_bars[t]
        x0_hat = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps_hat) / torch.sqrt(alpha_bar_t)

        if clip_value is not None:
            x0_hat = torch.clamp(x0_hat, min=-clip_value, max=clip_value)

        pred_x0_list.append(x0_hat)

        # Compute posterior mean mu and sample x_{t-1}
        if t == 0:
            x_t = x0_hat
        else:
            alpha_t = alphas[t]
            alpha_bar_prev = alpha_bars[t - 1]
            beta_t = betas[t]

            denom = 1.0 - alpha_bar_t
            coef_x0 = (beta_t * torch.sqrt(alpha_bar_prev)) / denom
            coef_xt = ((1.0 - alpha_bar_prev) * torch.sqrt(alpha_t)) / denom
            mu = coef_x0 * x0_hat + coef_xt * x_t

            beta_tilde_t = beta_t * (1.0 - alpha_bar_prev) / denom
            x_t = mu + torch.sqrt(beta_tilde_t) * noise[k]

    pred_x0 = torch.stack(pred_x0_list, dim=0).to(dtype=orig_dtype)
    samples = x_t.to(dtype=orig_dtype)

    return {
        "samples": samples,
        "pred_x0": pred_x0,
    }
    