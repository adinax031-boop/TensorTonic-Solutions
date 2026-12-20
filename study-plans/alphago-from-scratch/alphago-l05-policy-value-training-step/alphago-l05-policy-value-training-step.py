import torch

def policy_value_training_step(
    features: torch.Tensor,
    policy_weight: torch.Tensor,
    policy_bias: torch.Tensor,
    value_weight: torch.Tensor,
    value_bias: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    learning_rate: float,
    l2_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns detached float32 tensors: loss, policy weight/bias, value weight/bias.
    """
    pass

import torch
import torch.nn.functional as F


def policy_value_training_step(
    features: torch.Tensor,
    policy_weight: torch.Tensor,
    policy_bias: torch.Tensor,
    value_weight: torch.Tensor,
    value_bias: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    learning_rate: float,
    l2_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    X = features.detach().float()
    pi = target_policies.detach().float()
    z = target_values.detach().float()

    with torch.enable_grad():
        # Create independent trainable parameters
        Wp = policy_weight.detach().clone().float().requires_grad_(True)
        bp = policy_bias.detach().clone().float().requires_grad_(True)
        wv = value_weight.detach().clone().float().requires_grad_(True)
        bv = value_bias.detach().clone().float().requires_grad_(True)

        # Policy head
        logits = X @ Wp.T + bp
        log_probs = F.log_softmax(logits, dim=-1)

        policy_loss = -(pi * log_probs).sum(dim=-1).mean()

        # Value head
        values = torch.tanh(X @ wv + bv)
        value_loss = ((values - z) ** 2).mean()

        # L2 regularization of all four parameters
        l2_loss = l2_coefficient * (
            Wp.square().sum()
            + bp.square().sum()
            + wv.square().sum()
            + bv.square().sum()
        )

        # Combined pre-update loss
        loss = policy_loss + value_loss + l2_loss

        # Differentiate the same original objective
        params = (Wp, bp, wv, bv)
        grads = torch.autograd.grad(loss, params)

    # Simultaneous SGD updates
    with torch.no_grad():
        updated = tuple(
            (param - learning_rate * grad).detach()
            for param, grad in zip(params, grads)
        )

    return (loss.detach(), *updated)
