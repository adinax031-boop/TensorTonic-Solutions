import torch

def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    
    # Clone parameters so the caller's original tensors remain untouched
    W_list = [w.clone() for w in weights]
    b_list = [b.clone() for b in biases]
    
    dtype = inputs.dtype
    device = inputs.device
    batch_size = inputs.shape[0]
    num_layers = len(W_list)
    
    def forward(X: torch.Tensor, y: torch.Tensor):
        if batch_size == 0:
            preds = torch.empty((0,), dtype=dtype, device=device)
            loss = torch.zeros((), dtype=dtype, device=device)
            return preds, loss, [X]
        
        activations = [X]
        H = X
        # Forward pass: H_l = tanh(H_{l-1} @ W_l^T + b_l)
        for W, b in zip(W_list, b_list):
            H = torch.tanh(H @ W.transpose(0, 1) + b)
            activations.append(H)
            
        preds = H.squeeze(-1)
        loss = torch.sum((preds - y) ** 2)
        return preds, loss, activations

    loss_history = []
    
    for _ in range(steps):
        preds, loss, activations = forward(inputs, targets)
        # Must append a 0-D tensor preserving dtype and device
        loss_history.append(loss)
        
        if batch_size == 0:
            continue
            
        # --- Manual Backpropagation ---
        # Derivative of L = sum((p_i - y_i)^2) with respect to final predictions p:
        # dL/dp = 2 * (p - y), reshaped to (B, 1)
        dH = (2.0 * (preds - targets)).unsqueeze(-1)
        
        grad_W = [None] * num_layers
        grad_b = [None] * num_layers
        
        for l in range(num_layers - 1, -1, -1):
            H_prev = activations[l]      # Shape: (B, in_features)
            H_curr = activations[l + 1]  # Shape: (B, out_features)
            
            # Pre-activation gradient: dL/dZ_l = dL/dH_l * (1 - tanh^2(Z_l))
            dZ = dH * (1.0 - H_curr ** 2)
            
            # Parameter gradients:
            # Z_l = H_{l-1} @ W_l^T + b_l
            grad_W[l] = dZ.transpose(0, 1) @ H_prev
            grad_b[l] = torch.sum(dZ, dim=0)
            
            # Propagate gradient to previous layer's activation: dL/dH_{l-1}
            if l > 0:
                dH = dZ @ W_list[l]
                
        # Simultaneous gradient descent update: theta_{t+1} = theta_t - eta * grad
        for l in range(num_layers):
            W_list[l] = W_list[l] - learning_rate * grad_W[l]
            b_list[l] = b_list[l] - learning_rate * grad_b[l]

    # Final evaluation after all updates
    final_preds, final_loss, _ = forward(inputs, targets)
    
    return final_preds, final_loss, W_list, b_list, loss_history
    