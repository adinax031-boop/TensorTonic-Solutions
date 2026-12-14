import math
import torch

def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns the attention tensor with the same shape and dtype as q.
    """
    batch_size, num_q_heads, seq_len, head_dim = q.shape
    num_kv_heads = k.shape[1]
    
    # Calculate how many query heads share each key/value head
    group_size = num_q_heads // num_kv_heads
    
    # Repeat K and V along the head dimension (dim=1) to match Q's heads
    # Using repeat_interleave ensures head order aligns: [kv0, kv0, kv1, kv1, ...]
    if group_size > 1:
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)
        
    # Compute scaled dot-product attention scores: (B, H, T, D) @ (B, H, D, T) -> (B, H, T, T)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    
    # Create an upper-triangular causal mask (True where j > i)
    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool),
        diagonal=1
    )
    
    # Mask future positions with negative infinity before softmax
    scores = scores.masked_fill(causal_mask, float('-inf'))
    
    # Compute attention weights in float32 for numerical stability, then cast back
    attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    
    # Multiply weights by values: (B, H, T, T) @ (B, H, T, D) -> (B, H, T, D)
    output = torch.matmul(attn_weights, v)
    
    return output
    