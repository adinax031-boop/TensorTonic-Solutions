import torch

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    pass
import math
import torch
import torch.nn.functional as F

def kv_cache_decode_step(
    query: torch.Tensor,
    new_key: torch.Tensor,
    new_value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_query_heads: int,
    num_kv_heads: int,
) -> dict:
    # 1. Append new_key and new_value along the sequence dimension (dim=2)
    # key_cache, value_cache: (B, H_kv, S, D)
    # new_key, new_value:     (B, H_kv, D) -> unsqueeze to (B, H_kv, 1, D)
    new_key_cache = torch.cat([key_cache, new_key.unsqueeze(2)], dim=2)
    new_value_cache = torch.cat([value_cache, new_value.unsqueeze(2)], dim=2)

    B, _, total_seq_len, D = new_key_cache.shape
    group_size = num_query_heads // num_kv_heads

    # 2. Expand/repeat KV heads to match query heads for Grouped-Query Attention (GQA)
    # Each KV head serves a contiguous group of `group_size` query heads
    k = new_key_cache.repeat_interleave(group_size, dim=1)  # (B, H_q, S + 1, D)
    v = new_value_cache.repeat_interleave(group_size, dim=1)  # (B, H_q, S + 1, D)

    # 3. Compute scaled dot-product attention for the single decode query token
    q = query.unsqueeze(2)  # (B, H_q, 1, D)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)  # (B, H_q, 1, S + 1)

    # Compute softmax in float32 for numerical stability, then cast back to input dtype
    attn_weights = F.softmax(scores.float(), dim=-1).to(query.dtype)

    # Multiply attention weights by values and remove the length-1 query dimension
    output = torch.matmul(attn_weights, v).squeeze(2)  # (B, H_q, D)

    return {
        "output": output,
        "new_key_cache": new_key_cache,
        "new_value_cache": new_value_cache,
    }
    