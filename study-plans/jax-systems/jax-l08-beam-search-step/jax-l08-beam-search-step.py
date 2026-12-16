import jax
import jax.numpy as jnp
from jax import lax

def beam_search_step(beam_scores: jax.Array, log_probs: jax.Array, histories: jax.Array, cache: dict) -> dict:
    """
    Returns a dict with scores (B, K) float32, tokens and parents (B, K) int32, histories (B, K, L + 1) int32, and cache reordered by parent.
    """
    pass
import jax
import jax.numpy as jnp
from jax import lax


def beam_search_step(
    beam_scores: jax.Array,
    log_probs: jax.Array,
    histories: jax.Array,
    cache: dict,
) -> dict:
    """
    Returns a dict with scores (B, K) float32, tokens and parents (B, K) int32,
    histories (B, K, L + 1) int32, and cache reordered by parent.
    """
    B, K, V = log_probs.shape

    # Candidate scores for extending each beam (b, k) with token v: shape (B, K, V)
    candidate_scores = beam_scores[:, :, None] + log_probs
    flat_scores = candidate_scores.reshape(B, K * V)

    # Top K candidates per batch row, sorted descending: shape (B, K)
    top_scores, top_indices = lax.top_k(flat_scores, K)

    parents = (top_indices // V).astype(jnp.int32)
    tokens = (top_indices % V).astype(jnp.int32)
    scores = top_scores.astype(jnp.float32)

    batch_idx = jnp.arange(B)[:, None]

    # Gather parent histories of shape (B, K, L) and append new tokens -> (B, K, L + 1)
    parent_histories = histories[batch_idx, parents]
    new_histories = jnp.concatenate(
        [parent_histories, tokens[:, :, None]], axis=-1
    ).astype(jnp.int32)

    # Reorder every array in cache along axis 1 using the selected parent beam indices
    new_cache = {
        key: arr[batch_idx, parents]
        for key, arr in cache.items()
    }

    return {
        "scores": scores,
        "tokens": tokens,
        "parents": parents,
        "histories": new_histories,
        "cache": new_cache,
    }
    