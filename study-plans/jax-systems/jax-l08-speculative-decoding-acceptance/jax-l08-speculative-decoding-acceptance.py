import jax
import jax.numpy as jnp

def speculative_accept(draft_tokens: jax.Array, draft_probs: jax.Array, target_probs: jax.Array, accept_uniforms: jax.Array, sample_uniforms: jax.Array) -> dict:
    """
    Returns a dict with num_accepted, an int32 array of shape (B,), and tokens, an int32 array of shape (B, G + 1).
    """
    pass
import jax
import jax.numpy as jnp


def speculative_accept(
    draft_tokens: jax.Array,
    draft_probs: jax.Array,
    target_probs: jax.Array,
    accept_uniforms: jax.Array,
    sample_uniforms: jax.Array,
) -> dict:
    """
    Returns a dict with num_accepted, an int32 array of shape (B,), and
    tokens, an int32 array of shape (B, G + 1).
    """
    B, G = draft_tokens.shape

    # Gather draft and target probabilities for each drafted token: shape (B, G)
    draft_token_draft_probs = jnp.take_along_axis(
        draft_probs, draft_tokens[..., None], axis=-1
    )[..., 0]
    draft_token_target_probs = jnp.take_along_axis(
        target_probs[:, :G, :], draft_tokens[..., None], axis=-1
    )[..., 0]

    # Acceptance test: u_i < p_i(x_i) / q_i(x_i)
    safe_draft_probs = jnp.where(
        draft_token_draft_probs > 0.0, draft_token_draft_probs, 1.0
    )
    ratios = draft_token_target_probs / safe_draft_probs
    accepted_mask = accept_uniforms < ratios  # shape (B, G)

    # Keep only consecutive accepted tokens from index 0
    valid_mask = jnp.cumprod(accepted_mask.astype(jnp.int32), axis=-1)
    num_accepted = jnp.sum(valid_mask, axis=-1).astype(jnp.int32)  # shape (B,)

    # Target and draft distributions at position n = num_accepted (0..G)
    batch_indices = jnp.arange(B)
    res_target_probs = target_probs[batch_indices, num_accepted]  # shape (B, V)

    padded_draft_probs = jnp.pad(draft_probs, ((0, 0), (0, 1), (0, 0)))
    res_draft_probs = padded_draft_probs[batch_indices, num_accepted]  # shape (B, V)

    # Residual distribution for n < G; equals target_probs[:, G, :] when n == G
    diff = jnp.maximum(0.0, res_target_probs - res_draft_probs)
    res_probs = diff / jnp.sum(diff, axis=-1, keepdims=True)

    # Smallest vocabulary index v where cumulative probability > sample_uniforms[b]
    cdf = jnp.cumsum(res_probs, axis=-1)
    bonus_tokens = jnp.argmax(cdf > sample_uniforms[:, None], axis=-1).astype(
        jnp.int32
    )

    # Assemble output of shape (B, G + 1): accepted draft tokens, bonus token, then -1
    padded_draft_tokens = jnp.pad(draft_tokens, ((0, 0), (0, 1)), constant_values=-1)
    positions = jnp.arange(G + 1)[None, :]
    n_col = num_accepted[:, None]

    tokens = jnp.where(
        positions < n_col,
        padded_draft_tokens,
        jnp.where(positions == n_col, bonus_tokens[:, None], -1),
    ).astype(jnp.int32)

    return {
        "num_accepted": num_accepted,
        "tokens": tokens,
    }
    