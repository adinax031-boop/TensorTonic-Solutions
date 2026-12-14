import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import AxisType, PartitionSpec as P

def ring_all_reduce(x: jax.Array) -> jax.Array:
    """
    Returns a float32 array of shape (8, C) split by rows across the 8
    devices, where every row equals the sum of the 8 rows of x.
    """
    mesh = jax.make_mesh((8,), ('i',), axis_types=(AxisType.Explicit,))
    x = jax.device_put(x.astype(jnp.float32), jax.NamedSharding(mesh, P('i')))

    def _ring_fn(local_x):
        # local_x has shape (1, C) on each of the 8 devices
        N = 8
        C = local_x.shape[-1]
        
        # Pad C to be divisible by N=8 so we can split into 8 equal chunks
        pad_len = (-C) % N
        padded = jnp.pad(local_x[0], (0, pad_len))  # shape: (C_padded,)
        chunks = padded.reshape(N, -1)              # shape: (8, chunk_size)
        
        # Ring topology: device d sends to (d + 1) % 8
        perm = [(d, (d + 1) % N) for d in range(N)]
        idx = lax.axis_index('i')

        # 1. Scatter-Reduce phase (N - 1 steps)
        # Each device accumulates the sum for one specific chunk index
        def scatter_step(step, acc_chunks):
            send_idx = (idx - step) % N
            recv_idx = (idx - step - 1) % N
            
            to_send = acc_chunks[send_idx]
            received = lax.ppermute(to_send, axis_name='i', perm=perm)
            
            acc_chunks = acc_chunks.at[recv_idx].add(received)
            return acc_chunks

        chunks = lax.fori_loop(0, N - 1, scatter_step, chunks)

        # 2. All-Gather phase (N - 1 steps)
        # Propagate the fully reduced chunks around the ring to all devices
        def gather_step(step, acc_chunks):
            send_idx = (idx - step + 1) % N
            recv_idx = (idx - step) % N
            
            to_send = acc_chunks[send_idx]
            received = lax.ppermute(to_send, axis_name='i', perm=perm)
            
            acc_chunks = acc_chunks.at[recv_idx].set(received)
            return acc_chunks

        chunks = lax.fori_loop(0, N - 1, gather_step, chunks)

        # Unpad and restore the (1, C) per-device shard shape
        out = chunks.reshape(-1)[:C]
        return out[None, :]

    return jax.shard_map(
        _ring_fn,
        mesh=mesh,
        in_specs=P('i'),
        out_specs=P('i')
    )(x)
    