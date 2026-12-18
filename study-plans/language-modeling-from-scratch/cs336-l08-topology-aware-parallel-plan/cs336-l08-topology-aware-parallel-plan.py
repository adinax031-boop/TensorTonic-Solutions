def topology_aware_parallel_plan(
    num_gpus: int, gpus_per_node: int, model_state_bytes: int,
    activation_bytes_per_sample: int, global_batch_size: int,
    sequence_length: int, memory_per_gpu: int, min_context_parallel: int,
) -> dict | None:
    """
    Returns the best feasible plan dict, or None if no plan fits.
    """
    pass

def topology_aware_parallel_plan(
    num_gpus: int, gpus_per_node: int, model_state_bytes: int,
    activation_bytes_per_sample: int, global_batch_size: int,
    sequence_length: int, memory_per_gpu: int, min_context_parallel: int,
) -> dict | None:

    best_score = None
    best_plan = None

    G = num_gpus
    B = global_batch_size
    S = model_state_bytes
    A = activation_bytes_per_sample

    for d in range(1, G + 1):
        if G % d != 0 or B % d != 0:
            continue

        for t in range(1, G // d + 1):
            if G % (d * t) != 0:
                continue

            for c in range(min_context_parallel, G // (d * t) + 1):
                if sequence_length % c != 0:
                    continue

                if t * c > gpus_per_node:
                    continue

                if G % (d * t * c) != 0:
                    continue

                p = G // (d * t * c)

                ms = (S + t * p - 1) // (t * p)

                activation = A * (B // d)
                ma = (activation + t * c - 1) // (t * c)

                memory = ms + ma

                if memory > memory_per_gpu:
                    continue

                inter = (
                    2 * ms * (d - 1) / d
                    + ma * (p - 1) / p
                )

                intra = 2 * ma * (
                    (t - 1) / t + (c - 1) / c
                )

                score = (inter, intra, p, -d, t, c)

                if best_score is None or score < best_score:
                    best_score = score

                    best_plan = {
                        "data_parallel": d,
                        "tensor_parallel": t,
                        "pipeline_parallel": p,
                        "context_parallel": c,
                        "estimated_memory_bytes": memory,
                        "inter_node_bytes": float(inter),
                        "intra_node_bytes": float(intra)
                    }

    return best_plan
    