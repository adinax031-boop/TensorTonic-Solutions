def cache_aware_prefill_routing(request_token_counts, cached_prefix_lengths, worker_ids, worker_capacities):
    """
    Returns: dictionary containing assignments and worker loads
    """
    pass

def cache_aware_prefill_routing(request_token_counts, cached_prefix_lengths, worker_ids, worker_capacities):
    n = len(worker_ids)

    assigned_tokens = [0] * n
    uncached_loads = [0] * n
    assignments = []

    for i, tokens in enumerate(request_token_counts):
        best_worker = -1
        best_score = None

        for w in range(n):
            projected_tokens = assigned_tokens[w] + tokens

            if projected_tokens > worker_capacities[w]:
                continue

            prefix = cached_prefix_lengths[i][w]
            uncached = tokens - prefix

            projected_load = uncached_loads[w] + uncached
            remaining = worker_capacities[w] - projected_tokens

            score = (
                -prefix,
                projected_load,
                -remaining,
                worker_ids[w]
            )

            if best_score is None or score < best_score:
                best_score = score
                best_worker = w

        if best_worker == -1:
            assignments.append(-1)
        else:
            assignments.append(worker_ids[best_worker])

            assigned_tokens[best_worker] += tokens

            uncached_loads[best_worker] += (
                tokens - cached_prefix_lengths[i][best_worker]
            )

    return {
        "assignments": assignments,
        "worker_uncached_loads": uncached_loads
    }
    