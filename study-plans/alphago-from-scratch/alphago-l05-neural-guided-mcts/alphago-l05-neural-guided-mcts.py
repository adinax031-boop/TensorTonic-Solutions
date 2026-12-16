import numpy as np

def neural_guided_mcts(
    root_state: str,
    transitions: dict,
    legal_actions: dict,
    players: dict,
    policy_logits: dict,
    value_predictions: dict,
    terminal_values: dict,
    simulations: int,
    cpuct: float,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns root visit counts, mean values, and policy arrays in legal-action order.
    """
    pass
import numpy as np


def _softmax_f64(logits: list | np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def neural_guided_mcts(
    root_state: str,
    transitions: dict,
    legal_actions: dict,
    players: dict,
    policy_logits: dict,
    value_predictions: dict,
    terminal_values: dict,
    simulations: int,
    cpuct: float,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns root visit counts, mean values, and policy arrays in legal-action order.
    """
    cpuct = float(cpuct)
    temperature = float(temperature)

    # Per-node edge statistics keyed by state name:
    # visits: int64 array (A,), total_value: float64 array (A,), priors: float64 array (A,)
    visits: dict[str, np.ndarray] = {}
    total_value: dict[str, np.ndarray] = {}
    priors: dict[str, np.ndarray] = {}

    def expand_node(state: str) -> None:
        actions = legal_actions[state]
        n_actions = len(actions)
        visits[state] = np.zeros(n_actions, dtype=np.int64)
        total_value[state] = np.zeros(n_actions, dtype=np.float64)
        priors[state] = _softmax_f64(policy_logits[state])

    def get_child(state: str, action: int) -> str:
        state_trans = transitions[state]
        if action in state_trans:
            return state_trans[action]
        return state_trans[str(action)]

    # Root starts expanded
    expand_node(root_state)

    for _ in range(simulations):
        curr = root_state
        path: list[tuple[str, int, str]] = []

        # 1. Select down expanded nonterminal states until hitting a terminal or unexpanded node
        while curr not in terminal_values and curr in visits:
            actions = legal_actions[curr]
            n_v = visits[curr]
            t_v = total_value[curr]
            p_v = priors[curr]

            q_vals = np.where(n_v > 0, t_v / np.maximum(n_v, 1), 0.0)
            total_n = float(np.sum(n_v))
            u_vals = cpuct * p_v * (np.sqrt(total_n) / (1.0 + n_v))
            scores = q_vals + u_vals

            # Exact ties choose the lowest action (legal_actions is strictly increasing)
            best_idx = int(np.argmax(scores))
            chosen_action = actions[best_idx]
            next_state = get_child(curr, chosen_action)

            path.append((curr, best_idx, next_state))
            curr = next_state

        # 2. Evaluate leaf (from curr's own current-player perspective)
        if curr in terminal_values:
            leaf_val_curr_player = float(terminal_values[curr])
        else:
            leaf_val_curr_player = float(value_predictions[curr])
            expand_node(curr)

        # 3. Sign-correct backup along traversed edges
        # Each edge (parent_state, action_idx, child_state) stores Q from parent_state's player.
        # Leaf value is from `curr`'s player. Since players alternate across every edge,
        # if players[parent_state] == players[curr], the sign is +1; otherwise -1.
        curr_player = players[curr]
        for parent_state, action_idx, _ in reversed(path):
            parent_player = players[parent_state]
            sign = 1.0 if parent_player == curr_player else -1.0
            visits[parent_state][action_idx] += 1
            total_value[parent_state][action_idx] += sign * leaf_val_curr_player

    root_visits = visits[root_state].copy()
    root_total = total_value[root_state].copy()
    root_q = np.where(root_visits > 0, root_total / np.maximum(root_visits, 1), 0.0).astype(np.float64)

    # 4. Compute root policy
    if temperature == 0.0:
        policy = np.zeros_like(root_q, dtype=np.float64)
        # legal_actions[root_state] is strictly increasing, so argmax breaks ties by lowest action
        policy[int(np.argmax(root_visits))] = 1.0
    else:
        inv_temp = 1.0 / temperature
        # Work in log-space for numerical stability: N_a^(1/tau) = exp((1/tau) * log(N_a))
        scaled = np.full(root_visits.shape, -np.inf, dtype=np.float64)
        pos = root_visits > 0
        scaled[pos] = inv_temp * np.log(root_visits[pos].astype(np.float64))
        max_scaled = np.max(scaled)
        exps = np.exp(scaled - max_scaled)
        policy = exps / np.sum(exps)

    return root_visits, root_q, policy
    