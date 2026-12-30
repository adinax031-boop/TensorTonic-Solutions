import numpy as np

def mc_policy_evaluation(episodes: list, gamma: float, n_states: int) -> np.ndarray:
    """
    Returns the state values as a NumPy array.
    """
    # Write code here
    pass
    import numpy as np

def mc_policy_evaluation(episodes: list, gamma: float, n_states: int) -> np.ndarray:
    """
    Returns the state values as a NumPy array.
    """
    V = np.zeros(n_states, dtype=float)
    returns_sum = np.zeros(n_states, dtype=float)
    returns_count = np.zeros(n_states, dtype=int)

    for episode in episodes:
        # Extract states and rewards (handles both (s, a, r) and (s, r) formats)
        states = [step[0] for step in episode]
        rewards = [step[-1] for step in episode]
        
        G = 0.0
        # Iterate backward from the last time step to t = 0
        for t in range(len(episode) - 1, -1, -1):
            G = gamma * G + rewards[t]
            state = states[t]
            
            # First-visit check: ensure this state did not appear earlier in the episode
            if state not in states[:t]:
                returns_sum[state] += G
                returns_count[state] += 1
                V[state] = returns_sum[state] / returns_count[state]

    return V
