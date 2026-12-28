import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as Q.
    """
    # Write code here
    pass
    import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as Q.
    """
    # Convert the input list to a float NumPy array (creates a copy)
    q_table = np.array(Q, dtype=float)
    
    # Calculate the Temporal Difference (TD) target
    td_target = r + gamma * np.max(q_table[s_next])
    
    # Update the Q-value for state s and action a
    q_table[s, a] = q_table[s, a] + alpha * (td_target - q_table[s, a])
    
    return q_table
