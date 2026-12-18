import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    # Write code here
    pass
    import numpy as np


def expected_value_discrete(x: list, p: list) -> float:
  """
    Returns the expected value as a Python float.
    """
  x_arr = np.asarray(x, dtype=float)
  p_arr = np.asarray(p, dtype=float)

  if not np.isclose(np.sum(p_arr), 1.0):
    raise ValueError("Probabilities must sum to 1.")

  return float(np.dot(x_arr, p_arr))
