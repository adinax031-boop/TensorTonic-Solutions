import math

def xavier_initialization(W: list, fan_in: int, fan_out: int) -> list:
    """
    Returns the weights mapped to the Xavier uniform range.
    """
    # Write code here
    pass
    import math


def xavier_initialization(W: list, fan_in: int, fan_out: int) -> list:
    """
    Returns the weights mapped to the Xavier uniform range.
    """
    limit = math.sqrt(6.0 / (fan_in + fan_out))

    def map_value(val):
        if isinstance(val, list):
            return [map_value(item) for item in val]
        # Assumes val is in [0, 1]; use val * limit if already in [-1, 1]
        return (val * 2.0 - 1.0) * limit

    return [map_value(w) for w in W]
    