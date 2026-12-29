def local_vjp(operation: str, inputs: list, output: float, upstream_gradient: float) -> list:
    """
    Returns a list of float gradient contributions in input order.
    """
    pass
import math


def local_vjp(
    operation: str, inputs: list, output: float, upstream_gradient: float
) -> list:
  """Returns a list of float gradient contributions in input order."""
  if operation == "add":  # f(x, y) = x + y
    return [float(upstream_gradient), float(upstream_gradient)]

  elif operation == "sub":  # f(x, y) = x - y
    return [float(upstream_gradient), float(-upstream_gradient)]

  elif operation == "mul":  # f(x, y) = x * y
    x, y = inputs
    return [float(upstream_gradient * y), float(upstream_gradient * x)]

  elif operation == "div":  # f(x, y) = x / y
    x, y = inputs
    return [
        float(upstream_gradient / y),
        float(upstream_gradient * (-x / (y**2))),
    ]

  elif operation == "pow":  # f(x, y) = x ** y (or x ** c)
    x, y = inputs
    dx = upstream_gradient * y * (x ** (y - 1))
    dy = upstream_gradient * output * math.log(x) if x > 0 else 0.0
    return [float(dx), float(dy)]

  elif operation == "neg":  # f(x) = -x
    return [float(-upstream_gradient)]

  elif operation == "relu":  # f(x) = max(0, x)
    (x,) = inputs
    return [float(upstream_gradient if x > 0 else 0.0)]

  elif operation == "tanh":  # f(x) = tanh(x), d/dx = 1 - tanh^2(x)
    return [float(upstream_gradient * (1.0 - output**2))]

  elif operation == "exp":  # f(x) = exp(x), d/dx = exp(x)
    return [float(upstream_gradient * output)]

  elif operation == "log":  # f(x) = ln(x), d/dx = 1 / x
    (x,) = inputs
    return [float(upstream_gradient / x)]

  else:
    raise ValueError(f"Unsupported operation: {operation}")
