import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    # Write code here
    pass
    import math


def gaussian_kernel(size: int, sigma: float) -> list:
  """
    Returns a square two-dimensional list.
    """
  kernel = []
  center = size // 2
  total_sum = 0.0

  # Calculate raw Gaussian values
  for i in range(size):
    row = []
    for j in range(size):
      x = i - center
      y = j - center
      value = (1 / (2 * math.pi * (sigma**2))) * math.exp(
          -(x**2 + y**2) / (2 * (sigma**2))
      )
      row.append(value)
      total_sum += value
    kernel.append(row)

  # Normalize the kernel so all elements sum to 1
  for i in range(size):
    for j in range(size):
      kernel[i][j] /= total_sum

  return kernel
