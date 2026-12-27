import torch
import triton
import triton.language as tl


@triton.jit
def vectorized_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Write code here
    pass


def solve(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch one program per tile of contiguous elements.
    """
    n = x.numel()
    BLOCK_SIZE = 4096
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    vectorized_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    import torch
import triton
import triton.language as tl

@triton.jit
def vectorized_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0) * BLOCK_SIZE
    r = tl.arange(0, BLOCK_SIZE // 4)
    c = tl.arange(0, 4)
    i = b + 4 * r[:, None] + c[None, :]

    if b + BLOCK_SIZE <= n:
        x = tl.load(x_ptr + i)
        y = tl.load(y_ptr + i)
        tl.store(out_ptr + i, x + y)
    else:
        m = i < n
        x = tl.load(x_ptr + i, mask=m, other=0.0)
        y = tl.load(y_ptr + i, mask=m, other=0.0)
        tl.store(out_ptr + i, x + y, mask=m)

def solve(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    n = x.numel()
    BLOCK_SIZE = 4096
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    vectorized_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)