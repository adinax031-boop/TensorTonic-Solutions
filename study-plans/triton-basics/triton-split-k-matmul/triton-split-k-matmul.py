import torch
import triton
import triton.language as tl


@triton.jit
def split_k_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Write code here
    pass


def solve(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch split_k_matmul_kernel with SPLIT_K K-partitions and atomic_add.
    """
    M, K = A.shape
    K2, N = B.shape
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    SPLIT_K = 4
    out.zero_()
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N) * SPLIT_K,)
    split_k_matmul_kernel[grid](
        A, B, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
    )
    
import torch
import triton
import triton.language as tl


@triton.jit
def split_k_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)

    # Decode the flat program ID
    split_id = pid % SPLIT_K
    tile_id = pid // SPLIT_K

    num_tiles_n = tl.cdiv(N, BLOCK_N)
    pid_m = tile_id // num_tiles_n
    pid_n = tile_id % num_tiles_n

    # Determine the assigned K partition
    k_start = (K * split_id) // SPLIT_K
    k_end = (K * (split_id + 1)) // SPLIT_K

    # Row and column offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Compute this partition's partial matrix product
    for block in range(tl.cdiv(k_end - k_start, BLOCK_K)):
        k = k_start + block * BLOCK_K + offs_k

        a = tl.load(
            a_ptr
            + offs_m[:, None] * stride_am
            + k[None, :] * stride_ak,
            mask=(offs_m[:, None] < M)
            & (k[None, :] < k_end),
            other=0.0,
        )

        b = tl.load(
            b_ptr
            + k[:, None] * stride_bk
            + offs_n[None, :] * stride_bn,
            mask=(k[:, None] < k_end)
            & (offs_n[None, :] < N),
            other=0.0,
        )

        acc = tl.dot(
            a, b, acc,
            input_precision="ieee",
        )

    # Combine partial products atomically
    c_ptrs = (
        c_ptr
        + offs_m[:, None] * stride_cm
        + offs_n[None, :] * stride_cn
    )

    c_mask = (
        (offs_m[:, None] < M)
        & (offs_n[None, :] < N)
    )

    tl.atomic_add(c_ptrs, acc, mask=c_mask)


def solve(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    M, K = A.shape
    K2, N = B.shape

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    SPLIT_K = 4

    out.zero_()

    grid = (
        triton.cdiv(M, BLOCK_M)
        * triton.cdiv(N, BLOCK_N)
        * SPLIT_K,
    )

    split_k_matmul_kernel[grid](
        A, B, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
    )
