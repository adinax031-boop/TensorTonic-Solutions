# Split-K Matmul

A tiled matrix multiplication normally assigns each output tile to one program. When the output is small but each dot product is long, a few programs can have most of the work. Split-K lets several programs share each dot product by giving them different parts of the reduction dimension.

## What can be split

Let $A$ have shape $M\times K$ and $B$ have shape $K\times N$. Each entry of the product $C$ comes from a row of $A$ and a column of $B$.

$$
C[i, j] = \sum_{k=0}^{K-1} A[i, k] \cdot B[k, j]
$$

The row $i$ and column $j$ identify where the result belongs. The index $k$ identifies which pair of input values contributes to it. Splitting the row or column dimension creates different output positions. Splitting $K$ creates several contributions to the **same** output position.

For a dot product with terms $3,5,2,7$, the total is 17. One program could sum all four terms. Alternatively, two programs could produce 8 and 9, or four could contribute one term each. The result stays the same provided every term appears exactly once and all the contributions are added.

## Reading the starter grid

The starter uses output tiles of 64 rows by 64 columns and four splits per tile. It launches a flat list of program IDs. Each ID encodes two pieces of information, the output tile and the slice within that tile.

For $M=128$ and $N=128$, there are two tiles along each output dimension. The four output tiles generate sixteen programs.

| Program IDs | Tile row | Tile column | Work shared by the group |
|---|---|---|---|
| 0 through 3 | 0 | 0 | Upper left tile |
| 4 through 7 | 0 | 1 | Upper right tile |
| 8 through 11 | 1 | 0 | Lower left tile |
| 12 through 15 | 1 | 1 | Lower right tile |

Within each group the four IDs correspond to four different reduction slices. The split is a logical dimension of the work. The starter already includes it in the length of its one-dimensional grid.

Four times as many programs gives the scheduler more work to distribute. It does not establish a particular occupancy. Occupancy describes the fraction of a streaming multiprocessor’s maximum resident warps that are active. Register use, shared memory and the number of warps per program all affect that fraction.

## Slice width and tile width

A **slice** is the complete range of reduction indices assigned to one program. A **reduction tile** is the group of indices processed in one step of that program’s loop. The starter uses a reduction tile width of 32. A slice may need several steps, a single partial step or no steps at all.

One way to distribute $K$ indices among four programs is to round $K/4$ up to a whole number and give each program up to that many consecutive indices. Stop at $K$ if the last slice would extend beyond the input.

| Reduction length | Slice 0 | Slice 1 | Slice 2 | Slice 3 |
|---|---|---|---|---|
| 2 | 0 | 1 | Empty | Empty |
| 10 | 0 to 2 | 3 to 5 | 6 to 8 | 9 |
| 32 | 0 to 7 | 8 to 15 | 16 to 23 | 24 to 31 |
| 130 | 0 to 32 | 33 to 65 | 66 to 98 | 99 to 129 |

At $K=32$, every program has eight useful terms, even though the entire reduction would fit into one tile in an unsplit kernel. Counting full reduction tiles would suggest only one split here and zero splits for $K=10$. Both conclusions miss the ability to process a partial tile.

At $K=130$, the first program has 33 terms. It needs one full step of 32 and a second step with only index 32 active. The next program starts at 33. For the last program, 31 terms fit in a single partial step.

## A valid address can still belong to another slice

For $K=10$, the first program owns indices 0, 1 and 2. Index 3 is a valid address in both matrices, but it belongs to the second program. Checking only the global matrix boundary would let the first program include a term that the second program will count again.

The two input tiles must agree on which reduction positions are active. Extra positions contribute zero to the dot product. The output has its own independent boundary checks because its last row or column tile may be incomplete.

A useful diagnostic is a product in which only the last pair of values is nonzero. A missing last slice gives zero. Overlapping slices can produce a multiple of the correct answer. This distinguishes a partitioning error from a small floating-point difference.

## How partial tiles become one answer

The starter clears the output before launching the grid. Each program accumulates its own partial tile locally. An atomic addition then combines each valid entry with the value already at its destination.

A plain store would replace an earlier contribution. Even reading the current value, adding a partial and writing it back can lose work if two programs read the same old value. An atomic update protects that read and addition at a single address.

For the first example in the problem, the first row of $A$ is $[1,2]$ and the first column of $B$ is $[5,7]$. Four splits give contributions of $5$, $14$, $0$ and $0$. The final value at $C[0,0]$ is 19 regardless of which program arrives first.

With float32 inputs, changing the order of additions can change the last few digits. The comparison allows small rounding differences. A missing contribution changes the sum itself.

## When more splits help

A full output tile has 4,096 entries. Four programs updating every entry can issue 16,384 atomic additions for that tile. The work for different addresses can overlap, but the contributions to any one address must be combined safely.

The arithmetic for an $M\times N$ output still requires about $2MNK$ floating-point operations, counting a multiply and an addition per term. Splitting introduces more output traffic and may leave many lanes unused in short slices. The extra parallel work has to compensate for those costs.

For a long reduction and very few output tiles, splitting can expose useful work that would otherwise run sequentially. If there are already many independent output tiles, the extra atomic updates may cost more than they save. Compare timings for the same shapes, precision and GPU when tuning. This exercise fixes the split count so that the focus stays on partitioning and combining correctly.

## Common mistakes to avoid

- **Treating every program ID as a new tile.** Four programs in each group must target the same output coordinates.
- **Masking only at the end of the matrix.** A slice can end long before the matrix does.
- **Dropping the remainder.** A reduction length that is not a multiple of four still needs its last terms.
- **Clearing the output inside the kernel.** A late program could erase contributions already written by another program.