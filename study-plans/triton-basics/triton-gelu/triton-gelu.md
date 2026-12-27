# GELU

GELU is an activation used in the feedforward layers of many Transformers. It scales each input by a smooth weight between zero and one. Each output depends on a single input, so a GPU can process different positions independently.

## How much of the input gets through

For a scalar $x$, the weight is the probability that a standard normal random variable is less than or equal to $x$. This probability is often written as $\Phi(x)$. The activation returns $x\Phi(x)$.

For a vector of length $N$, the same rule applies at each position $i$. The error function expresses the normal probability in a form that can be evaluated directly.

$$
\texttt{out}[i] = \tfrac{1}{2} \, x[i] \, \Big(1 + \mathrm{erf}\!\left(\tfrac{x[i]}{\sqrt{2}}\right)\Big)
$$

The factor outside the parentheses contains the original input. Only the argument inside the error function is divided by $\sqrt{2}$. Applying the scale to both would make even large positive outputs too small.

| Input | Weight | GELU | ReLU |
|---|---|---|---|
| $-1$ | 0.1587 | $-0.1587$ | 0 |
| 0 | 0.5000 | 0 | 0 |
| 1 | 0.8413 | 0.8413 | 1 |
| 2 | 0.9772 | 1.9545 | 2 |

A negative input such as $-1$ keeps a small fraction of its magnitude. Farther into the negative tail, the weight approaches zero. Large positive values have weights close to one and pass through almost unchanged.

## Exact and approximate GELU

Two models can both describe their activation as GELU while using different mathematical formulas. One evaluates the normal probability through the error function. Another estimates it with a hyperbolic tangent. Matching a model requires checking which form it uses.

At $x=1$, the two results round to $0.841345$ and $0.841192$. Their difference is about $0.000153$. For this input the allowed error is about $0.000108$, so that difference matters. A check at zero alone would miss it because both formulas return zero there.

Here **exact** specifies the formula. Floating-point arithmetic still rounds intermediate values. Keep full precision during the calculation and round only when displaying a result.

## How programs share the vector

A tile is the contiguous part of a vector assigned to a program. For a tile size $B$, a vector of length $N$ takes $\lceil N/B\rceil$ programs. The final tile may contain fewer than $B$ valid positions.

For ten values and a tile size of four, the first two programs each own four values. The third covers positions 8 through 11, of which only 8 and 9 exist. Its two valid outputs follow the same rule as every other output.

A bounds check protects both the read and the write. An inactive position cannot influence a valid neighbor because the operation never sums or compares values across positions. The program still needs to prevent an invalid memory access.

## What happens while a load is pending

A Triton program describes work on a tile. On an NVIDIA GPU, threads execute in groups called warps. One program can use several warps, and a thread can be responsible for several elements. A tile of 1,024 values therefore does not imply 1,024 threads.

A warp that has issued a load may have to wait before using its result. During that wait, the GPU scheduler can issue instructions from another resident warp whose operands are ready. That warp may belong to the same program or to another program on the same streaming multiprocessor.

For example, one warp can be waiting for input values while another evaluates the error function on values it already has. Each program still owns just its original tile. There is no loop fetching a future program’s tile in this exercise.

Having several ready warps helps hide memory latency. The number that can be resident together depends on the compiled kernel’s resource use and the GPU. Larger tiles may give each thread more independent work, but keeping more values live can also use more registers.

## Memory traffic and arithmetic

A float32 input occupies four bytes. Reading one value and writing one result accounts for eight bytes of useful data per element. Contiguous positions help the GPU combine adjacent accesses. Actual traffic to device memory depends on alignment, caching and the compiled access pattern.

ReLU moves the same amount of useful data. GELU also evaluates a special function, and that evaluation may require several instructions. Counting the function as a single arithmetic operation gives a poor estimate of runtime. A measurement on the target device is needed to tell whether math or memory traffic dominates.

Keeping intermediate values local avoids writing a separate vector of weights and reading it back. In a larger model, applying GELU while a preceding operation still holds its output can also save a trip through memory.

## A quick numerical check

The symmetry of the normal distribution gives $\Phi(-x)=1-\Phi(x)$. It follows that $\mathrm{GELU}(x)-\mathrm{GELU}(-x)=x$. For the two rows at $1$ and $-1$ in the table, the difference is $0.8413-(-0.1587)=1$.

This check catches several sign and scaling errors. It cannot distinguish every approximation, so compare a few individual values as well.

## Common mistakes to avoid

- **Clipping negative inputs.** Small negative values are part of the activation.
- **Rounding the weight early.** A rounded probability introduces an error that grows when multiplied by the input.
- **Checking only full tiles.** A vector one element longer than a tile exercises both a valid final value and inactive positions.