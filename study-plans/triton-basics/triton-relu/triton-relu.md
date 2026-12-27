# ReLU

A neuron can produce a positive or negative score before its activation. The rectified linear unit, usually called ReLU, keeps the positive part of that score. The magnitude of a positive score survives unchanged, while every negative score produces the same output of zero.

## Why the bend at zero matters

A sequence of linear transformations with biases can be combined into a single affine transformation. That means each output would still be a weighted sum of inputs plus a bias. Inserting ReLU between layers changes what the network can express.

For a single feature $t$, take two neurons with scores $t$ and $-t$. Add their activations to form a new feature.

| Feature $t$ | Activation of $t$ | Activation of $-t$ | Sum |
| --- | --- | --- | --- |
| $-4$ | 0 | 4 | 4 |
| $-1$ | 0 | 1 | 1 |
| 0 | 0 | 0 | 0 |
| 3 | 3 | 0 | 3 |

The sum is the absolute value of the feature. Its slope changes from negative to positive at zero, something a single straight line cannot do. Each neuron makes a simple local decision, and the next layer combines the results.

The forward value at zero is unambiguous. The question of how to define a gradient at the bend belongs to the backward pass.

## Which positions belong to one program

An activation can apply to a full vector at once because the output at any index uses only the input at that same index. Changing one score leaves every other activation unchanged. This is what **pointwise** means.

A Triton program works on a group of positions called a tile. A lane here means one logical position within that tile. The same lane number in two different tiles refers to different input elements.

Take ten scores and a tile width of four. The tile width is deliberately small so every position fits in the table.

| Program | Input indices covered | Input scores | Values written |
| --- | --- | --- | --- |
| 0 | 0 through 3 | $-2, 3, 0, -8$ | $0, 3, 0, 0$ |
| 1 | 4 through 7 | $1, -4, 7, 2$ | $1, 0, 7, 2$ |
| 2 | 8 and 9 | $-6, 5$ | $0, 5$ |

Program 1 can finish before program 0. Their output ranges are disjoint, and neither reads a result produced by the other. The same argument works even if the device runs the programs one after another. No particular schedule is required.

## Why two different comparisons matter

In the last tile, only two positions belong to the vector. The input at index 8 is negative. Index 10 has no input at all. Those situations call for different behavior.

| Index | Is the position valid? | Input | Required action |
| --- | --- | --- | --- |
| 8 | Yes | $-6$ | Write zero |
| 9 | Yes | $5$ | Write five |
| 10 | No | None | Skip both memory accesses |
| 11 | No | None | Skip both memory accesses |

**Bounds** determine whether an address belongs to the tensor. A mask for the memory operation prevents an invalid position from reading or writing outside the vector. A later arithmetic operation cannot make an earlier invalid read safe.

**Sign** determines what value belongs at a valid output position. Skipping a write for a negative input leaves whatever value happened to be in that part of the output buffer. An output buffer that started full of zeros can make this mistake hard to notice.

A comparison across the tile can produce different values for neighboring positions without sending them through separate branches. The comparison changes the data each position contributes, while the set of valid addresses stays the same.

## From logical positions to GPU work

The example uses twelve logical positions to process ten scores. That tells us how much of the final tile contains useful data. It does not tell us how many clock cycles the final two positions cost.

The compiler maps tile elements to threads and instructions. One thread can handle several elements, and a group of threads can execute an instruction together. A masked memory operation can exclude some addresses while the group still issues an instruction. The exact mapping depends on the compiled kernel and the device.

The starter uses tiles of 1,024 positions. A vector of length 1,024 fits in one full tile. At length 1,025, a second tile is needed for just one valid element. The amount of useful data grows by one element, while the number of programs doubles. Neither fact alone predicts the change in elapsed time.

## What moves through memory

Each float32 score occupies four bytes. For the ten scores above, the useful input is 40 bytes and the useful output is another 40 bytes. The output still takes 40 bytes when every input is negative because all ten zeros must be written.

For a large vector, this small amount of arithmetic per byte often makes memory throughput important. Consecutive positions in a contiguous vector give the hardware a chance to combine nearby accesses. Alignment, cache behavior and transaction sizes affect how much data moves between the GPU and its memory.

A preceding layer that already has each score available can sometimes apply ReLU before writing its result. In the ten-element example that avoids writing 40 bytes of intermediate scores and reading those 40 bytes back, provided no other operation needs the original scores.

## Common mistakes

* **Taking one maximum for the tile.** The first tile has a largest value of three, but it still needs four separate outputs.
* **Skipping the zeros.** A valid input of zero or less always owns an output position.
* **Ignoring the last tile.** Even a single remaining score can be positive and must reach its destination.
* **Overwriting the input.** Keeping the source intact allows another operation to reuse the original scores.