# Maximum of a vector

A maximum tells us how large the biggest entry is. A temperature sensor might record the same peak twice during the day. Either reading gives the same peak temperature. Finding the time of that peak would require keeping track of an index as well. Here only the value matters.

## Why a group can keep one value

A reduction combines several values into a smaller result. For a maximum, each group can discard every value smaller than its own largest entry. A discarded value already lost to another member of the group, so it cannot be larger than everything in the full vector.

Take the readings $[-8,-6,-11,-4,-9,-5]$. Splitting them into adjacent pairs gives three independent comparisons.

| Positions | Values | Largest value |
| --- | --- | --- |
| 0 and 1 | $-8,-6$ | $-6$ |
| 2 and 3 | $-11,-4$ | $-4$ |
| 4 and 5 | $-9,-5$ | $-5$ |

The first two winners combine to give $-4$. Comparing it with the last winner, $-5$, leaves $-4$. The largest reading is the one closest to zero in this all-negative group, even though $-11$ has the greatest magnitude.

The grouping can change without changing the largest finite value. If we split after position 2 instead, the first half gives $-6$ and the second gives $-4$. The final comparison still returns $-4$. This freedom lets the GPU perform many small comparisons at the same time.

## A tile can have more positions than the input

A tile is a group of elements that one Triton program works on together. The starter chooses the smallest power of two that can cover the input. The tile width describes how many logical positions the program handles. A thread can handle several positions.

| Input length | Tile width | Valid positions | Unused positions |
| --- | --- | --- | --- |
| 1 | 1 | 0 | None |
| 6 | 8 | 0 through 5 | 6 and 7 |
| 8 | 8 | 0 through 7 | None |
| 9 | 16 | 0 through 8 | 9 through 15 |

For the six readings above, the input ends at position 5. Reading positions 6 and 7 would access memory outside the input. A mask tells the program which positions may read a value. The remaining positions still participate in the tile's comparisons, so the values they contribute matter.

Zero works as padding for addition because adding zero leaves a sum unchanged. For our six readings, adding two zeros to the set of candidates would change the maximum from $-4$ to $0$. An input containing a positive reading could easily hide this mistake.

A neutral value for maximum has to be less than or equal to every possible input. Negative infinity has this property. For any finite value $v$,

$$
\max(v,-\infty)=v.
$$

Even a pair of two unused positions is safe. Its local maximum is negative infinity, which will lose to any finite reading in the next comparison.

## How much work can overlap?

With eight candidates, a balanced comparison tree can compare four pairs in the first round. The four winners form two pairs in the next round, followed by one final comparison. That makes seven comparisons across three dependent rounds. A serial search also needs seven comparisons, but the next comparison always waits for the current winner.

This tree describes the dependencies between values. It does not predict a cycle count. The compiler can distribute values among threads, combine values held by one thread and arrange exchanges between threads. The amount of communication depends on that distribution.

Unlike a sum, selecting a maximum of ordinary finite float32 values does not accumulate rounding error with each comparison. The surviving value was already present in the input. If two readings tie, keeping either one gives the same numerical result.

## Why one program can write the answer

The entire comparison ends inside one program, which owns the only output position. The previous contents of that position could be anything. Combining the answer with a value already stored there could let an old, larger number win. A direct write gives the output its intended value regardless of what was in memory before.

The same reasoning helps when working with a matrix of independent rows. Each row can have its own maximum and its own destination. In softmax, subtracting the row maximum makes the largest shifted score zero. Its exponential is one, and every smaller score has an exponential at most one. That makes the intermediate values easier to represent.

## What changes as the vector grows?

The upper bound of 65,536 elements belongs to this exercise. At four bytes per float32 value, an input of that length occupies 256 KiB. That is the size of the input data. It says nothing by itself about how many registers the compiled program will use or how many values a GPU can reduce.

One program keeps the final write simple, but a single vector then offers only one program's worth of work to schedule. Even within this exercise's size range, a different design could divide a vector among several programs. Each program could write a local maximum to a separate position, and a later reduction could compare those results.

That design gives the GPU more independent work at the cost of writing and reading intermediate results and launching another kernel. A single program could also visit several smaller tiles in sequence, keeping a running maximum. Which design runs fastest depends on the input, the GPU and the costs of coordination.

## Checking the result

* A single reading should survive unchanged, including when it is negative.
* An all-negative vector with an unused tile position exposes padding that can win a comparison.
* Moving the largest reading to the final valid position checks whether the last element still participates.
* Repeating the largest value should leave the answer unchanged.