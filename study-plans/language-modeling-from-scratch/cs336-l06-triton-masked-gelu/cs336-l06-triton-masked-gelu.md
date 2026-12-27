# Masked Triton GELU Kernel

A feed-forward layer produces one activation for every token and hidden feature. GELU changes how strongly each activation passes through to the next layer. Its result at one position depends only on the number at that position, so thousands of positions can be processed independently.

## A smooth gate

ReLU discards every negative input. GELU allows a small negative contribution near zero and gradually gives positive inputs more weight. In exact GELU, the weight is the probability that a standard normal random variable is less than or equal to the input.

This exercise uses a smooth approximation based on the hyperbolic tangent. It closely follows that probability, but the exact and approximate functions can differ in their last few digits.

| Input | Approximate weight | Output |
| --- | --- | --- |
| −0.5 | 0.3086 | −0.1543 |
| 0 | 0.5 | 0 |
| 0.5 | 0.6914 | 0.3457 |

At zero the gate is half open, but the value being weighted is zero. At −0.5 the gate is still positive, so the output remains negative. A result that drops all negative entries to zero would change what the model computes.

## Grouping independent values

A contiguous tensor stores consecutive elements next to one another. Since the activation uses no neighboring values, where one row ends and another begins has no effect on the arithmetic. The same operation applies to a vector and to a matrix viewed as a single sequence.

A Triton program handles a group of positions together. Different program instances receive different groups. The size of a group describes the amount of work assigned to a program. It does not say how many physical threads the compiler will use.

## The final group

Consider 19 values divided into groups of eight. Numbering starts at zero.

| Group | Candidate positions | Positions in the tensor |
| --- | --- | --- |
| First | 0 through 7 | All eight |
| Second | 8 through 15 | All eight |
| Third | 16 through 23 | Only 16, 17 and 18 |

The final five positions have no storage in the tensor. A mask records which candidate positions are valid. It protects two separate operations. An invalid read could fetch an unrelated value, and an invalid write could overwrite memory belonging to another tensor. Discarding a result after an invalid read is already too late.

Because the values are independent, a temporary value in an inactive position cannot change a valid neighbor. A reduction such as a row sum would require more care because it combines positions.

## Arithmetic and storage

The approximation includes a cubic term. Intermediate rounding can affect the argument of the hyperbolic tangent before the output is stored. Float32 arithmetic gives that calculation more precision even when the surrounding layer stores its activations in a narrower format.

Useful boundary cases include a single element, a group that fits exactly and a group with one extra element. The same input value should produce the same activation at the beginning and end of the tensor.