# <span style="font-size: 20px;">Vectorized Vector Add</span>

<span style="font-size: 14px;">Vector addition is a parallel map. Each output $z[i]=x[i]+y[i]$ depends only on two inputs at index $i$. The three vectors are contiguous in global memory. A single float32 value occupies four bytes. Four consecutive values occupy 16 bytes. On a suitable address, a thread can read all four with one 128-bit load. The arithmetic still consists of four separate additions. The opportunity comes from how the inputs and outputs are arranged in memory.</span>

---

## <span style="font-size: 16px;">Tiles and groups</span>

<span style="font-size: 14px;">A tile is the part of the vector assigned to one Triton program. A group is a small sequence of neighboring values inside that tile. A program handles many groups. The compiler decides how those groups are distributed among threads.</span>

<span style="font-size: 14px;">For a short example, take ten values and a tile size of eight. Program 0 has two complete groups. Program 1 has just two valid values.</span>

| Program | Group in tile | Candidate indices | Valid indices |
| --- | --- | --- | --- |
| 0 | 0 | 0, 1, 2, 3 | 0, 1, 2, 3 |
| 0 | 1 | 4, 5, 6, 7 | 4, 5, 6, 7 |
| 1 | 0 | 8, 9, 10, 11 | 8, 9 |
| 1 | 1 | 12, 13, 14, 15 | None |

<span style="font-size: 14px;">Each valid position belongs to exactly one group. If the two inputs at positions 8 and 9 are [2, 5] and [7, 3], the last program writes [9, 8]. It has no reason to access position 10, even if the underlying allocation happens to have spare space.</span>

---

## <span style="font-size: 16px;">Why adjacent addresses matter</span>

<span style="font-size: 14px;">A vector load can read a group of consecutive addresses in a single instruction. A 16-byte load needs a starting address divisible by 16. If the first float starts at byte address 128, the next three start at 132, 136 and 140. The next group starts at 144, so it has the same alignment.</span>

<span style="font-size: 14px;">Now take a contiguous slice beginning one float later. Its first byte is at 132. The elements are still adjacent, but the start no longer has 16-byte alignment. The compiler may select narrower loads. Claiming stronger alignment than the input provides can make a kernel incorrect.</span>

<span style="font-size: 14px;">The tile size here is a multiple of four. If a vector starts on a 16-byte boundary, stepping forward by a whole tile preserves that alignment. The compiler can use information about the actual input pointers when it specializes the kernel.</span>

---

## <span style="font-size: 16px;">Full tiles and the final group</span>

<span style="font-size: 14px;">For a full tile, every element is present. One decision about the tile is enough to determine whether unmasked accesses are safe. When a tile extends beyond the end, different positions in one group can require different decisions.</span>

| Elements left | Positions to access in a group of four |
| --- | --- |
| 0 | None |
| 1 | First |
| 3 | First three |
| 4 | All four |

<span style="font-size: 14px;">Checking just the first position can read beyond the input. Checking just the last position can drop valid sums. A per-element mask on the partial tile allows both input reads and the output write to use the same validity rule.</span>

<span style="font-size: 14px;">The two boundaries are distinct. A vector of 4,100 elements has one full tile followed by a partial tile containing one complete group. A vector of 4,099 elements has the same number of tiles, but its last group contains only three values.</span>

---

## <span style="font-size: 16px;">What the launch grid tells you</span>

<span style="font-size: 14px;">For $N$ elements and a tile size of $B$, the number of programs is $\lceil N/B\rceil$. For one million elements, tiles of 1,024 need 977 programs. Tiles of 4,096 need 245 programs. In the second case 244 complete tiles cover 999,424 elements and the final tile handles 576.</span>

<span style="font-size: 14px;">Both grids use one kernel launch. Larger tiles distribute the work over fewer programs. They can leave a GPU with less independent work to schedule, especially on short inputs. The size of an input tile also says little about register use by itself. The compiler can reuse registers as intermediate values stop being needed.</span>

---

## <span style="font-size: 16px;">Reading performance results</span>

<span style="font-size: 14px;">Each sum reads two float32 values and writes one, for 12 bytes of useful data. A million sums account for 12 million bytes. Wider instructions can reduce instruction count while moving the same amount of useful data.</span>

<span style="font-size: 14px;">Vectorization concerns the width of an instruction issued by a thread. Coalescing concerns how the GPU combines accesses from neighboring threads. Adjacent threads reading one float each can already make good use of memory transactions. A wider load does not guarantee a faster kernel.</span>

<span style="font-size: 14px;">One addition for 12 bytes gives an arithmetic intensity of about $0.083$ floating point operations per byte. For long vectors, memory bandwidth typically limits performance. Short vectors can spend more time on launch overhead than on memory transfers.</span>

<span style="font-size: 14px;">For each group the two inputs can be added immediately. No other program needs those values, so staging them in shared memory would introduce extra work. The GPU can hide some memory latency by running ready warps while another warp waits for data. A larger tile can increase register demand and limit how many warps can be active at once.</span>

<span style="font-size: 14px;">Compare timings on the same GPU at the same input length. To check whether the compiler actually selected a wider load, inspect the instructions for the specialization that ran. A four-component load of 32-bit values transfers 16 bytes per participating thread. A different shape or alignment can produce different instructions.</span>

---

## <span style="font-size: 16px;">Common mistakes</span>

* <span style="font-size: 14px;">**Skipping a short group.** Keep every valid position even when fewer than four values remain.</span>
* <span style="font-size: 14px;">**Overlapping groups.** Moving the group start by one element repeats work and leaves later positions uncovered.</span>
* <span style="font-size: 14px;">**Masking only the store.** An invalid read can already occur before a write is discarded.</span>