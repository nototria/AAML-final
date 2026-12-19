# Team 14 · BERT-Medium accelerator

## Build and evaluate

From the repository root, run the supplied commands with the RISC-V toolchain and Vivado on the path.

```sh
cd Platform
make prog && make run
```

Select **t** at the main menu. The tracked `sw/project.mk` selects the original `bert_medium_int8.tflite` and `bert_stream_fe` profile with an 11,000,000-byte tensor arena. The firmware links against Newlib Nano with floating-point `printf` enabled. This preserves all printed decimal digits on the tested RISC-V GCC 10.1 toolchain. The link settings extend startup zero-initialization through `.sbss` up to the start of the heap. This clears the allocator state on successive firmware uploads. The model, public fixtures, cycle counter, menu, AXI interface, memory map and build scripts are unchanged.

## Software

The custom memory layout is internal to the runtime. The original FlatBuffer stays intact. TFLM patches live in `Platform/sw/tflm_patches`.

During `AllocateTensors`, the following work happens once per evaluation, before the sample loop.

- Prepare builds exact INT8 lookup tables for arithmetic, reciprocal square root, the pooler’s hyperbolic tangent and tied softmax probabilities. It finds the signed row-sum thresholds for each quantized mean using the reference rounding rules.
- The registration wrappers check the attention dataflow, tensor consumers, dimensions and quantization parameters. They evaluate the score multiplier over all 256 possible INT8 values. In six blocks the result is constant, so Q, K and their product have no effect. The two rounded score additions become a 256-entry mask table. The mask is shared across heads and queries, so all eight heads can use one probability row. A uniform mask selects a precomputed row. Each head computes its own product with V. Broadcasting the output projection preserves the residual for every token.
- The mask enters a RESHAPE, CAST, QUANTIZE, SUB and MUL chain. Prepare verifies both scalar constants and evaluates the original integer SUB with all 256 possible quantized right operands. In this model, every difference rounds to +127 and the MUL table maps it to +127. This proof covers any mask input. After checking that every mask reader is a fused attention block, the planner skips those five nodes, points the six constant blocks at the uniform probability row and precomputes two score tables for the other blocks.
- The final slice selects token zero. After verifying that the intervening operations act independently on each token, the last residual, normalization and feedforward operations use only that token.
- The planner sizes padded intermediate tensors. Two static buffers hold the packed projections and a third holds softmax probabilities. V uses contiguous token vectors. Q and K use contiguous 64-channel vectors. Padded keys are excluded from softmax and padded probabilities represent zero.
- For 512-input fully connected layers with 512 or 2,048 outputs, Prepare tries lossless compression of each 128-output tile. It packs 128 bias words, one payload length and the encoded weights into a slot with the original 64 KiB stride. A 14 MiB static buffer holds up to 224 slots. If a matrix does not fit, all its tiles use the original weights. The accelerated path checks the original weight and bias pointers and dimensions at dispatch. The model and its INT8 values are unchanged.
- Prepare also checks the residual and LayerNorm chains. Each matching chain gets a descriptor with signed mean thresholds, scalar rounding parameters, a squared-difference table and a gain table indexed by the actual distinct channel scales. A byte map shares consecutive identical square rows. The gain table keeps only values reachable through the inverse square root for all 256 possible variance bytes. ADD and SUB store the two terms of the final product independently. Hardware adds these signed terms before applying the reference rounding steps.
- Each eligible pair of feedforward layers has the shape 512 → 2,048 → 512. Prepare checks that the expansion has one consumer, that a residual connection keeps its input live and that the intermediate INT8 zero point is −128. It copies the projection weights into 16-output panels in an 8 MiB buffer. The original weights remain available for the reference path.

During `Invoke`, the CPU fuses the last two single-token LayerNorms. Three loops compute the residual and its sum, the squared deviations and their sum, and the output transform. The last loop selects an exact column of the final ADD using the SUB table. Prepare groups columns only if they agree for every possible value of the other operand. Operators that are already covered by a fused result return before loading their tensors.

If the mask proof fails, the attention blocks still apply the runtime mask. Hardware softmax requires a uniform quantized mask and a softmax difference cutoff of zero. A column-dependent mask uses the exact software path. The implementation does not reuse input-dependent state across samples.

For a uniform mask, the two dynamic blocks use an additional per-head test. Prepare finds the contiguous interval of Q × Kᵀ bytes around the quantized zero that map to one scaled score. It inverts the original rounding function by binary search to find a safe bound on the integer dot product. A proven tie lets P × V reuse one probability row. All other heads keep their full computation.

## Hardware

### CPU pipeline

The CPU issues blocking CUSTOM-0 instructions through `sw/project/bert_npu.h`. The CPU and NPU share the system clock. At 115 MHz the period is 8.696 ns.

- **Operands.** Decode selects the PC, immediate or register value. It also captures the result that will be in writeback on the next cycle. Only the immediately preceding result needs an execute-stage bypass for the ALU. Decode compares register numbers as each instruction arrives and retains the dependency information across stalls. A consumer of a pending load waits for its value.
- **Arithmetic.** Subtraction uses the carry input of the adder. The barrel shifter receives the unmodified shift amount. The multiplier has dedicated input registers before the DSP cascade, adding one cycle per multiply. The divider computes a base-four digit per cycle with three parallel subtractors.
- **Branches.** The CPU computes four possible redirect decisions in parallel while the forwarded operands settle. Equality and less-than flags select the decision. A separate adder computes the target. The instruction buffer checks admission in parallel and cancels its read on a redirect. Each of its 16 entries holds an instruction, PC and prediction. Fetch pauses at 14 entries to allow for the response in flight.
- **Returns.** Each bit of the predicted target implies an incoming carry for the JALR addition. Decode checks adjacent bits for consistent carries and registers six error flags for execute. A pending source write forces a redirect to the full forwarded target. The return stack pointer advances only on an accepted instruction. The branch target buffer delays counter writes by one cycle and forwards pending updates to both read ports.

### Caches and coherence

The instruction cache reads tags and valid bits alongside the instruction. Only a valid response can reach the instruction bus. Both caches forward updates when a read and a write use the same set.

The data cache receives the set index a cycle early from execute or the load/store unit. It compares the direct and MMU tags in parallel, then selects the matching way. Distributed RAM stores the tags, valid bits and dirty bits. Pending changes to valid and dirty bits feed lookups directly. A dirty line must be valid, so the fence scan only checks dirty bits.

The data cache registers the address, byte enables and data of a store before writing block RAM on the next cycle. Forwarding preserves immediate loads, overlapping stores and dirty evictions. Each bit of a load can come from one of 16 memory banks or two forwarded stores. Six groups of three feed a final OR.

The existing `fence.i` writeback walk now invalidates both ways once the set is clean. One fence covers every head of a batch multiplication. The planner also links adjacent hardware kernels when the CPU leaves all tensor data untouched. A failed dispatch or CPU padding copy requires a fresh fence. Each command waits for the last AXI write response.

### Streaming weights

Each signed byte maps to an unsigned zigzag code, moving small magnitudes to small numbers. A four-weight group begins with four two-bit tags and four five-bit low fields. The remaining bits follow in lane order. Groups are contiguous, with zero padding only at the end of the tile.

| Zigzag code | Tag | Extra bits | Total bits per weight |
| --- | --- | ---: | ---: |
| 0–31 | 00 | 0 | 7 |
| 32–63 | 01 | 0 | 7 |
| 64–127 | 10 | 1 | 8 |
| 128–255 | 11 | 2 | 9 |

A registered flag tracks the last read beat so the decoder can detect the end of the stream without a 17-bit comparison. `NpuInflate.v` buffers 64 bus words and aligns a 28–36 bit group each cycle. It reads the next group's tags in advance and reconstructs the four exact signed bytes before the existing MAC pipeline. A tile must produce 16,384 groups with fewer than 32 bits left over. A length violation or an AXI error rejects the operation. For the sparse second feedforward projection, the accelerator still reads separate 16-byte stripes by index.

### Compute and transfers

For short matrix products, the NPU counts from the column width to 128. The high bit signals when the next column can start.

- `NPU.v` allows up to four outstanding reads for dense transfers and eight for compacted projection weights on the 32-bit AXI interface. Each burst carries at most 256 words and stays within a 4 KiB page. Up to four write bursts can be in flight. Alternating output buffers overlap writeback with computation, and the bank stays busy through the final response. The first residual reads token embeddings directly from the table using the current input IDs.
- `NpuArray.v` broadcasts four centered weights to 128 rows per cycle. For 110 rows, each DSP multiplies a packed pair of raw signed activations by a shared weight. Each individual product fits in 16 signed bits. A negative low product borrows one from the high product, so the unpacker adds that bit back. Fabric multipliers handle the other 18 rows. The 27-bit row sum covers the full depth of 2,048. A shared 32-bit correction adds the bias and input offset times the centered weight sum. Each group of four activation banks has local registers for addresses, accumulator control and output shifting. Eight sets of registers center weights locally, each serving 16 rows. This keeps each broadcast within a smaller part of the array. Each completed column drains through the two-stage TFLM rounding and saturation logic.
- `NpuFfn.v` packs an expansion column into the next free location and advances only when some valid token differs from the zero point. The first 1,536 active columns fit above the input in the activation banks. For denser inputs, the engine temporarily stores the rest in the idle LayerNorm table. Once expansion finishes it moves them to the released input space. The copy stops after issuing the last occupied word, then waits for the four response stages to drain. The controller registers the last input word and row spacing once per projection. No intermediate activation goes to DDR.
- The projection reads only active weight stripes. A list of contiguous runs combines reads into bursts, and two 16-output panels alternate in the 64 KiB LayerNorm table. Four banks supply four active weights per cycle. The engine preloads all 512 biases into block RAM and streams 32 panels across tile boundaries. Once the last request for a panel is issued, the next panel can start using the other buffer while earlier replies are in flight. The last 128 outputs drain in four groups of 32, overlapping writeback with the last few panels. An empty list produces the bias alone. If either command fails, software recomputes both layers from the preserved input.
- In the six constant-score blocks the prepared probability row has 125 centered coefficients of two followed by three zeros. As the V projection drains, the NPU sums the 125 signed bytes in each of the 512 channels. For a matching probability row and a successful handoff of that exact V buffer, the next command applies twice the sum plus twice 125 times the weight offset. The requantizer registers the accumulator and multiplier before the DSPs. Moving one register stage from the product to the inputs preserves latency. This avoids reading 399,360 bytes per input. The full V output stays available in DDR so software can retry the ordinary per-head products after a failed command.
- `NpuBound.v` accumulates squared lengths as Q and K arrive. For each head the Cauchy–Schwarz inequality bounds every squared dot product by the product of the two largest squared lengths, one from Q and one from K. A passing head skips Q × Kᵀ entirely. A second check on the computed tile can still prove uniformity before writeback. Both checks ignore padded rows and keys.
- `NpuNorm.v` combines eleven operations from the residual ADD to the final LayerNorm ADD. It pipelines the residual, squared difference and affine transform for three consecutive rows. Each mean uses eight binary-search decisions on the prepared thresholds. The input memories alternate between two eight-row banks. Two rows stay in the pipeline across bank boundaries. The first group emits six rows, the next fourteen emit eight each and the last emits seven. Each normalized output word also goes to the activation banks on its way to DDR. The next eligible projection or expansion reuses those banks only after a successful handoff with matching input address and shape. Q can also reuse the input to K.
- `NpuScores.v` maps four scores at once and counts ties at the maximum over 125 valid keys. One stage finds the maximum of the four lanes and counts the matches. The second stage combines those partial results across the row. When the difference cutoff is zero, all smaller scores have zero probability. The tie count selects a probability generated by the original softmax.

## Evaluation

The Arty A7-100T passed all five public cases and all ten output checks at 115 MHz. Each logit used the provided absolute tolerance of 0.0001.

| Public case | Invoke cycles | Time (ms) |
| --- | ---: | ---: |
| 0 | 6,723,525 | 58.465 |
| 1 | 6,377,400 | 55.456 |
| 2 | 6,767,605 | 58.849 |
| 3 | 6,936,588 | 60.318 |
| 4 | 7,099,437 | 61.734 |
| **Total** | **33,904,555** | **294.822** |

The first run averaged 58.964 ms per input. A second upload passed all five cases in 33,900,302 cycles (294.785 ms). The basic platform menu passed all 32 checks on both runs.

### Clock and latency

| Implementation | Clock | Total cycles | Five inputs |
| --- | ---: | ---: | ---: |
| Earlier build (`53c20f8`) | 80 MHz | 34,763,241 | 434.541 ms |
| Previous build (`9f3a086`) | 110 MHz | 33,752,735 | 306.843 ms |
| Submitted design | 115 MHz | 33,904,555 | 294.822 ms |

The submitted design reduced total time by 32.15% from 80 MHz and 3.92% from 110 MHz. The cycle count includes stalls while waiting for memory. Both uploads used fewer than the 34,500,000 cycles available in 300 ms at 115 MHz.

Running the previous design at 115 MHz missed setup by 0.353 ns at 141 endpoints. Moving the return-address check into decode and separating the multiplier selectors left a single failing path. It ran from the number of active feedforward channels to the NPU state register and missed by 0.029 ns. The submitted design stops at the final occupied spill word and waits for the four response stages to drain. Moving dependency checks into decode and registering cache stores also shortened the CPU paths exposed during routing. The clock constraints and the AXI interface are unchanged.

Compared with the specification's software measurement of 263,170,316,212 cycles at 65 MHz, the speedup is 13,733×. All times cover Invoke and exclude upload and one-time preparation.

### Lossless compression and memory traffic

On the earlier 80 MHz design (`53c20f8`), a control run with the original INT8 weights took 34,881,473 cycles (436.018 ms) for all five inputs. With compression enabled on that same bitstream, the first run took 34,763,241 cycles (434.541 ms), a saving of 118,232 cycles (1.478 ms). The comparison includes the effects of firmware dispatch and code placement.

All 212 tiles fit without fallback. Per input, compression reduced reads for the 29 matrices, including biases and headers, from 14,002,176 to 13,138,376 bytes. The smaller normalization descriptors saved 997,376 bytes and reusing 17 inputs saved another 1,088,000 bytes. These three changes saved 14,745,880 bytes across the five cases, including 4,319,000 bytes from compression.

Compression reduces the bytes per weight, but the array still consumes at most four weights per cycle. The 212 dense tiles alone require at least 17,367,040 cycles (151.018 ms) over the five inputs. The decoder can cover some gaps in the incoming stream. When reads already keep the array busy, compression cannot make it issue any faster. With the linked firmware and an ideal bus, the NPU used 27,602,128 cycles. With simulated memory stalls (90% ready and valid probabilities and 16–31 cycles of initial read latency), the NPU used 29,078,885 cycles. Both figures exclude CPU execution time.

The projection skipped 53,139 inactive feedforward channels out of 81,920. The two attention checks identified 29 uniform heads by the norm bound and 32 more by checking the score tiles, out of 80 dynamic heads. RTL traces recorded 94,267,272 bytes of NPU reads. Even if the 32-bit AXI channel returned one word every clock, those reads alone would take 204.929 ms at 115 MHz.

### Implementation and validation

Vivado 2025.1 reported 49,460 LUTs, 52,910 registers, 130 BRAM tiles and 239 DSPs for the full routed design. Worst setup, hold and pulse-width slacks were +0.012 ns, +0.010 ns and +0.206 ns. The supplied platform retains two types of critical warning. `TIMING-6` flags related clocks without a common primary clock. `BD 41-2383` flags a logic port width mismatch. The clock constraints and block design are unchanged.

The accelerator accounts for 25,760 LUTs, 29,322 registers, 43 RAMB36 blocks, 136 RAMB18 blocks and 235 DSPs.

- **CPU.** Across 18 tests, 31,966 register writeback and CPU/NPU events matched the 110 MHz design after grouping identical writebacks repeated during stalls. With the multiplier latency aligned, all 18 traces also matched cycle by cycle. The multiplier passed 804,108 test cycles including reset and arithmetic edge cases.
- **Cache.** The cache passed 1,627,802 test cycles, including overlapping stores, immediate loads and dirty evictions. Formal checks covered store forwarding and refill arbitration. Coherence tests covered CPU stores, cache writeback, NPU commands and CPU reads of the results.
- **Timing changes.** Formal checks covered the return-address comparison and overflow copy logic. A further 224 feedforward tests covered both sides of the 1,536-channel boundary, empty lists and full lists.
- **Numerical accuracy.** The accelerator matched both reference logits bit for bit on five public and 139 generated inputs.
- **Compression.** Decoder tests covered all 256 tag combinations at every group offset, all 256 signed byte values and every possible final padding length.
- **Firmware.** The linked firmware simulation matched 155 intermediate tensors. Nine end-to-end tests injected AXI errors and verified software recovery.
