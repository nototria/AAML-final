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

The CPU dispatches blocking CUSTOM-0 instructions through `sw/project/bert_npu.h`. The register file writes on the rising edge and forwards writeback to both decode operands. This gives the JALR address calculation a full clock period. The CPU determines forwarding dependencies at decode and checks the cache address range in execute. A 17-entry instruction FIFO provides 16 usable slots and one spare slot for writes that will be discarded.

The cache reads a second copy of each way’s tag using the execute-stage index. An explicit bypass handles a concurrent tag update. This shortens the hit decision that admits the next memory instruction. Late store-hit signals drive only the RAM byte enables. A register captures the selected cache way at lookup or refill so the writeback stage can use the returned word without repeating the tag comparison.

The existing `fence.i` writeback walk now invalidates both ways once the set is clean. One fence covers every head of a batch multiplication. The planner also links adjacent hardware kernels when the CPU leaves all tensor data untouched. A failed dispatch or CPU padding copy requires a fresh fence. Each command waits for the last AXI write response.

### Streaming weights

Each signed byte maps to an unsigned zigzag code, moving small magnitudes to small numbers. A four-weight group begins with four two-bit tags and four five-bit low fields. The remaining bits follow in lane order. Groups are contiguous, with zero padding only at the end of the tile.

| Zigzag code | Tag | Extra bits | Total bits per weight |
| --- | --- | ---: | ---: |
| 0–31 | 00 | 0 | 7 |
| 32–63 | 01 | 0 | 7 |
| 64–127 | 10 | 1 | 8 |
| 128–255 | 11 | 2 | 9 |

`NpuInflate.v` buffers 64 bus words and aligns a 28–36 bit group each cycle. It reads the next group's tags in advance and reconstructs the four exact signed bytes before the existing MAC pipeline. A tile must produce 16,384 groups with fewer than 32 bits left over. A length violation or an AXI error rejects the operation. For the sparse second feedforward projection, the accelerator still reads separate 16-byte stripes by index.

### Compute and transfers

- `NPU.v` allows up to four outstanding reads for dense transfers and six for compacted projection weights on the 32-bit AXI interface. Each burst carries at most 256 words and stays within a 4 KiB page. Up to four write bursts can be in flight. Alternating output buffers overlap writeback with computation, and the bank stays busy through the final response. The first residual reads token embeddings directly from the table using the current input IDs.
- `NpuArray.v` broadcasts four centered weights to 128 rows per cycle. For 110 rows, each DSP multiplies a packed pair of raw signed activations by a shared weight. Each individual product fits in 16 signed bits. A negative low product borrows one from the high product, so the unpacker adds that bit back. Fabric multipliers handle the other 18 rows. The 27-bit row sum covers the full depth of 2,048. A shared 32-bit correction adds the bias and input offset times the centered weight sum. Groups of eight activation banks have local read and write address registers. Each completed column drains through the two-stage TFLM rounding and saturation logic.
- `NpuFfn.v` packs an expansion column into the next free location and advances only when some valid token differs from the zero point. The first 1,536 active columns fit above the input in the activation banks. For denser inputs, the engine temporarily stores the rest in the idle LayerNorm table. Once expansion finishes it moves them to the released input space. No intermediate activation goes to DDR.
- The projection reads only active weight stripes. A list of contiguous runs combines reads into bursts, and two 16-output panels alternate in the 64 KiB LayerNorm table. Four banks supply four active weights per cycle. An empty list produces the bias alone. If either command fails, software recomputes both layers from the preserved input.
- `NpuBound.v` accumulates squared lengths as Q and K arrive. For each head the Cauchy–Schwarz inequality bounds every squared dot product by the product of the two largest squared lengths, one from Q and one from K. A passing head skips Q × Kᵀ entirely. A second check on the computed tile can still prove uniformity before writeback. Both checks ignore padded rows and keys.
- `NpuNorm.v` combines eleven operations from the residual ADD to the final LayerNorm ADD. It pipelines the residual, squared difference and affine transform for three consecutive rows. Each mean uses eight binary-search decisions on the prepared thresholds. The input memories alternate between two eight-row banks. Two rows stay in the pipeline across bank boundaries. The first group emits six rows, the next fourteen emit eight each and the last emits seven. Each normalized output word also goes to the activation banks on its way to DDR. The next eligible projection or expansion reuses those banks only after a successful handoff with matching input address and shape. Q can also reuse the input to K.
- `NpuScores.v` maps four scores at once and counts ties at the maximum over 125 valid keys. One stage finds the maximum of the four lanes and counts the matches. The second stage combines those partial results across the row. When the difference cutoff is zero, all smaller scores have zero probability. The tie count selects a probability generated by the original softmax.

## Evaluation

The Arty A7-100T passed all five public cases and all ten output checks at 80 MHz. Each logit used the provided absolute tolerance of 0.0001.

| Public case | Invoke cycles | Time (ms) |
| --- | ---: | ---: |
| 0 | 6,881,751 | 86.022 |
| 1 | 6,505,136 | 81.314 |
| 2 | 6,946,865 | 86.836 |
| 3 | 7,122,843 | 89.036 |
| 4 | 7,306,646 | 91.333 |
| **Total** | **34,763,241** | **434.541** |

The first run averaged 86.908 ms per input. A second upload passed all five cases in 34,762,142 cycles (434.527 ms). The basic platform menu passed all 32 checks on both runs.

The earlier 80 MHz design (`20ca547`) took 39,806,702 cycles (497.584 ms). The changes reduced the five-input latency by 12.67%. With weight streaming, shorter normalization tables, activation reuse and overlapped writes, the intermediate 80 MHz build (`6d3b2e9`) took 36,433,449 cycles (455.418 ms). The final build also folds the quantized mask, fuses the two single-token normalization chains and skips tensor lookups in fused operators.

Compared with the specification's software measurement of 263,170,316,212 cycles at 65 MHz, the speedup is 9,317×. All times cover Invoke and exclude upload and one-time preparation.

### Lossless compression and memory traffic

For comparison, we kept the bitstream and clock fixed and ran a firmware build that selected the original INT8 weights for all 29 eligible matrices. The control passed all five public cases in 34,881,473 cycles (436.018 ms). The earlier raw-weight control, before the mask and single-token optimizations, took 36,408,788 cycles (455.110 ms) on the same bitstream. These software changes saved 19.091 ms in the raw-weight comparison.

The first compressed run took 118,232 cycles (1.478 ms) less than the control. The two compressed runs differed by 0.014 ms. The gap is small and includes the effect of firmware dispatch and code placement. We measured one raw run and two compressed runs. The comparison does not isolate the decoder’s execution time.

All 212 tiles fit without fallback. Per input, compression reduced reads for the 29 matrices, including biases and headers, from 14,002,176 to 13,138,376 bytes. The smaller normalization descriptors saved 997,376 bytes and reusing 17 inputs saved another 1,088,000 bytes. These three changes saved 14,745,880 bytes across the five cases, including 4,319,000 bytes from compression.

Compression reduces the bytes per weight, but the array still consumes at most four weights per cycle. The 212 dense tiles alone require at least 17,367,040 cycles (217.088 ms) over the five inputs. The decoder can cover some gaps in the incoming stream. When reads already keep the array busy, compression cannot make it issue any faster. In RTL simulation with an ideal bus, the decoder and headers added 6,360 cycles across the five inputs. With simulated memory stalls (90% ready and valid probabilities and 16–31 cycles of initial read latency), compressed weights took 30,327,384 NPU cycles versus 31,521,110 with raw weights. These simulations exclude CPU execution time.

The projection skipped 53,139 inactive feedforward channels out of 81,920. The two attention checks identified 29 uniform heads by the norm bound and 32 more by checking the score tiles, out of 80 dynamic heads. RTL traces recorded 96,264,072 bytes of NPU reads. Even if the 32-bit AXI channel returned one word every clock, those reads alone would take 300.825 ms at 80 MHz.

### Implementation and validation

Vivado 2025.1 reported 54,786 LUTs, 56,560 registers, 130.5 BRAM tiles and 239 DSPs for the full routed design. Worst setup, hold and pulse-width slacks were +0.099 ns, +0.008 ns and +0.206 ns. Vivado also reported `TIMING-6` clock relationship and `BD 41-2383` logic port width warnings in the supplied platform. The clock constraints and block design are unchanged.

The accelerator accounts for 25,614 LUTs, 27,612 registers, 43 RAMB36 blocks, 135 RAMB18 blocks and 235 DSPs. The accelerator matched both reference logits bit for bit on five public and 139 generated inputs. Decoder tests covered all 256 tag combinations at every group offset, all 256 signed byte values and every possible final padding length. The linked firmware simulation matched 155 intermediate tensors. Nine end-to-end tests injected AXI errors and verified software recovery.
