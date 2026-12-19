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
- The final slice selects token zero. After verifying that the intervening operations act independently on each token, the last residual, normalization and feedforward operations use only that token.
- The planner sizes padded intermediate tensors. Two static buffers hold the packed projections and a third holds softmax probabilities. V uses contiguous token vectors. Q and K use contiguous 64-channel vectors. Padded keys are excluded from softmax and padded probabilities represent zero.
- For 512-input fully connected layers with 512 or 2,048 outputs, Prepare tries lossless compression of each 128-output tile. It packs 128 bias words, one payload length and the encoded weights into a slot with the original 64 KiB stride. A 14 MiB static buffer holds up to 224 slots. If a matrix does not fit, all its tiles use the original weights. The accelerated path checks the original weight and bias pointers and dimensions at dispatch. The model and its INT8 values are unchanged.
- Prepare also checks the residual and LayerNorm chains. Each matching chain gets a descriptor with signed mean thresholds, scalar rounding parameters, a squared-difference table and a gain table indexed by the actual distinct channel scales. A byte map shares consecutive identical square rows. The gain table keeps only values reachable through the inverse square root for all 256 possible variance bytes. ADD and SUB store the two terms of the final product independently. Hardware adds these signed terms before applying the reference rounding steps.
- Each eligible pair of feedforward layers has the shape 512 → 2,048 → 512. Prepare checks that the expansion has one consumer, that a residual connection keeps its input live and that the intermediate INT8 zero point is −128. It copies the projection weights into 16-output panels in an 8 MiB buffer. The original weights remain available for the reference path.

During `Invoke`, the remaining attention blocks combine their score transforms with the current mask. Hardware softmax requires a uniform quantized mask and a softmax difference cutoff of zero. A column-dependent mask uses the exact software path. The implementation does not reuse input-dependent state across samples.

For a uniform mask, the two dynamic blocks use an additional per-head test. Prepare finds the contiguous interval of Q × Kᵀ bytes around the quantized zero that map to one scaled score. It inverts the original rounding function by binary search to find a safe bound on the integer dot product. A proven tie lets P × V reuse one probability row. All other heads keep their full computation.

## Hardware

The CPU dispatches blocking CUSTOM-0 instructions through `sw/project/bert_npu.h`. The register file writes on the rising edge and forwards writeback to both decode operands. This gives the JALR address calculation a full clock period. The CPU determines forwarding dependencies at decode and checks the cache address range in execute. A 17-entry instruction FIFO provides 16 usable slots and one spare slot for writes that will be discarded.

The cache reads a second copy of each way’s tag using the execute-stage index. An explicit bypass handles a concurrent tag update. This shortens the hit decision that admits the next memory instruction. Late store-hit signals drive only the RAM byte enables. A register captures the selected cache way at lookup or refill so the writeback stage can use the returned word without repeating the tag comparison.

The existing `fence.i` writeback walk now invalidates both ways once the set is clean. One fence covers every head of a batch multiplication. The planner also links adjacent hardware kernels when the CPU leaves all tensor data untouched. A failed dispatch or CPU padding copy requires a fresh fence. Up to four writes can be outstanding. Each command waits for the last AXI write response.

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

- `NPU.v` allows up to four outstanding reads for dense transfers and six for compacted projection weights on the 32-bit AXI interface. Each burst carries at most 256 words and stays within a 4 KiB page. Alternating output buffers overlap writeback with computation. The first residual reads token embeddings directly from the table using the current input IDs.
- `NpuArray.v` broadcasts four centered weights to 128 rows per cycle. For 110 rows, each DSP multiplies a packed pair of raw signed activations by a shared weight. Each individual product fits in 16 signed bits. A negative low product borrows one from the high product, so the unpacker adds that bit back. Fabric multipliers handle the other 18 rows. The 27-bit row sum covers the full depth of 2,048. A shared 32-bit correction adds the bias and input offset times the centered weight sum. Groups of eight activation banks have local read and write address registers. Each completed column drains through the two-stage TFLM rounding and saturation logic.
- `NpuFfn.v` packs an expansion column into the next free location and advances only when some valid token differs from the zero point. The first 1,536 active columns fit above the input in the activation banks. For denser inputs, the engine temporarily stores the rest in the idle LayerNorm table. Once expansion finishes it moves them to the released input space. No intermediate activation goes to DDR.
- The projection reads only active weight stripes. A list of contiguous runs combines reads into bursts, and two 16-output panels alternate in the 64 KiB LayerNorm table. Four banks supply four active weights per cycle. An empty list produces the bias alone. If either command fails, software recomputes both layers from the preserved input.
- `NpuBound.v` accumulates squared lengths as Q and K arrive. For each head the Cauchy–Schwarz inequality bounds every squared dot product by the product of the two largest squared lengths, one from Q and one from K. A passing head skips Q × Kᵀ entirely. A second check on the computed tile can still prove uniformity before writeback. Both checks ignore padded rows and keys.
- `NpuNorm.v` combines eleven operations from the residual ADD to the final LayerNorm ADD. It pipelines the residual, squared difference and affine transform for three consecutive rows. Each mean uses eight binary-search decisions on the prepared thresholds. The input memories alternate between two eight-row banks. Two rows stay in the pipeline across bank boundaries. The first group emits six rows, the next fourteen emit eight each and the last emits seven. Each normalized output word also goes to the activation banks on its way to DDR. The next eligible projection or expansion reuses those banks only after a successful handoff with matching input address and shape. Q can also reuse the input to K.
- `NpuScores.v` maps four scores at once and counts ties at the maximum over 125 valid keys. One stage finds the maximum of the four lanes and counts the matches. The second stage combines those partial results across the row. When the difference cutoff is zero, all smaller scores have zero probability. The tie count selects a probability generated by the original softmax.

## Evaluation

The previous release, `20ca547`, passed the five public inputs on an Arty A7-100T in 497.584 ms at 80 MHz. This version retains the 80 MHz target. Its routed timing, FPGA utilization and complete board latency still need verification.

### Linked firmware with simulated RTL

The same memory model ran both versions of the linked RISC-V firmware against their corresponding RTL. It used a 90% ready or valid probability per randomized channel, ordered read responses and 16–31 cycles of initial response latency. The counts below cover matrix multiplication, normalization, token indexing, attention bounds and softmax. They exclude CPU execution, operand setup, upload and one-time preparation.

| Public input | Previous NPU cycles | New NPU cycles |
| --- | ---: | ---: |
| 0 | 6,975,640 | 5,945,416 |
| 1 | 6,669,722 | 5,638,597 |
| 2 | 7,044,318 | 6,015,940 |
| 3 | 7,276,703 | 6,247,825 |
| 4 | 7,511,686 | 6,482,069 |
| **Total** | **35,478,069** | **30,329,847** |

Simulated NPU cycles fell by 14.51%. Both versions passed all ten output checks and 155 intermediate tensor comparisons. Separately, the accelerator matched both reference logits bit for bit on all five public and 139 generated inputs. Decoder tests covered all 256 tag combinations at all 32 bit offsets, all 256 signed bytes and every possible final padding length. Nine end-to-end tests injected AXI faults and verified software recovery.

### Memory traffic

The 29 eligible matrices fit in 212 tiles without fallback. Per input, compression reduced the data including headers and biases from 14,002,176 to 13,138,376 bytes. The smaller normalization descriptors saved 997,376 bytes and the 17 reused inputs saved 1,088,000 bytes. These three changes saved 14,745,880 bytes over five inputs.

A separate RTL experiment with host software held the other optimizations fixed and changed only the weight format. With 10% randomized stalls, compression saved 1,194,533 NPU cycles over five inputs. On an ideal bus its startup cost added 6,360 cycles. Both runs produced the original outputs.

Across the five public cases the projection skipped 53,139 inactive feedforward channels out of 81,920. The two attention checks identified 29 uniform heads by the norm bound and 32 more by checking the score tiles, out of 80 dynamic heads. The NPU still read 96,264,072 bytes in total. Even if the 32-bit AXI channel could return one word every cycle, those reads alone would take 300.825 ms at 80 MHz.
