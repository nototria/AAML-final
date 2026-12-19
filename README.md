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
- Prepare also checks the residual and LayerNorm chains. Each matching chain gets a descriptor with signed mean thresholds, scalar rounding parameters, a squared-difference table and a gain table indexed by the actual distinct channel scales. ADD and SUB store the two terms of the final product independently. Hardware adds these signed terms before applying the reference rounding steps.
- Each eligible pair of feedforward layers has the shape 512 → 2,048 → 512. Prepare checks that the expansion has one consumer, that a residual connection keeps its input live and that the intermediate INT8 zero point is −128. It copies the projection weights into 16-output panels in an 8 MiB buffer. The original weights remain available for the reference path.

During `Invoke`, the remaining attention blocks combine their score transforms with the current mask. Hardware softmax requires a uniform quantized mask and a softmax difference cutoff of zero. A column-dependent mask uses the exact software path. The implementation does not reuse input-dependent state across samples.

For a uniform mask, the two dynamic blocks use an additional per-head test. Prepare finds the contiguous interval of Q × Kᵀ bytes around the quantized zero that map to one scaled score. It inverts the original rounding function by binary search to find a safe bound on the integer dot product. A proven tie lets P × V reuse one probability row. All other heads keep their full computation.

## Hardware

The CPU dispatches blocking CUSTOM-0 instructions through `sw/project/bert_npu.h`. The register file writes on the rising edge and forwards writeback to both decode operands. This gives the JALR address calculation a full clock period. The CPU determines forwarding dependencies at decode and checks the cache address range in execute. A 17-entry instruction FIFO provides 16 usable slots and one spare slot for writes that will be discarded.

The cache reads a second copy of each way’s tag using the execute-stage index. An explicit bypass handles a concurrent tag update. This shortens the hit decision that admits the next memory instruction. Late store-hit signals drive only the RAM byte enables.

The existing `fence.i` writeback walk now invalidates both ways once the set is clean. One fence covers every head of a batch multiplication. The planner also links adjacent hardware kernels when the CPU leaves all tensor data untouched. A failed dispatch or CPU padding copy requires a fresh fence. Each command waits for the last AXI write response.

- `NPU.v` allows up to four outstanding reads for dense transfers and six for compacted projection weights on the 32-bit AXI interface. Each burst carries at most 256 words and stays within a 4 KiB page. Alternating output buffers overlap writeback with computation. The first residual reads token embeddings directly from the table using the current input IDs.
- `NpuArray.v` broadcasts four centered weights to 128 rows per cycle. For 110 rows, each DSP multiplies a packed pair of raw signed activations by a shared weight. Each individual product fits in 16 signed bits. A negative low product borrows one from the high product, so the unpacker adds that bit back. Fabric multipliers handle the other 18 rows. The 27-bit row sum covers the full depth of 2,048. A shared 32-bit correction adds the bias and input offset times the centered weight sum. Groups of eight activation banks have local read and write address registers. Each completed column drains through the two-stage TFLM rounding and saturation logic.
- `NpuFfn.v` packs an expansion column into the next free location and advances only when some valid token differs from the zero point. The first 1,536 active columns fit above the input in the activation banks. For denser inputs, the engine temporarily stores the rest in the idle LayerNorm table. Once expansion finishes it moves them to the released input space. No intermediate activation goes to DDR.
- The projection reads only active weight stripes. A list of contiguous runs combines reads into bursts, and two 16-output panels alternate in the 64 KiB LayerNorm table. Four banks supply four active weights per cycle. An empty list produces the bias alone. If either command fails, software recomputes both layers from the preserved input.
- `NpuBound.v` accumulates squared lengths as Q and K arrive. For each head the Cauchy–Schwarz inequality bounds every squared dot product by the product of the two largest squared lengths, one from Q and one from K. A passing head skips Q × Kᵀ entirely. A second check on the computed tile can still prove uniformity before writeback. Both checks ignore padded rows and keys.
- `NpuNorm.v` combines eleven operations from the residual ADD to the final LayerNorm ADD. It pipelines the residual, squared difference and affine transform for three consecutive rows. Each mean uses eight binary-search decisions on the prepared thresholds. The input memories alternate between two eight-row banks so that the next tile can load during computation.
- `NpuScores.v` maps four scores at once and counts ties at the maximum over 125 valid keys. When the difference cutoff is zero, all smaller scores have zero probability. The tie count selects a probability generated by the original softmax.

## Validation

The accelerator was simulated with the same five public inputs, AXI testbench configurations and random seeds as commit `6d0bc84`. These counts cover accelerator execution only. They exclude the CPU and do not determine board latency or timing closure.

| Simulated AXI responses | Previous cycles | New cycles | Reduction |
| --- | ---: | ---: | ---: |
| Ideal | 42,249,190 | 31,788,733 | 24.8% |
| Random stalls | 54,741,561 | 40,784,968 | 25.5% |
| Delayed, address before data | 56,023,721 | 41,674,280 | 25.6% |

Across the five public inputs, 53,139 of 81,920 feedforward channels were at the zero point for every valid token. Skipping their projection weights avoided 27,207,168 bytes of reads. The uniformity tests identified 61 of 80 dynamic attention heads. The norm bound proved 29 in advance and the tile check identified another 32.

Both logits were bit-exact against the reference on the five public inputs and 139 generated inputs. This comparison covered the native host, the TFLM and RTL simulation, and the forced fallback. The linked RISC-V binary also passed all ten public logit checks using Unicorn and the Verilated NPU.

The RTL tests included 236 standalone matrix and score cases and 224 feedforward cases, including empty and fully active inputs. Nine end-to-end runs injected 72 AXI errors into paired feedforward operations. All retries produced the reference logits. The CPU and cache passed a separate integrated test with two consecutive matrix commands.

The clock setting is 70 MHz. The earlier release at `6d0bc84` passed all five board checks in 52,263,395 cycles (746.620 ms). This revision still requires Vivado place and route, a nonnegative timing report and a new board run.
