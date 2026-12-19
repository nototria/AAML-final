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

During `Invoke`, the remaining attention blocks combine their score transforms with the current mask. Hardware softmax requires a uniform quantized mask and a softmax difference cutoff of zero. A column-dependent mask uses the exact software path. The implementation does not reuse input-dependent state across samples.

## Hardware

The CPU dispatches blocking CUSTOM-0 instructions through `sw/project/bert_npu.h`. The register file writes on the rising edge and forwards writeback to both decode operands. This gives the JALR address calculation a full clock period. The CPU determines forwarding dependencies at decode and checks the cache address range in execute. A 17-entry instruction FIFO provides 16 usable slots and one spare slot for writes that will be discarded.

The existing `fence.i` writeback walk now invalidates both ways once the set is clean. One fence covers every head of a batch multiplication. The planner also links adjacent hardware kernels when the CPU leaves all tensor data untouched. A failed dispatch or CPU padding copy requires a fresh fence. A trace of the public cases counted 16 fences per inference, down from 65 with batching alone. Each command waits for the last AXI write response.

- `NPU.v` can keep four ordered 32-bit AXI read bursts outstanding. Each burst carries at most 256 words and stays within a 4 KiB page. Alternating output buffers overlap writeback with computation. The first residual reads token embeddings directly from the table using the current input IDs.
- `NpuArray.v` broadcasts four centered weights to 128 rows per cycle. For 110 rows, each DSP multiplies a packed pair of raw signed activations by a shared weight. Each individual product fits in 16 signed bits. A negative low product borrows one from the high product, so the unpacker adds that bit back. Fabric multipliers handle the other 18 rows. The 27-bit row sum covers the full depth of 2,048. A shared 32-bit correction adds the bias and input offset times the centered weight sum. Each completed column drains through the two-stage TFLM rounding and saturation logic.
- `NpuNorm.v` combines eleven operations from the residual ADD to the final LayerNorm ADD. It pipelines the residual, squared difference and affine transform for three consecutive rows. Each mean uses eight binary-search decisions on the prepared thresholds. The input memories alternate between two eight-row banks so that the next tile can load during computation.
- `NpuScores.v` maps four scores at once and counts ties at the maximum over 125 valid keys. When the difference cutoff is zero, all smaller scores have zero probability. The tie count selects a probability generated by the original softmax.

## Evaluation

The Arty A7-100T passed all five public cases and all ten output checks at 70 MHz. Each logit used the provided absolute tolerance of 0.0001.

| Public case | Invoke cycles | Time (ms) |
| --- | ---: | ---: |
| 0 | 10,450,610 | 149.294 |
| 1 | 10,444,660 | 149.209 |
| 2 | 10,447,971 | 149.257 |
| 3 | 10,452,172 | 149.317 |
| 4 | 10,467,982 | 149.543 |
| **Total** | **52,263,395** | **746.620** |

A second upload passed all five cases in 52,262,951 cycles (746.614 ms). The basic platform menu passed all 32 checks on both runs.

At the same clock, the first version of the four-weight design took 818.658 ms. Sharing the softmax row and using the pooler lookup table reduced this to 765.533 ms. Sharing cache fences between adjacent kernels produced the final result above.

The dense fully connected layers read 22,283,264 INT8 weights per input before padding. At four bytes per cycle and 70 MHz, the five weight streams alone require at least 397.915 ms. This estimate assumes uninterrupted reads and excludes other memory traffic.

The new implementation reduced five-sample inference time by 65.8% from the earlier dual-product design (142,014,333 cycles at 65 MHz). The first run was 5,423× faster than the software-only result in the specification (263,170,316,212 cycles at 65 MHz). The comparison excludes upload and one-time preparation. The course SIMD baseline time is unpublished.

Vivado 2025.1 reported 51,116 LUTs, 54,873 registers, 130.5 BRAM tiles and 239 DSPs for the full routed design. Worst setup, hold and pulse-width slacks were +0.141 ns, +0.005 ns and +0.206 ns. Vivado also reported `TIMING-6` clock relationship and `BD 41-2383` logic port width warnings in the supplied platform. The clock constraints and block design are unchanged.

The accelerator accounts for 22,131 LUTs, 25,909 registers, 44 RAMB36 blocks, 135 RAMB18 blocks and 235 DSPs. The standalone RTL regression covered 236 matrix and score cases. Verilator ran 16,992 matrix commands, 2,160 fused normalization commands, 288 softmax commands and 18,000 token index commands across five public and 139 generated inputs. The simulated accelerator, native host code and forced fallback each matched both reference logits bit for bit on all 144 inputs.
