# Team 14 · BERT-Medium accelerator

The Arty A7-100T runs the original INT8 BERT-Medium model at **175 MHz**. The five public inputs took **170.722 ms** in total.

## Build and evaluate

Use Vivado and the RISC-V bare-metal toolchain on the path. The board measurements used Vivado 2025.1 and GCC 10.1.

```sh
cd Platform
make prog && make run
```

Select **t** for all five inputs. For the CPU tests, select **l**, then **a**.

`Platform/sw/project.mk` selects the supplied `bert_medium_int8.tflite`, the `bert_stream_fe` profile and an 11,000,000-byte tensor arena. It uses a single link-time optimization partition for the TFLM interpreter, kernels and project planner. Newlib Nano includes floating-point printing. The startup zero-fill range covers `.sbss` so that successive uploads start with a fresh allocator.

## Evaluation

All five public inputs passed both output checks on each board run. The table shows the slowest of three independent uploads. Times cover Invoke, including stalls, and exclude one-time preparation and upload.

| Public case | Cycles | Time (ms) |
| --- | ---: | ---: |
| 0 | 5,892,831 | 33.673 |
| 1 | 5,600,724 | 32.004 |
| 2 | 5,930,458 | 33.888 |
| 3 | 6,124,544 | 34.997 |
| 4 | 6,327,818 | 36.159 |
| **Total** | **29,876,375** | **170.722** |

The other two uploads took 29,859,751 cycles (170.627 ms) and 29,863,833 cycles (170.650 ms). All three runs passed all 32 CPU checks.

In CPU and NPU simulation, both output logits matched reference TFLM bit for bit on 139 additional inputs. These included empty, alternating and random masks. The extra cases are separate from the timed board runs.

### Clock and latency

| Implementation | Clock | Total cycles | Five inputs |
| --- | ---: | ---: | ---: |
| Software baseline from the specification | 65 MHz | 263,170,316,212 | 4,048,774.096 ms |
| Previous experiment (`508ae2b`) | 155 MHz | 31,958,004 | 206.181 ms |
| Previous design (`b0396f4`) | 170 MHz | 30,975,366 | 182.208 ms |
| Final design | 175 MHz | 29,876,375 | 170.722 ms |

The speedup over the supplied software baseline is **23,716×**. Total time fell by 6.30% from the previous 170 MHz design. Both the CPU and NPU use the same clock.

### Routed design

| Resource | Used | Available | Utilization |
| --- | ---: | ---: | ---: |
| Slice LUTs | 45,497 | 63,400 | 71.76% |
| Slice Registers | 65,855 | 126,800 | 51.94% |
| Block RAM Tile | 126.5 | 135 | 93.70% |
| DSPs | 240 | 240 | 100.00% |

Post-route slack was +0.007 ns for setup, +0.006 ns for hold and +0.206 ns for pulse width. The table covers the complete SoC on the XC7A100T-CSG324-1.

## Software

The **custom memory layout** is internal to the runtime. The model FlatBuffer and INT8 weights remain unchanged. The planner is in `Platform/sw/project/tflm_ops.cc`. Operator patches are under `Platform/sw/tflm_patches`.

### One-time work during AllocateTensors and Prepare

Before the input loop, the planner checks shapes, tensor consumers, quantization and buffer lifetimes. It prepares the following data once per evaluation.

| Operation | Prepared data |
| --- | --- |
| Fully connected | Tile descriptors, lossless weight streams, biases and quantization commands |
| Batch matrix multiplication | Tensor references, padded layouts, quantization commands and zero points |
| Attention | Mask and score tables, tied probabilities and safe dot-product bounds |
| Residual and LayerNorm | Mean thresholds, squared differences, inverse square roots and channel gains |
| Feedforward projection | Three layouts of the same weights in 16-, 32- and 64-output stripes, 24 MiB total |
| Other arithmetic | Integer lookup tables and the pooler's quantized tanh |

**Feedforward ordering.** Prepare ranks the expansion rows by their correlation with the matching projection columns and the mean expansion row. It groups nearby ranks into fours, moving each bias and both sides of the hidden channel together. The order depends only on the weights. Sorting and repacking increase one-time setup before the first inference. The NPU still checks each channel for zero on the current input. An unsuccessful pair retries in the original model order.

**Classifier.** Prepare pads the two weight rows to four in a private buffer. One word holds the result. Only the original two outputs enter the next operator. The planner also prepares the quantization fields for each feedforward projection.

**LayerNorm.** Prepare checks all 256 entries in each signed table. It records the first value, up to two adjacent differences and one selector bit per entry. It also packs repeated square rows and reachable gain rows. A layer that cannot be represented exactly uses the ordinary operators.

### Work during Invoke

The kernels read the current activation addresses and check alignment and buffer ownership. A successful NPU command can leave its result on chip for a compatible consumer. CPU access requires a cache handoff. Failed fused operations fall back to the original kernels using preserved inputs.

**Attention.** The planner evaluates the score multiplier over all 256 possible INT8 input values. In six blocks every value maps to the same score, so the Q and K projections and Q × Kᵀ cannot affect the result. The planner also evaluates the mask arithmetic over its full quantized domain. For this model the mask term is constant. All queries in each of those six blocks share a probability row, and each head still computes its own product with V.

For a shared uniform row the effective probability is 2 at each valid position. The three padding coefficients are zero. Command 12 with bit 25 set keeps V on chip and reduces each column to a signed sum. The product then applies the original zero-point correction and requantization. A successful pair writes 512 bytes and avoids a 64 KiB intermediate. Over five inputs the six shared-row blocks avoid 1,966,080 bytes of writes. On failure the producer recomputes the full V matrix from its original input.

In the other two blocks, `NpuBound.v` accumulates squared lengths. The Cauchy–Schwarz bound can prove that all dot products fall inside a single rounding interval. Otherwise the array checks the actual extrema over 125 × 125 valid scores per head. If neither check proves a tie, the full score computation runs. If the transformed mask varies by key, software computes softmax. No input-dependent state is shared between samples.

**Layout copies.** The reshape and transpose callbacks return early after the producer commits a packed result. If it fails, the callbacks use their saved evaluators.

**Final token.** The final slice keeps only token zero. The planner checks that the intervening residual, normalization and feedforward operations act independently on each token. It then evaluates those operations for the selected row alone.

## Hardware

### CPU and memory

`CPU.v` issues one instruction at a time. An ordinary ALU instruction takes four clocks for selection, decode, execution and retirement. The CPU registers partial instruction tag matches, decodes the cache word in parallel with the RAM read and holds each NPU command through completion. Iterative integer multiply and divide leave DSPs available to the NPU.

Both direct-mapped caches have 512 lines of 32 bytes. The index mixes in tag bits to reduce conflicts. The instruction `fence rw,rw` writes back and invalidates the data cache. The instruction `fence.i` also invalidates the instruction cache.

`NPU.v` streams 32-bit AXI bursts of up to 256 words without crossing 4 KiB boundaries. The controller supports four outstanding dense reads, eight for sparse projections and four writes. Alternating buffers overlap tile computation and writeback. A buffer remains busy until the last write response arrives. The command decoder registers the quantization shift before distributing it to the output pipeline. A setup cycle separates command capture from the activation length calculation.

**Timing.** The write controller registers the last beat and empty state of each burst before deciding whether to start another burst. This shortens the path from the transfer counters to the write controls. The bias address check is also registered. In the softmax reduction, the first valid word initializes the maximum and tie count so the comparison logic can operate independently of the row controller.

### Lossless weight streaming

For eligible projections with 512 inputs, each 64 KiB slot contains 128 bias words, a payload length and the encoded weights for 128 outputs. A 14 MiB buffer holds up to 224 slots. A matrix uses its original weights if any tile fails to fit.

The encoder maps signed bytes to unsigned zigzag codes. Two tag bits select five, six or seven payload bits. The first word holds tags for four groups. Each subsequent group supplies tags four groups ahead. `NpuInflate.v` aligns a 28–36 bit group per cycle and recovers four exact weights. The decoder checks that fewer than 32 bits remain after exactly 16,384 groups. The controller checks AXI responses.

### Matrix array and output

`NpuArray.v` broadcasts four weights across 128 rows for up to **512 products per clock**. On 110 rows each DSP multiplies two activations by the same weight. Packing uses y × 2¹⁷ + (x + 128). Flipping the sign bit at the RAM input adds 128. The unpacker corrects a borrow from a negative low product, and the output correction subtracts 128 times the weight sum. The other 18 rows use two-bit digits in logic.

The 28-bit accumulators drain through eight groups of 16 rows. Only the active group shifts during dense output. Register enables stop unused DSP stages and RAM reads. Each eligible V projection also accumulates 125 signed values per channel. A matching uniform probability row can use these sums directly after a successful buffer handoff.

### Feedforward, normalization and softmax

- `NpuFfn.v` keeps an expansion channel if any valid token differs from its zero point. It packs the surviving channels on chip. Two 32 KiB panels alternate between loading and computation. Each panel holds 64 outputs for up to 512 live channels, 32 for up to 1,024 and 16 otherwise. The controller samples service time for 512 words and can bridge gaps of up to two inactive channels to reduce request overhead and discards any inactive weights before computation.
- `NpuNorm.v` fuses eleven residual and LayerNorm operations. A pipelined accumulator reconstructs the six 64-bit term tables as the remaining parameters arrive. Each pass starts a new row of 512 channels every 256 clocks. Integer threshold searches preserve the reference rounding. The projection engine can reuse the normalization memory between commands. Four DSPs multiply the centered operands before rescaling.
- `NpuScores.v` compares two pairs of scores per word and combines their winners and tie counts. A running maximum covers the 125 valid keys. For a softmax difference cutoff of zero, the tie count selects the exact probability for the winning keys. A register beside the score memory captures the final maximum for all four output lanes.

## Design references

[FlashAttention](https://arxiv.org/abs/2205.14135) analyzes attention through memory traffic. [FlightLLM](https://arxiv.org/abs/2401.03868) describes FPGA operator fusion. Here the model’s exact INT8 score mapping allows a simpler reduction for the six shared-row blocks.
