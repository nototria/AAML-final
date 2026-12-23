# Team 14 · BERT-Medium accelerator

The Arty A7-100T runs the original INT8 BERT-Medium model at **175 MHz**. The five public inputs took **170.740 ms** in total.

## Build and evaluate

Use Vivado and the RISC-V bare-metal toolchain on the path. The board measurements used Vivado 2025.1 and GCC 10.1.

```sh
cd Platform
make prog && make run
```

Select **t** for all five inputs. For the CPU tests, select **l**, then **a**.

`Platform/sw/project.mk` selects the supplied `bert_medium_int8.tflite`, the `bert_stream_fe` profile and an 11,000,000-byte tensor arena. It uses a single link-time optimization partition for the TFLM interpreter, kernels and project planner. Newlib Nano includes floating-point printing. The startup zero-fill range covers `.sbss` so that successive uploads start with a fresh allocator.

## Evaluation

We uploaded the application three times and ran the five public inputs 5, 5 and 10 times respectively. The last upload used a clean build from a fresh clone. All 100 classifications matched the reference, and all 200 scores were within tolerance. All 32 CPU checks passed after each batch.

The table shows the slowest of 20 runs. Each run sums the five Invoke cycle counts, including stalls. This excludes the upload and one-time preparation.

| Public case | Cycles | Time (ms) |
| --- | ---: | ---: |
| 0 | 5,897,884 | 33.702 |
| 1 | 5,601,408 | 32.008 |
| 2 | 5,938,816 | 33.936 |
| 3 | 6,122,091 | 34.983 |
| 4 | 6,319,314 | 36.110 |
| **Total** | **29,879,513** | **170.740** |

Five-input latency ranged from 170.581 to 170.740 ms, with a mean of 170.655 ms. Each batch used one uninterrupted serial connection. A previous design lost its USB connection on its third consecutive run. The cause is unconfirmed.

In CPU and NPU simulation, both output logits matched reference TFLM bit for bit on 155 additional inputs under randomized AXI stalls. These included empty, alternating and random masks, along with boundary token IDs and mask lengths. The extra cases are separate from the timed board runs.

### Clock and latency

| Implementation | Clock | Total cycles | Five inputs |
| --- | ---: | ---: | ---: |
| Software baseline from the specification | 65 MHz | 263,170,316,212 | 4,048,774.096 ms |
| Previous experiment (`508ae2b`) | 155 MHz | 31,958,004 | 206.181 ms |
| Previous design (`b0396f4`) | 170 MHz | 30,975,366 | 182.208 ms |
| Final design | 175 MHz | 29,879,513 | 170.740 ms |

The speedup over the supplied software baseline is **23,713×**. Total time fell by 6.29% from the previous 170 MHz design. Both the CPU and NPU use the same clock.

### Routed design

| Resource | Used | Available | Utilization |
| --- | ---: | ---: | ---: |
| Slice LUTs | 45,683 | 63,400 | 72.06% |
| Slice Registers | 64,232 | 126,800 | 50.66% |
| Block RAM Tile | 126.5 | 135 | 93.70% |
| DSPs | 240 | 240 | 100.00% |

Post-route slack was +0.018 ns for setup, +0.009 ns for hold and +0.206 ns for pulse width. The table covers the complete SoC on the XC7A100T-CSG324-1.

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

`NPU.v` streams 32-bit AXI bursts of up to 256 words without crossing 4 KiB boundaries. The controller tracks up to four outstanding dense reads, eight sparse reads and four writes. The interconnect can apply backpressure. Alternating buffers overlap tile computation and writeback. A buffer remains busy until the last write response arrives. The command decoder registers the quantization shift before distributing it to the output pipeline. A setup cycle separates command capture from the activation length calculation.

**Timing.** The write controller registers the last beat and empty state of each burst before deciding whether to start another burst. This shortens the path from the transfer counters to the write controls. The controller also registers the bias address check, output stride and normalization group boundary before use. In the softmax reduction, the first valid word initializes the maximum and tie count so the comparison logic can operate independently of the row controller.

### Lossless weight streaming

For eligible projections with 512 inputs, each 64 KiB slot contains 128 bias words, a payload length and the encoded weights for 128 outputs. A 14 MiB buffer holds up to 224 slots. A matrix uses its original weights if any tile fails to fit.

The encoder maps signed bytes to unsigned zigzag codes. Two tag bits select five, six or seven payload bits. The first word holds tags for four groups. Each subsequent group supplies tags four groups ahead. `NpuInflate.v` aligns a 28–36 bit group per cycle and recovers four exact weights. The decoder checks that fewer than 32 bits remain after exactly 16,384 groups. The controller checks AXI responses.

### Matrix array and output

`NpuArray.v` streams four weights per clock across 128 rows for up to **512 products per clock**. On 110 rows each DSP multiplies two activations by the same weight. Packing uses y × 2¹⁷ + (x + 128). Flipping the sign bit at the RAM input adds 128. The unpacker corrects a borrow from a negative low product, and the output correction subtracts 128 times the weight sum. The other 18 rows use two-bit digits in logic.

Eight groups of 16 rows start one clock apart. The weights, read addresses and control signals move through the same pipeline. Each group captures its 28-bit results before its turn to drain, so only 16 rows capture per clock and the output schedule stays the same. Only the active group shifts during dense output. Register enables stop idle DSP stages and unused FFN memory reads. Local V sums and packed FFN activations bypass the output tile memory.

With the same firmware and memory stall pattern, CPU and NPU simulation took 30,471,929 Invoke cycles for five inputs on both this design and the previous 175 MHz version. Across 3,350 array signals with matching names and widths, the peak number of bit transitions in one cycle fell from 30,348 to 25,271 (16.7%). The busiest 1 ms window changed by less than 0.01%. This comparison measures RTL switching activity only. We did not measure board current.

**Uniform attention.** Each eligible V projection also accumulates 125 signed values per channel. A matching uniform probability row can use these sums directly after a successful buffer handoff.

### Feedforward, normalization and softmax

- `NpuFfn.v` keeps an expansion channel if any valid token differs from its zero point. It packs the surviving channels on chip. Two 32 KiB panels alternate between loading and computation. Each panel holds 64 outputs for up to 512 live channels, 32 for up to 1,024 and 16 otherwise. The controller samples service time for 512 words and can bridge gaps of up to two inactive channels to reduce request overhead and discards any inactive weights before computation.
- `NpuNorm.v` fuses eleven residual and LayerNorm operations. A pipelined accumulator reconstructs the six 64-bit term tables as the remaining parameters arrive. Each pass starts a new row of 512 channels every 256 clocks. Integer threshold searches preserve the reference rounding. The projection engine can reuse the normalization memory between commands. Four DSPs multiply the centered operands before rescaling.
- `NpuScores.v` compares two pairs of scores per word and combines their winners and tie counts. A running maximum covers the 125 valid keys. For a softmax difference cutoff of zero, the tie count selects the exact probability for the winning keys. A register beside the score memory captures the final maximum for all four output lanes.

## Design references

[FlashAttention](https://arxiv.org/abs/2205.14135) analyzes attention through memory traffic. [FlightLLM](https://arxiv.org/abs/2401.03868) describes FPGA operator fusion. Here the model’s exact INT8 score mapping allows a simpler reduction for the six shared-row blocks.
