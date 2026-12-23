# Team 14 · BERT-Medium accelerator

This experimental branch runs INT8 BERT-Medium at **155 MHz** on the Arty A7-100T. Five public inputs took **206.181 ms** in total. The experiment missed the 100 ms target.

## Build and evaluate

Use Vivado and the RISC-V bare-metal toolchain on the path. The board measurements used Vivado 2025.1 and GCC 10.1.

```sh
cd Platform
make prog && make run
```

Select **t** for all five inputs. For the CPU tests, select **l**, then **a**.

`Platform/sw/project.mk` selects the supplied `bert_medium_int8.tflite`, the `bert_stream_fe` profile and an 11,000,000-byte tensor arena. It enables link-time optimization for the TFLM interpreter, kernels and project planner. Newlib Nano includes floating-point printing. The startup zero-fill range covers `.sbss` so that successive uploads start with a fresh allocator.

## Evaluation

The board passed both output checks for each input and all 32 CPU checks. Times cover Invoke, including memory stalls. Upload and one-time preparation are outside the interval.

| Public case | Cycles | Time (ms) |
| --- | ---: | ---: |
| 0 | 6,295,915 | 40.619 |
| 1 | 6,051,034 | 39.039 |
| 2 | 6,349,461 | 40.964 |
| 3 | 6,537,067 | 42.175 |
| 4 | 6,724,527 | 43.384 |
| **Total** | **31,958,004** | **206.181** |

The table shows the slower of two uploads. The other took 31,952,488 cycles (206.145 ms).

| Implementation | Clock | Total cycles | Five inputs |
| --- | ---: | ---: | ---: |
| Supplied software baseline | 65 MHz | 263,170,316,212 | 4,048,774.096 ms |
| Main (`b0396f4`) | 170 MHz | 30,975,366 | 182.208 ms |
| Experiment | 155 MHz | 31,958,004 | 206.181 ms |

The experiment took 13.16% longer than main. At 155 MHz, main’s cycle count would take 199.841 ms. The extra 982,638 cycles account for the remaining 6.340 ms. The measurements do not isolate the contribution of each change.

### Routed design

| Resource | Used | Available | Utilization |
| --- | ---: | ---: | ---: |
| Slice LUTs | 48,591 | 63,400 | 76.64% |
| Slice Registers | 71,721 | 126,800 | 56.56% |
| Block RAM Tile | 127 | 135 | 94.07% |
| DSPs | 239 | 240 | 99.58% |

The complete SoC has +0.177 ns setup slack, +0.010 ns hold slack and +0.206 ns pulse-width slack. The CPU and the entire NPU use the same platform clock.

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

### Work during Invoke

The kernels read the current activation addresses and check alignment and buffer ownership. A successful NPU command can leave its result on chip for a compatible consumer. CPU access requires a cache handoff. Failed fused operations fall back to the original kernels using preserved inputs.

**Attention.** The planner evaluates the score multiplier over all 256 possible INT8 input values. In six blocks every value maps to the same score, so the Q and K projections and Q × Kᵀ cannot affect the result. The planner also evaluates the mask arithmetic over its full quantized domain. For this model the mask term is constant. All queries in each of those six blocks share a probability row, and each head still computes its own product with V.

In the other two blocks, `NpuBound.v` accumulates squared lengths. The Cauchy–Schwarz bound can prove that all dot products fall inside a single rounding interval. Otherwise the array checks the actual extrema over 125 × 125 valid scores per head. If neither check proves a tie, the full score computation runs. If the transformed mask varies by key, software computes softmax. No input-dependent state is shared between samples.

**Final token.** The final slice keeps only token zero. The planner checks that the intervening residual, normalization and feedforward operations act independently on each token. It then evaluates those operations for the selected row alone.

## Hardware

### CPU and memory

`CPU.v` issues one instruction at a time. An ordinary ALU instruction takes four clocks for selection, decode, execution and retirement. The CPU registers partial instruction tag matches, decodes the cache word in parallel with the RAM read and waits for the NPU to acknowledge each custom instruction. Iterative integer multiply and divide leave DSPs available to the NPU.

Both direct-mapped caches have 512 lines of 32 bytes. The index mixes in tag bits to reduce conflicts. The instruction `fence rw,rw` writes back and invalidates the data cache. The instruction `fence.i` also invalidates the instruction cache.

`NPU.v` streams 32-bit AXI bursts of up to 256 words without crossing 4 KiB boundaries. The controller supports four outstanding dense reads, eight for sparse projections and four writes. Alternating buffers overlap tile computation and writeback. A buffer remains busy until the last write response arrives. The command decoder registers the quantization shift before distributing it to the output pipeline. A setup cycle separates command capture from the activation length calculation.

### Lossless weight streaming

For eligible projections with 512 inputs, each 64 KiB slot contains 128 bias words, a payload length and the encoded weights. A 14 MiB buffer holds up to 224 slots. If any tile fails to fit, the matrix keeps its original layout.

The encoder maps signed bytes to unsigned zigzag codes. Two tag bits select five, six or seven payload bits. The first word holds tags for four groups. Each subsequent group supplies tags four groups ahead. `NpuInflate.v` recovers four exact weights from a 28–36 bit group each cycle. It checks that fewer than 32 padding bits remain after 16,384 groups in a full tile or 15,872 in a split tile.

### Single-row projections

During Prepare, the planner splits 512-input projections with one row and symmetric weights. During Invoke, both ordinary projections (layout 0) and fused feedforward expansions (layout 5) can use the split. For each tile, the NPU reads 124 compressed columns. The CPU loads the last four columns from the original model through ordinary load instructions. Both streams share DDR bandwidth.

| CUSTOM-0 function | Operation |
| --- | --- |
| 12 with bit 25 in rs1 | Launch a split projection and release the CPU |
| 17 | Set the next column bias and wait for the input vector |
| 18 | Send eight weights from two CPU registers |
| 19 | Wait for all results and write responses, then report any transfer error |

`NpuSplit.v` sends the two streams to separate `NpuGemv.v` pipelines. Each caches the same 512-byte vector and multiplies four signed weights per valid clock using logic. A 64-entry buffer holds CPU-fed results. They follow the other 124 columns through the shared requantizer in their original order. The CPU waits for command 19 before using the output.

### Matrix array and output

`NpuArray.v` broadcasts four weights across 128 rows for up to **512 products per clock**. It stores every activation as x + 128. On 110 rows each DSP multiplies two packed bytes by the same weight. Packing places the second byte at bit 16. The low product borrows from the high product exactly when its activation is nonzero and its weight is negative. A common correction restores the activation offset. The other 18 rows use two-bit digits in logic.

In the second feedforward projection, the activation zero point is −128. A token can therefore hold its accumulator on any all-zero four-byte group after initialization. Each DSP also holds a zero product across consecutive empty pairs. These enables reduce register updates. A shared weight still takes a cycle whenever another token needs it.

The 28-bit accumulators drain through eight groups of 16 rows. Only the active group shifts during dense output. Register enables stop unused DSP stages and RAM reads. Each eligible V projection also accumulates 125 signed values per channel. A matching uniform probability row can use these sums directly after a successful buffer handoff.

### Feedforward, normalization and softmax

- `NpuFfn.v` keeps an expansion channel if any valid token differs from its zero point. It packs the surviving channels on chip. Two 32 KiB panels alternate between loading and computation. Panels hold 64 outputs through 512 live channels, 32 through 1,024 and 16 above that. For multiple tokens with at most 256 live channels, the engine starts a 32-output panel early. For 16- and 32-output panels, the first 512 returned words guide how many gaps to bridge between reads. The panel drops inactive weights before computation.
- `NpuNorm.v` fuses eleven residual and LayerNorm operations. Each pass starts a new row of 512 channels every 256 clocks. Integer threshold searches preserve the reference rounding. The projection engine can reuse the normalization memory between commands. Four DSPs multiply the centered operands before rescaling. The controller queues parameters, embeddings and residual reads in order. It can request the next eight rows while the current bank runs, once earlier writes have drained.
- `NpuScores.v` compares two pairs of scores per word and combines their winners and tie counts. A running maximum covers the 125 valid keys. For a softmax difference cutoff of zero, the tie count selects the exact probability for the winning keys. A register beside the score memory captures the final maximum for all four output lanes.
