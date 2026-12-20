#ifndef PLATFORM_SW_PROJECT_BERT_NPU_H_
#define PLATFORM_SW_PROJECT_BERT_NPU_H_

#include <stdint.h>
#include <string.h>

#include "bert_attention.h"
#include "bert_norm.h"
#include "cfu.h"
#include "tensorflow/lite/kernels/internal/types.h"

// CUSTOM-0 commands are blocking. The CPU's fence rw,rw cleans dirty data
// to DDR and invalidates the D-cache before the NPU takes ownership. No CPU
// accesses to tensors are issued until the last AXI write response arrives.
inline void BertOperands(const void* a, const void* b, void* out,
                         const void* params, bool chained = false) {
  cfu_op0_hw(8, a, b);
  cfu_op0_hw(9, out, params);
  if (!chained) __asm__ volatile("fence rw,rw" ::: "memory");
}

inline bool BertAligned(const void* a, const void* b, const void* c,
                        const void* d) {
  return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
           reinterpret_cast<uintptr_t>(c) | reinterpret_cast<uintptr_t>(d)) &
          3) == 0;
}

inline bool BertNorm(const int8_t* a, const int8_t* b, int8_t* out,
                     const tflite::bert::NormDescriptor* descriptor,
                     bool broadcast, const int32_t* ids = nullptr,
                     bool owned = false, bool single = false) {
  if (!BertAligned(a, b, out, descriptor)) return false;
  if (ids) {
    for (int i = 0; i < 125; ++i) {
      if (uint32_t(ids[i]) >= 30522) return false;
      cfu_op0_hw(14, i, ids[i]);
    }
  }
  const uint32_t first = descriptor->first_square;
  BertOperands(a, b, out, descriptor->square + first * 256, owned);
  return cfu_op0_hw(13, single ? 4 : ids ? 2 : int(broadcast), first) == 0;
}

inline bool BertScores(const uint8_t* input, const int8_t* lookup,
                       int8_t* output, uint8_t skip, bool owned) {
  if (!BertAligned(input, lookup, output, nullptr)) return false;
  BertOperands(input, lookup, output, nullptr, owned);
  return cfu_op0_hw(15, skip, 0) == 0;
}

inline bool BertGemm(const tflite::FullyConnectedParams& p, int rows, int depth,
                     int cols, const int8_t* a, const int8_t* weights,
                     const int32_t* bias, int8_t* out, int layout = 0,
                     bool chained = false, bool repeat_pv = false,
                     uint32_t range = 0, int head = 0, bool sum_v = false) {
  bool resident;
  bool owned = tflite::bert::ContinueGemm(sum_v ? weights : a, &resident);
  // Only the immediately preceding successful packed V projection can
  // hand off this exact weight buffer. Otherwise run the original heads.
  if (sum_v && (!resident || layout != 0 || rows != 1 || depth != 128 ||
                cols != 512 || bias || p.weights_offset < -127 ||
                p.weights_offset > 128)) return false;
  if (rows < 1 || rows > 128 || depth < 64 || depth > 2048 || depth % 4 ||
      cols < 1 || cols > 2048 || p.output_shift > 0 || p.output_shift < -31)
    return false;

  if ((layout >= 1 && layout <= 3 && (rows != 125 || cols != 512)) ||
      (layout == 4 && cols != 64))
    return false;

  // Only Q*K^T (125 columns) and the two-logit classifier have short words.
  // Pad complete weight rows and compact the result after DMA. The extra
  // columns never contribute to valid outputs. The interpreter is serial.
  alignas(32) static int8_t padded_weights[128 * 64];
  alignas(32) static int8_t padded_result[128 * 128];
  int width = (cols + 3) & ~3;
  int8_t* dest = out;
  if (width != cols) {
    if (bias || width > 128 || width * depth > int(sizeof(padded_weights)))
      return false;
    memcpy(padded_weights, weights, cols * depth);
    weights = padded_weights;
    dest = padded_result;
    owned = false;
    chained = false;
  }
  if (!BertAligned(a, weights, dest, bias)) return false;
  unsigned offsets = uint8_t(p.input_offset) |
                     (uint8_t(p.weights_offset) << 8) |
                     (uint8_t(p.output_offset) << 16);
  unsigned limits = -p.output_shift | (uint8_t(p.quantized_activation_min) << 8) |
                    (uint8_t(p.quantized_activation_max) << 16);
  if (!chained) {
    cfu_op0_hw(10, offsets, p.output_multiplier);
    cfu_op0_hw(11, limits, layout);
  }
  uint32_t shape = (rows << 16) | depth;
  if (depth == 512 && (cols == 512 || cols == 2048)) {
    if (const auto* packed = tflite::bert::CompressedWeights(weights, bias, rows, cols)) {
      weights = packed;
      shape |= 1u << 24;
    }
  }
  BertOperands(a, weights, dest, bias, chained || owned);
  // The on-chip copy is a full LayerNorm result. Its only consumers
  // are the next packed projection or expansion, and Q directly after K.
  const bool full = rows == 125 && depth == 512;
  const bool reuse = owned && resident && full &&
                     ((layout >= 1 && layout <= 3) || layout == 5);
  // For layout 6, bits 16 and 17 advertise the 32- and 64-output copies.
  // The score range uses these bits only for layout 0.
  const uint32_t config = width | (int(repeat_pv) << 12) |
                          (int(reuse) << 14) | (int(sum_v) << 15) |
                          (layout == 6 ? 3u << 16 : 0u) | range;
  uint32_t result = cfu_op0_hw(12, shape, config);
  if (range && result == 2) {
    // The whole Q*K tile was tied. No score bytes were written.
    tflite::bert::MarkUniform(head);
  } else if (result != 0) {
    return false;
  }
  if (dest == out) {
    tflite::bert::FinishGemmDma(layout == 1 ? dest :
                                full && layout == 3 ? a : nullptr);
  } else {
    for (int r = 0; r < rows; ++r)
      memcpy(out + r * cols, dest + r * width, cols);
  }
  return true;
}
#endif  // PLATFORM_SW_PROJECT_BERT_NPU_H_
