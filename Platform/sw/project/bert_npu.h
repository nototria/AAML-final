#ifndef PLATFORM_SW_PROJECT_BERT_NPU_H_
#define PLATFORM_SW_PROJECT_BERT_NPU_H_

#include <stdint.h>
#include <string.h>

#include "bert_attention.h"
#include "cfu.h"
#include "tensorflow/lite/kernels/internal/types.h"

// CUSTOM-0 commands are blocking. The CPU's fence.i walk cleans dirty lines
// to DDR and drops both clean ways before the NPU takes ownership. No CPU
// accesses to tensors are issued until the last AXI write response arrives.
inline void BertOperands(const void* a, const void* b, void* out,
                         const void* params) {
  cfu_op0_hw(8, a, b);
  cfu_op0_hw(9, out, params);
  __asm__ volatile(".word 0x0000100f" ::: "memory");
}

inline bool BertAligned(const void* a, const void* b, const void* c,
                        const void* d) {
  return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
           reinterpret_cast<uintptr_t>(c) | reinterpret_cast<uintptr_t>(d)) &
          3) == 0;
}

inline bool BertTable(const uint8_t* table, const uint8_t* a, const uint8_t* b,
                      uint8_t* out, int mode, int rows) {
  if (rows != 125 || mode < 0 || mode > 3 || !BertAligned(a, b, out, table))
    return false;
  BertOperands(a, b, out, table);
  return cfu_op0_hw(13, mode, 0) == 0;
}

inline bool BertScores(const uint8_t* input, const int8_t* lookup,
                       int8_t* output) {
  if (!BertAligned(input, lookup, output, nullptr)) return false;
  BertOperands(input, lookup, output, nullptr);
  return cfu_op0_hw(15, 0, 0) == 0;
}

inline bool BertRowSums(const int8_t* input, int32_t* sums, int rows) {
  if (rows != 125 || !BertAligned(input, sums, nullptr, nullptr)) return false;
  BertOperands(input, nullptr, sums, nullptr);
  return cfu_op0_hw(14, 0, 0) == 0;
}

inline bool BertGemm(const tflite::FullyConnectedParams& p, int rows, int depth,
                     int cols, const int8_t* a, const int8_t* weights,
                     const int32_t* bias, int8_t* out, int layout = 0) {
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
  }
  if (!BertAligned(a, weights, dest, bias)) return false;
  unsigned offsets = uint8_t(p.input_offset) |
                     (uint8_t(p.weights_offset) << 8) |
                     (uint8_t(p.output_offset) << 16);
  unsigned limits = -p.output_shift | (uint8_t(p.quantized_activation_min) << 8) |
                    (uint8_t(p.quantized_activation_max) << 16);
  cfu_op0_hw(10, offsets, p.output_multiplier);
  cfu_op0_hw(11, limits, layout);
  BertOperands(a, weights, dest, bias);
  if (cfu_op0_hw(12, (rows << 16) | depth, width) != 0) return false;
  if (dest != out) {
    for (int r = 0; r < rows; ++r)
      memcpy(out + r * cols, dest + r * width, cols);
  }
  return true;
}
#endif  // PLATFORM_SW_PROJECT_BERT_NPU_H_
