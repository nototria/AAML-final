#ifndef PLATFORM_SW_PROJECT_BERT_NORM_H_
#define PLATFORM_SW_PROJECT_BERT_NORM_H_

#include "tensorflow/lite/c/common.h"

namespace tflite {
namespace bert {

bool GatherNorm(TfLiteContext* ctx, TfLiteNode* node);

// Tables produced by the corresponding kernels during Prepare.
const int32_t* MeanLimits(const TfLiteNode& node);
const uint8_t* SquaredDifferenceTable(const TfLiteNode& node);
const int8_t* InverseRootTable(const TfLiteNode& node);

// During DMA the first two 256-byte slots contain six records. For
// monotonically increasing signed input codes, selector[i] chooses
// one of the two exact differences from entry i-1 to entry i.
struct NormSeries {
  uint32_t selector[8];
  uint32_t reserved[2];
  int64_t first;
  int64_t delta[2];
};
static_assert(sizeof(NormSeries) == 64, "LayerNorm table record");

// From first_square to the end, DMA streams the record header, live
// square rows, live gain rows, and fixed parameters. The FPGA writes
// the last 8 KiB of square to both the square and gain memories.
// Unused gain slots can therefore hold more square rows.
struct alignas(32) NormDescriptor {
  uint8_t square[256 * 256];
  int32_t limits[2][256];
  uint8_t channel[512];
  uint8_t beta[512];
  uint8_t inverse[256];
  uint8_t mean_row[256];
  uint32_t mul[2][2];
  int8_t zero[4];
  uint32_t first_square;
  uint32_t reserved[2];
};
static_assert(sizeof(NormDescriptor) == 17288 * 4, "LayerNorm descriptor size");

}  // namespace bert
}  // namespace tflite

#endif  // PLATFORM_SW_PROJECT_BERT_NORM_H_
