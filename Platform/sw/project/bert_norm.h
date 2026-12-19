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

// Word layout consumed by the LayerNorm DMA. All byte indices use the raw
// INT8 bit pattern. Thresholds compare against signed sums of 512 elements.
// DMA starts at first_square * 256 bytes. mean_row and inverse index the
// packed square and gain tables respectively.
struct alignas(32) NormDescriptor {
  uint8_t square[256 * 256];
  uint8_t gain[128][64];
  int64_t terms[6][256];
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
static_assert(sizeof(NormDescriptor) == 22408 * 4, "LayerNorm descriptor size");

}  // namespace bert
}  // namespace tflite

#endif  // PLATFORM_SW_PROJECT_BERT_NORM_H_
