#ifndef PLATFORM_SW_PROJECT_BERT_ATTENTION_H_
#define PLATFORM_SW_PROJECT_BERT_ATTENTION_H_

#include "tensorflow/lite/c/common.h"

namespace tflite {
namespace bert {
// A packed GEMM consumes both following data movement operators only
// after the driver confirms all output rows were written successfully.
void BeginGemm(const TfLiteNode* node);
void EndGemm();
#ifdef __riscv
enum class Batch : uint8_t { Generic, Scores, Values, Shared };
bool ReduceValues(const TfLiteNode& node, const int8_t* values, int8_t* out);
void PlanBatch(const TfLiteNode& node, const TfLiteEvalTensor& lhs,
               const TfLiteEvalTensor& rhs, TfLiteEvalTensor& output, Batch kind);
#endif
uint64_t ScoreLimit(const TfLiteNode& node, const uint8_t* scale,
                    int q_zero, int k_zero, uint32_t* range);
uint32_t UniformRange();
void MarkUniform(int head);
uint8_t UniformHeads();
const int8_t* UniformRow();
bool HasValueSums(const int8_t* values);
bool ContinueGemm(const int8_t* input, bool* resident);
void FinishGemmDma(const int8_t* resident);
const int8_t* CompressedWeights(const int8_t* weights, const int32_t* bias,
                                int rows, int cols);
int GemmLayout();  // 0 regular, 1 V, 2 Q, 3 K, 4 P*V
int8_t* GemmDestination();
void PackedGemmDone();
bool SkipAttentionNode(const TfLiteNode* node);
bool PackedAttentionNode(const TfLiteNode* node);
}  // namespace bert
}  // namespace tflite

#endif  // PLATFORM_SW_PROJECT_BERT_ATTENTION_H_
