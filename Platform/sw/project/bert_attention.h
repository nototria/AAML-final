#ifndef PLATFORM_SW_PROJECT_BERT_ATTENTION_H_
#define PLATFORM_SW_PROJECT_BERT_ATTENTION_H_

#include "tensorflow/lite/c/common.h"

namespace tflite {
namespace bert {
// A packed GEMM consumes both following data movement operators only
// after the driver confirms all output rows were written successfully.
void BeginGemm(const TfLiteNode* node);
void EndGemm();
bool ContinueGemm();
void FinishGemmDma();
int GemmLayout();  // 0 regular, 1 V, 2 Q, 3 K, 4 P*V
int8_t* GemmDestination();
void PackedGemmDone();
bool SkipAttentionNode(const TfLiteNode* node);
bool PackedAttentionNode(const TfLiteNode* node);
}  // namespace bert
}  // namespace tflite

#endif  // PLATFORM_SW_PROJECT_BERT_ATTENTION_H_
