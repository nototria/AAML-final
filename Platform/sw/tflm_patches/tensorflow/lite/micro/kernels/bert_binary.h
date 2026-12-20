#ifndef TENSORFLOW_LITE_MICRO_KERNELS_BERT_BINARY_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_BERT_BINARY_H_

#include "bert_attention.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"
#ifdef __riscv
#include "bert_npu.h"
#endif

namespace tflite {
namespace bert {

bool ConstantSub(const TfLiteNode& node, int8_t lhs, uint8_t* value);

// The op's original Prepare and Eval functions use the first member directly.
template <typename Params>
struct BinaryData {
  Params params;
  uint8_t* table;
  bool scalar;
};

template <typename Params>
void* InitBinary(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(BinaryData<Params>));
}

// Use the original quantized operation for every possible pair of raw bytes.
// A scalar constant needs only a single row. In LayerNorm, put the per-row
// mean in the high byte so each squared difference row uses 256 adjacent bytes.
template <typename Params, typename Function>
TfLiteStatus PrepareBinary(TfLiteContext* context, TfLiteNode* node,
                           Function operation, bool swap = false) {
  auto* data = static_cast<BinaryData<Params>*>(node->user_data);
  data->table = nullptr;
  const auto* output = micro::GetEvalOutput(context, node, 0);
  int size = micro::GetTensorShape(output).FlatSize();
  const auto* right = micro::GetEvalInput(context, node, 1);
  data->scalar = false;
  if (!swap && micro::GetTensorShape(right).FlatSize() == 1) {
    auto* micro_context = GetMicroContext(context);
    auto* tensor = micro_context->AllocateTempInputTensor(node, 1);
    TF_LITE_ENSURE(context, tensor != nullptr);
    data->scalar = IsConstantTensor(tensor);
    micro_context->DeallocateTempTfLiteTensor(tensor);
  }
  if (!data->scalar && (size < 512 || !right->dims->size ||
                        !micro::GetEvalInput(context, node, 0)->dims->size)) {
    return kTfLiteOk;
  }
#ifdef __riscv
  // The fused LayerNorm computes its 512-channel products and sums
  // directly. Skip the full 256 by 256 table for these operations.
  // EvalBinary returns false on a null table and uses the original
  // kernels if hardware declines the command. Preserve square tables.
  if (!swap && !data->scalar && size == 125 * 512) return kTfLiteOk;
#endif
  const int rows = data->scalar ? 1 : 256;
  data->table = static_cast<uint8_t*>(
      context->AllocatePersistentBuffer(context, rows * 256));
  TF_LITE_ENSURE(context, data->table != nullptr);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < 256; ++j) {
      int8_t left_byte = swap || data->scalar ? j : i;
      int8_t right_byte = data->scalar ? right->data.int8[0] : swap ? i : j;
      data->table[i * 256 + j] = operation(left_byte, right_byte);
    }
  }
  return kTfLiteOk;
}

enum BinaryMode {
  kElementwise = 0,
  kRowMatrix = 1,
  kRowChannel = 2,
  kChannelMatrix = 3,
  kMatrixChannel = 4,
};

inline bool EvalTable(const uint8_t* table, const TfLiteEvalTensor* input1,
                      const TfLiteEvalTensor* input2, TfLiteEvalTensor* output,
                      bool scalar) {
  if (table == nullptr) return false;
  const auto* a = input1->data.uint8;
  const auto* b = input2->data.uint8;
  auto* out = output->data.uint8;
  const int size = micro::GetTensorShape(output).FlatSize();
  const int n = micro::GetTensorShape(input1).FlatSize();
  if (scalar) {
    if (n != size) return false;
    for (int i = 0; i < size; ++i) out[i] = table[a[i]];
    return true;
  }

  const int width = output->dims->data[output->dims->size - 1];
  const int rows = size / width;
  const int m = micro::GetTensorShape(input2).FlatSize();
  const int width_a = input1->dims->data[input1->dims->size - 1];
  const int width_b = input2->dims->data[input2->dims->size - 1];
  BinaryMode mode;
  if (n == size && m == size) {
    mode = kElementwise;
  } else if (n == rows && width_a == 1 && m == size) {
    mode = kRowMatrix;
  } else if (n == rows && width_a == 1 && m == width && width_b == width) {
    mode = kRowChannel;
  } else if (n == width && width_a == width && m == size) {
    mode = kChannelMatrix;
  } else if (n == size && m == width && width_b == width) {
    mode = kMatrixChannel;
  } else {
    return false;
  }
  for (int r = 0; r < rows; ++r) {
    if (mode == kRowMatrix || mode == kRowChannel) {
      const uint8_t* lookup = table + (a[r] << 8);
      for (int c = 0; c < width; ++c) out[c] = lookup[b[c]];
    } else {
      for (int c = 0; c < width; ++c) out[c] = table[(a[c] << 8) | b[c]];
    }
    if (mode == kElementwise || mode == kMatrixChannel) a += width;
    if (mode != kRowChannel && mode != kMatrixChannel) b += width;
    out += width;
  }
  return true;
}

template <typename Params>
bool EvalBinary(TfLiteNode* node, const TfLiteEvalTensor* input1,
                const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  if (output->type != kTfLiteInt8) return false;
  const auto* data = static_cast<BinaryData<Params>*>(node->user_data);
  return EvalTable(data->table, input1, input2, output, data->scalar);
}

}  // namespace bert
}  // namespace tflite
#endif  // TENSORFLOW_LITE_MICRO_KERNELS_BERT_BINARY_H_
