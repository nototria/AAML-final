/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/kernels/internal/reference/reduce.h"

#include <algorithm>
#include "bert_attention.h"
#include "bert_norm.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mean.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {

void* InitReduce(TfLiteContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataReduce));
}

TfLiteStatus PrepareMax(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMaxHelper(context, node,
                          static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus PrepareMeanOrSum(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMeanOrSumHelper(context, node,
                                static_cast<OpDataReduce*>(node->user_data));
}

namespace {

constexpr int kWidth = 512;

struct RowMeanData {
  OpDataReduce params;
  int32_t lower_bounds[255];
};

void* InitMean(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(RowMeanData));
}

bool IsRowMean(const TfLiteEvalTensor* input, const OpDataReduce& params) {
  return input->type == kTfLiteInt8 && params.num_axis == 1 &&
         input->dims->size > 0 &&
         input->dims->data[input->dims->size - 1] == kWidth;
}

TfLiteStatus PrepareMean(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_OK(context, PrepareMeanOrSum(context, node));
  auto* data = static_cast<RowMeanData*>(node->user_data);
  const auto& p = data->params;
  if (!IsRowMean(micro::GetEvalInput(context, node, 0), p)) return kTfLiteOk;

  // The reference output is nondecreasing in the signed row sum. Find the
  // first sum producing at least each of -127 ... 127. The comparisons
  // include the reference's intermediate float rounding and its distinct
  // integer-division path when input and output quantization are identical.
  const bool truncate = p.input_zp == p.output_zp && p.input_scale == p.output_scale;
  const float scale = p.input_scale / p.output_scale;
  const float bias = -p.input_zp * scale;
  for (int i = 0; i < 255; ++i) {
    int lo = -128 * kWidth;
    int hi = 127 * kWidth + 1;
    while (lo < hi) {
      int sum = lo + (hi - lo) / 2;
      float mean = static_cast<float>(sum) / kWidth;
      float value = truncate ? sum / kWidth
                             : TfLiteRound(mean * scale + bias) + p.output_zp;
      if (value < i - 127) {
        lo = sum + 1;
      } else {
        hi = sum;
      }
    }
    data->lower_bounds[i] = lo;
  }
  return kTfLiteOk;
}

}  // namespace

const int32_t* bert::MeanLimits(const TfLiteNode& node) {
  return static_cast<const RowMeanData*>(node.user_data)->lower_bounds;
}

TfLiteStatus EvalMean(TfLiteContext* context, TfLiteNode* node) {
  if (bert::SkipAttentionNode(node)) return kTfLiteOk;
  auto* data = static_cast<RowMeanData*>(node->user_data);
  const auto* input = micro::GetEvalInput(context, node, 0);
  const auto* axis = micro::GetEvalInput(context, node, 1);
  if (!IsRowMean(input, data->params) ||
      (axis->data.i32[0] != -1 && axis->data.i32[0] != input->dims->size - 1)) {
    return EvalMeanHelper(context, node, &data->params);
  }

  auto* output = micro::GetEvalOutput(context, node, 0);
  const int rows = micro::GetTensorShape(output).FlatSize();
  auto* sums = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data->params.temp_buffer_idx));
  const int8_t* x = input->data.int8;
  for (int r = 0; r < rows; ++r) {
    int32_t sum = 0;
    for (int c = 0; c < kWidth; ++c) sum += x[r * kWidth + c];
    sums[r] = sum;
  }
  for (int r = 0; r < rows; ++r) {
    const auto* bounds = data->lower_bounds;
    const auto* it = std::upper_bound(bounds, bounds + 255, sums[r]);
    output->data.int8[r] = static_cast<int8_t>(it - bounds - 128);
  }
  return kTfLiteOk;
}

TfLiteStatus EvalMax(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalMaxHelper(context, node, op_data);
}

TfLiteStatus EvalSum(TfLiteContext* context, TfLiteNode* node) {
  return EvalSumHelper(context, node,
                       static_cast<OpDataReduce*>(node->user_data));
}

TfLiteRegistration Register_MEAN() {
  return tflite::micro::RegisterOp(InitMean, PrepareMean, EvalMean);
}

TfLiteRegistration Register_REDUCE_MAX() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMax, EvalMax);
}
/*
TfLiteRegistration Register_SUM() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalSum);
}
*/
TfLiteRegistration Register_SUM() {
  return {/*init=*/InitReduce,
          /*free=*/nullptr,
          /*prepare=*/PrepareMeanOrSum,
          /*invoke=*/EvalSum,
          /*profiling_string=*/nullptr,
          /*builtin_code=*/0,
          /*custom_name=*/nullptr,
          /*version=*/0};
}


}  // namespace tflite
