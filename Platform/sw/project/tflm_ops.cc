#include "tflm_ops.h"

#include <algorithm>
#include <cstring>

#include "bert_attention.h"
#include "bert_norm.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#ifdef __riscv
#include "tensorflow/lite/kernels/internal/reference/fully_connected.h"
#endif
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/bert_binary.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/mul.h"

// The model object is generated in parallel with this translation unit.
extern "C" const uint8_t g_model[];

namespace {
using namespace tflite;

constexpr int kTokens = 125;
constexpr int kMaxTensors = 512;
struct WeightStream;
struct FfnRun;
struct NormRun;
struct HeadPlan {
  const TfLiteEvalTensor* mask;
  uint64_t limit;
  uint32_t range;
  int q, k;
  bool uniform;
  uint8_t skip;
};
// Keep the fields used by every GEMM together in one cache line. The
// remaining fields describe graph structure and score transformations.
struct alignas(32) TensorPlan {
  NormRun* norm;
  FfnRun* ffn;
  TensorPlan* next;
  const WeightStream* stream;
  const TfLiteNode* shared_product;
  HeadPlan* heads;
  uint16_t first_copy;
  uint16_t second_copy;
  uint8_t layout;
  bool skip;
  bool fill;
  bool packed;
  int8_t value;
  int last_reader;
  int consumers;
  const int8_t* mask_scores;
  const int8_t* fixed_scores;
  const NodeAndRegistration* fused;
};
TensorPlan plan[kMaxTensors];
TensorPlan* active_gemm;
TensorPlan* dma_next;
const int8_t* dma_resident;

// The lifetime of K and Q ends at Q*K. Their buffers can then hold V and
// P*V respectively. Keep these separate from arena-managed activations,
// since direct NPU writes start before the corresponding transpose node.
alignas(32) int8_t kv[8 * 128 * 64], qp[8 * 128 * 64];

int8_t* PackedBuffer(int layout) { return (layout & 1) ? kv : qp; }

const TfLiteNode* cls_residual;
TfLiteRegistration fc, add, mul, softmax;
int8_t probability[kTokens + 1];
alignas(32) int8_t uniform_row[128], masked_row[128];
// Fused MUL + ADD + ADD writes scores directly here for the immediately
// following softmax. One workspace suffices for the serial interpreter.
alignas(32) int8_t scores[8 * kTokens * kTokens];
#ifdef __riscv
// Direct output must not alias the input of the earlier MUL node.
alignas(32) int8_t probabilities[8 * kTokens * 128];
#endif

template <typename Params>
const bert::BinaryData<Params>& Data(const NodeAndRegistration& op) {
  return *static_cast<const bert::BinaryData<Params>*>(op.node.user_data);
}

int Output(const TfLiteNode& node) { return node.outputs->data[0]; }

bool HasShape(const TfLiteEvalTensor& t, std::initializer_list<int> shape) {
  return t.dims->size == static_cast<int>(shape.size()) &&
         std::equal(shape.begin(), shape.end(), t.dims->data);
}

// Match the quantized BERT block by its dataflow. A tensor whose only reader
// is in this chain can safely be omitted or stored as a single query row.
struct Block {
  NodeAndRegistration* ops;
  TfLiteEvalTensor* tensors;

  int Code(int i) const { return ops[i].registration->builtin_code; }
  int Out(int i) const { return Output(ops[i].node); }
  int In(int i, int j = 0) const { return ops[i].node.inputs->data[j]; }
  TfLiteEvalTensor& Tensor(int i) const { return tensors[Out(i)]; }

  bool IsAttention() const {
    static const int kinds[] = {
        BuiltinOperator_FULLY_CONNECTED, BuiltinOperator_RESHAPE,
        BuiltinOperator_TRANSPOSE, BuiltinOperator_FULLY_CONNECTED,
        BuiltinOperator_RESHAPE, BuiltinOperator_TRANSPOSE,
        BuiltinOperator_BATCH_MATMUL, BuiltinOperator_MUL,
        BuiltinOperator_ADD, BuiltinOperator_ADD, BuiltinOperator_SOFTMAX,
        BuiltinOperator_FULLY_CONNECTED, BuiltinOperator_RESHAPE,
        BuiltinOperator_TRANSPOSE, BuiltinOperator_BATCH_MATMUL,
        BuiltinOperator_TRANSPOSE, BuiltinOperator_RESHAPE,
        BuiltinOperator_FULLY_CONNECTED, BuiltinOperator_ADD};
    for (int i = 0; i <= 18; ++i) {
      if (Code(i) != kinds[i] || Tensor(i).type != kTfLiteInt8) return false;
      if (i < 18 && plan[Out(i)].consumers != 1) return false;
      if (i && i != 3 && i != 11 && i != 14 && In(i) != Out(i - 1))
        return false;
    }
    if (In(6, 1) != Out(2) || In(14) != Out(10) || In(14, 1) != Out(13))
      return false;
    const auto& scale = tensors[In(7, 1)];
    const auto& perm = tensors[In(15, 1)];
    const auto& pv = *static_cast<TfLiteBatchMatMulParams*>(ops[14].node.builtin_data);
    if (pv.adj_x || pv.adj_y || scale.type != kTfLiteInt8 ||
        scale.data.int8 == nullptr || !HasShape(scale, {}) ||
        !HasShape(tensors[In(8, 1)], {1, 1, 1, kTokens}) ||
        !HasShape(tensors[In(9, 1)], {}) ||
        !HasShape(Tensor(11), {1, kTokens, 512}) ||
        !HasShape(Tensor(12), {1, kTokens, 8, 64}) ||
        !HasShape(Tensor(13), {1, 8, kTokens, 64}) ||
        In(13, 1) != In(15, 1) ||
        !HasShape(Tensor(14), {1, 8, kTokens, 64}) ||
        !HasShape(Tensor(15), {1, kTokens, 8, 64}) ||
        !HasShape(Tensor(16), {kTokens, 512}) ||
        !HasShape(Tensor(17), {kTokens, 512}) ||
        !HasShape(perm, {4}) || !perm.data.i32 ||
        perm.data.i32[0] != 0 || perm.data.i32[1] != 2 ||
        perm.data.i32[2] != 1 || perm.data.i32[3] != 3)
      return false;
    for (int i = 6; i <= 10; ++i) {
      if (!HasShape(Tensor(i), {1, 8, kTokens, kTokens})) return false;
    }

    return true;
  }

  void RouteGemm(int i, int layout) const {
    auto& op = plan[Out(i)];
    op.layout = layout;
    op.first_copy = Out(i + 1);
    op.second_copy = Out(i + 2);
    // The ordinary reshape/transpose fallback writes to this same
    // destination when the accelerator does not complete a packed GEMM.
    Tensor(i + 2).data.int8 = PackedBuffer(layout);
  }

  bool CanFuse() const {
    const auto& qk = *static_cast<TfLiteBatchMatMulParams*>(ops[6].node.builtin_data);
    const auto& scale = Data<OpDataMul>(ops[7]);
    const auto& mask = Data<OpDataAdd>(ops[8]);
    const auto& bias = Data<OpDataAdd>(ops[9]);
    return !qk.adj_x && qk.adj_y && In(2, 1) == In(15, 1) &&
           HasShape(Tensor(0), {1, kTokens, 512}) &&
           HasShape(Tensor(1), {1, kTokens, 8, 64}) &&
           HasShape(Tensor(3), {1, kTokens, 512}) &&
           HasShape(Tensor(4), {1, kTokens, 8, 64}) &&
           HasShape(Tensor(5), {1, 8, kTokens, 64}) &&
           In(5, 1) == In(15, 1) &&
           HasShape(Tensor(2), {1, 8, kTokens, 64}) &&
           scale.scalar && scale.table && !mask.scalar && mask.table &&
           bias.scalar && bias.table;
  }

  bool ConstantScores(int8_t* value) const {
    // Use the prepared integer parameters including both rounding stages.
    const auto& scale = tensors[In(7, 1)];
    const auto& p = *static_cast<const OpDataMul*>(ops[7].node.user_data);
    const int factor = scale.data.int8[0] - p.input2_zero_point;
    for (int x = -128; x <= 127; ++x) {
      int y = MultiplyByQuantizedMultiplier((x - p.input1_zero_point) * factor,
                                            p.output_multiplier, p.output_shift);
      y = std::min(p.output_activation_max,
                   std::max(p.output_activation_min, y + p.output_zero_point));
      if (x != -128 && y != *value) return false;
      *value = y;
    }
    return true;
  }

  // After the last attention projection, each op must act within a token,
  // and the sole exit must take token zero. Check reductions and external
  // inputs explicitly before restricting the final residual and feedforward.
  bool ClsOnly() const {
    if (Code(42) != BuiltinOperator_STRIDED_SLICE || In(42) != Out(41) ||
        !HasShape(tensors[In(18, 1)], {1, kTokens, 512}))
      return false;
    const auto& slice = *static_cast<TfLiteStridedSliceParams*>(ops[42].node.builtin_data);
    const auto& begin = tensors[In(42, 1)];
    const auto& stride = tensors[In(42, 3)];
    if (slice.shrink_axis_mask != 2 || slice.ellipsis_mask || slice.new_axis_mask ||
        !HasShape(begin, {3}) || !HasShape(stride, {3}) ||
        !begin.data.i32 || !stride.data.i32 || begin.data.i32[1] != 0 ||
        stride.data.i32[1] != 1)
      return false;
    int remaining[42] = {};
    for (int i = 18; i < 42; ++i) {
      const auto& t = Tensor(i);
      if (t.type != kTfLiteInt8 || t.dims->size != 3 ||
          t.dims->data[0] != 1 || t.dims->data[1] != kTokens)
        return false;
      remaining[i] = plan[Out(i)].consumers;
      switch (Code(i)) {
        case BuiltinOperator_MEAN: {
          const auto& axis = tensors[In(i, 1)];
          if (!HasShape(axis, {1}) || !axis.data.i32 || axis.data.i32[0] != 2)
            return false;
          break;
        }
        case BuiltinOperator_FULLY_CONNECTED:
        case BuiltinOperator_ADD:
        case BuiltinOperator_MUL:
        case BuiltinOperator_SUB:
        case BuiltinOperator_RSQRT:
        case BuiltinOperator_SQUARED_DIFFERENCE:
          break;
        default:
          return false;
      }
      if (i == 18) continue;
      for (int j = 0; j < ops[i].node.inputs->size; ++j) {
        int id = In(i, j);
        if (id < 0 || tensors[id].dims->size < 3) continue;
        int producer = i - 1;
        while (producer >= 18 && Out(producer) != id) --producer;
        if (producer < 18) return false;
        --remaining[producer];
      }
    }
    --remaining[41];  // Consumed by the slice.
    for (int i = 18; i < 42; ++i) {
      if (remaining[i] != 0) return false;
    }
    return true;
  }
};

#ifdef __riscv
// Build the exact signed 64-bit ADD/SUB terms. Encode adjacent
// differences only when every entry can be reconstructed losslessly.
template <class Params>
bool PrepareTerms(const Params& p, bert::NormSeries* series, bool subtract) {
  if (p.output_shift != -18 || p.output_activation_min != -128 ||
      p.output_activation_max != 127 || p.left_shift != 20) return false;
  for (int k = 0; k < 2; ++k) {
    auto& s = series[k];
    const int offset = k ? p.input2_offset : p.input1_offset;
    const int multiplier = k ? p.input2_multiplier : p.input1_multiplier;
    const int shift = k ? p.input2_shift : p.input1_shift;
    int64_t prev = 0;
    bool second = false;
    for (int i = 0; i < 256; ++i) {
      const int x = MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (i - 128 + offset) * (1 << p.left_shift), multiplier, shift);
      const int64_t value = int64_t(k && subtract ? -x : x) * p.output_multiplier;
      if (i == 0) {
        s.first = value;
      } else {
        const int64_t diff = value - prev;
        if (i == 1) s.delta[0] = diff;
        if (diff != s.delta[0]) {
          if (second && diff != s.delta[1]) return false;
          second = true;
          s.delta[1] = diff;
          s.selector[i / 32] |= uint32_t(1) << (i % 32);
        }
      }
      prev = value;
    }
  }
  return true;
}

bool PrepareNorm(const Block& b, bert::NormDescriptor& d, int rows) {
  static const int kinds[] = {
      BuiltinOperator_ADD, BuiltinOperator_MEAN, BuiltinOperator_SQUARED_DIFFERENCE,
      BuiltinOperator_MEAN, BuiltinOperator_ADD, BuiltinOperator_RSQRT,
      BuiltinOperator_MUL, BuiltinOperator_MUL, BuiltinOperator_MUL,
      BuiltinOperator_SUB, BuiltinOperator_ADD};
  static const int uses[] = {3, 2, 1, 1, 1, 1, 2, 1, 1, 1};
  for (int i = 0; i < 11; ++i) {
    const auto& t = b.Tensor(i);
    int width = i == 1 || (i >= 3 && i <= 5) ? 1 : 512;
    if (b.Code(i) != kinds[i] || t.type != kTfLiteInt8 ||
        !HasShape(t, {1, rows, width}) ||
        (i < 10 && plan[b.Out(i)].consumers != uses[i]))
      return false;
  }
  if (b.In(1) != b.Out(0) || b.In(2) != b.Out(0) || b.In(2, 1) != b.Out(1) ||
      b.In(3) != b.Out(2) || b.In(4) != b.Out(3) || b.In(5) != b.Out(4) ||
      b.In(6) != b.Out(5) || b.In(7) != b.Out(0) || b.In(7, 1) != b.Out(6) ||
      b.In(8) != b.Out(1) || b.In(8, 1) != b.Out(6) || b.In(9, 1) != b.Out(8) ||
      b.In(10) != b.Out(7) || b.In(10, 1) != b.Out(9))
    return false;
  const auto& lhs = b.tensors[b.In(0)];
  const auto& rhs = b.tensors[b.In(0, 1)];
  const auto& gamma = b.tensors[b.In(6, 1)];
  const auto& beta = b.tensors[b.In(9)];
  const int rhs_rows = &b.ops[0].node == cls_residual ? kTokens : rows;
  if ((!HasShape(lhs, {1, rows, 512}) && !HasShape(lhs, {rows, 512}) &&
       !HasShape(lhs, {1, 512})) || !HasShape(rhs, {1, rhs_rows, 512}) ||
      !HasShape(gamma, {512}) || !gamma.data.uint8 ||
      !HasShape(beta, {512}) || !beta.data.uint8)
    return false;
  for (int i = 0; i < 2; ++i) {
    int op = i * 2 + 1;
    const auto& axis = b.tensors[b.In(op, 1)];
    if (!HasShape(axis, {1}) || !axis.data.i32 || axis.data.i32[0] != 2)
      return false;
    memcpy(d.limits[i], bert::MeanLimits(b.ops[op].node), 255 * sizeof(int32_t));

    const auto& p = Data<OpDataMul>(b.ops[7 + i]).params;
    if (p.output_shift < -15 || p.output_shift >= 0 ||
        p.output_activation_min != -128 || p.output_activation_max != 127)
      return false;
    d.mul[i][0] = p.output_multiplier;
    d.mul[i][1] = uint8_t(-p.input1_zero_point) |
                  (uint8_t(-p.input2_zero_point) << 8) |
                  (uint8_t(p.output_zero_point) << 16) |
                  (uint32_t(-p.output_shift) << 24);
  }
  const auto& residual = Data<OpDataAdd>(b.ops[0]).params;
  const auto& sub = Data<OpDataSub>(b.ops[9]).params;
  const auto& output = Data<OpDataAdd>(b.ops[10]).params;
  bert::NormSeries terms[6] = {};
  if (!PrepareTerms(residual, terms, false) ||
      !PrepareTerms(sub, terms + 2, true) ||
      !PrepareTerms(output, terms + 4, false)) return false;
  d.zero[0] = residual.output_offset;
  d.zero[1] = sub.output_offset;
  d.zero[2] = output.output_offset;

  const auto* square = bert::SquaredDifferenceTable(b.ops[2].node);
  const auto& epsilon = Data<OpDataAdd>(b.ops[4]);
  const auto* inverse = bert::InverseRootTable(b.ops[5].node);
  const auto& gain = Data<OpDataMul>(b.ops[6]);
  if (!square || !epsilon.scalar || !epsilon.table || !inverse ||
      gain.scalar) return false;
  memcpy(d.beta, beta.data.uint8, sizeof(d.beta));

  // Give each distinct gamma byte a code so the exact gain LUT fits in BRAM.
  uint8_t code[256], gamma_value[64];
  memset(code, 255, sizeof(code));
  int used = 0;
  for (int i = 0; i < 512; ++i) {
    uint8_t value = gamma.data.uint8[i];
    if (code[value] == 255) {
      if (used == 64) return false;
      code[value] = used;
      gamma_value[used++] = value;
    }
    d.channel[i] = code[value];
  }

  // Only values produced by epsilon + inverse root can index the gain.
  // Verify the capacity for all possible variances before enabling the NPU.
  memset(code, 255, sizeof(code));
  int roots = 0;
  for (int i = 0; i < 256; ++i) {
    uint8_t root = inverse[int8_t(epsilon.table[i]) + 128];
    if (code[root] == 255) {
      if (roots == 128) return false;
      // Use the exact reference MUL rounding for just the reachable
      // pairs of inverse roots and channel scales.
      const auto& p = gain.params;
      for (int j = 0; j < used; ++j) {
        const int32_t product = (int8_t(root) - p.input1_zero_point) *
                                (int8_t(gamma_value[j]) - p.input2_zero_point);
        const int32_t value = p.output_zero_point + MultiplyByQuantizedMultiplier(
            product, p.output_multiplier, p.output_shift);
        d.square[sizeof(d.square) - 64 * (roots + 1) + j] =
            std::min(p.output_activation_max, std::max(p.output_activation_min, value));
      }
      code[root] = 127 - roots++;
    }
    d.inverse[i] = code[root];
  }

  // Pack consecutive identical square rows just before the gain rows.
  // All byte codes are checked, regardless of this invocation's input.
  const int end = 256 - (roots + 3) / 4;
  int first = end;
  for (int m = -128; m <= 127; ++m) {
    const auto* row = square + uint8_t(m) * 256;
    if (first == end || memcmp(row, d.square + first * 256, 256) != 0) {
      if (first == 2) return false;
      --first;
      memcpy(d.square + first * 256, row, 256);
    }
    d.mean_row[uint8_t(m)] = first;
  }
  // Even at one word per clock, leave at least 1640 DMA clocks after
  // the sixth record for the six 262-clock expansions and their drain.
  d.first_square = std::min(first - 2, 243);
  memcpy(d.square + d.first_square * 256, terms, sizeof(terms));
  return true;
}

struct NormRun {
  bert::NormDescriptor descriptor;
  const NodeAndRegistration* ops;
  const TfLiteEvalTensor* lhs;
  const TfLiteEvalTensor* rhs;
  int8_t* output;
  bool broadcast;
  bool single;
};

// The interpreter visits these ten consecutive nodes in order. The first
// ADD decides whether the entire tail has already been computed. If the NPU
// rejects it, each node still has the original evaluator and tensor state.
bool norm_done;
const TfLiteRegistration* norm_fallback[kMaxTensors];

TfLiteStatus EvalNormTail(TfLiteContext* ctx, TfLiteNode* node) {
  if (norm_done) return kTfLiteOk;
  return norm_fallback[Output(*node)]->invoke(ctx, node);
}

void PlanNorms(NodeAndRegistration* ops, TfLiteEvalTensor* tensors, int count) {
  static TfLiteRegistration tail[10];
  static NormRun runs[17];
  // A fused write occurs ten nodes earlier than the corresponding ADD.
  // Give it independent storage and check lifetimes before reusing a bank.
  alignas(32) static int8_t outputs[2][kTokens * 512];
  int busy_until[2] = {-1, -1};
  int n = 0;
  for (int i = 0; i + 10 < count && n < 17; ++i) {
    Block b{ops + i, tensors};
    if (b.Code(0) != BuiltinOperator_ADD || b.Code(1) != BuiltinOperator_MEAN)
      continue;
    int bank = n % 2;
    auto& run = runs[n];
    const int rows = HasShape(b.Tensor(0), {1, 1, 512}) ? 1 : kTokens;
    if (busy_until[bank] >= i || !PrepareNorm(b, run.descriptor, rows)) continue;
    run.single = rows == 1;
    busy_until[bank] = plan[b.Out(10)].last_reader;
    run.output = outputs[bank];
    run.ops = b.ops;
    run.lhs = &tensors[b.In(0)];
    run.rhs = &tensors[b.In(0, 1)];
    run.broadcast = HasShape(tensors[b.In(0)], {1, 512});
    b.Tensor(10).data.int8 = run.output;
    plan[b.Out(0)].norm = &run;
    if (!run.single && i > 0 && !run.broadcast && b.Code(-1) == BuiltinOperator_GATHER &&
        b.Out(-1) == b.In(0) && plan[b.Out(-1)].consumers == 1) {
      auto* p = static_cast<const TfLiteGatherParams*>(ops[i-1].node.builtin_data);
      const auto& table = tensors[b.In(-1)];
      const auto& ids = tensors[b.In(-1, 1)];
      if (p->axis == 0 && p->batch_dims == 0 && table.type == kTfLiteInt8 &&
          HasShape(table, {30522, 512}) && ids.type == kTfLiteInt32 &&
          HasShape(ids, {1, kTokens}))
        plan[b.Out(-1)].norm = &run;
    }
    for (int j = 1; j <= 10; ++j) {
      auto& registration = b.ops[j].registration;
      norm_fallback[b.Out(j)] = registration;
      // The resolver provides one registration per
      // builtin. Preserve prepare, free, and all operator metadata.
      tail[j - 1] = *registration;
      tail[j - 1].invoke = EvalNormTail;
      registration = &tail[j - 1];
    }
    ++n;
    i += 10;
  }
}

// The residual also reads the first FC's input, keeping it live while the
// second FC runs. A failed pair can therefore replay both ordinary kernels.
struct FfnRun {
  int rows;
  const int8_t* weights;
  const WeightStream* expand;
  const uint16_t* order;
  const TfLiteEvalTensor* hidden;
  TfLiteEvalTensor* output;
  const int32_t* bias;
  TensorPlan* projection;
  uint32_t offsets, limits;
  int32_t multiplier;
};

// Group features with similar weights so a single burst can supply several
// live stripes. This ranking is only a layout heuristic. Actual zero
// detection still reads every activation, including all rows of each input.
void OrderFfn(const int8_t* expand, const int8_t* project, uint16_t* order) {
  static int32_t center[512], score[2048];
  static uint16_t ids[2048];
  std::fill_n(center, 512, 0);
  for (int k = 0; k < 2048; ++k)
    for (int j = 0; j < 512; ++j)
      center[j] += expand[k * 512 + j];
  // Correlate each row with its outgoing column and the common component
  // of the expansion matrix. Four times the mean fits in ten signed bits.
  for (int j = 0; j < 512; ++j) center[j] /= 512;
  for (int k = 0; k < 2048; ++k) {
    int sum = 0;
    for (int j = 0; j < 512; ++j)
      sum += expand[k * 512 + j] * (center[j] + project[j * 2048 + k]);
    score[k] = sum;
    ids[k] = k;
  }
  std::sort(ids, ids + 2048, [](int a, int b) {
    return score[a] != score[b] ? score[a] < score[b] : a < b;
  });
  // Interleave the eight bands in groups of four. Alternate their
  // direction to spread sparse and dense groups across the AXI windows.
  for (int k = 0; k < 2048; k += 4) {
    int band = (k / 4) % 8;
    int group = (band & 1) ? 63 - k / 32 : k / 32;
    for (int i = 0; i < 4; ++i) order[k + i] = ids[band * 256 + 4 * group + i];
  }
}

void PlanFfn(NodeAndRegistration* ops, TfLiteEvalTensor* tensors, int count) {
  static FfnRun runs[8];
  static uint16_t order[8][2048];
  struct alignas(16) Stripe { int8_t lane[16]; };
  alignas(1024) static Stripe weights[8][3][32 * 2048];
  int n = 0;
  for (int i = 0; i + 2 < count && n < 8; ++i) {
    Block b{ops + i, tensors};
    if (b.Code(0) != BuiltinOperator_FULLY_CONNECTED ||
        b.Code(1) != BuiltinOperator_FULLY_CONNECTED ||
        b.Code(2) != BuiltinOperator_ADD ||
        b.ops[0].node.inputs->size != 3 || b.ops[1].node.inputs->size != 3 ||
        b.In(0, 2) < 0 || b.In(1, 2) < 0 ||
        b.In(1) != b.Out(0) || plan[b.Out(0)].consumers != 1 ||
        b.In(2) != b.Out(1) || b.In(2, 1) != b.In(0)) continue;
    const auto& x = tensors[b.In(0)];
    int rows = HasShape(x, {1, 1, 512}) ? 1 : kTokens;
    if (x.type != kTfLiteInt8 || !HasShape(x, {1, rows, 512}) ||
        b.Tensor(0).type != kTfLiteInt8 || b.Tensor(1).type != kTfLiteInt8 ||
        !HasShape(b.Tensor(0), {1, rows, 2048}) ||
        !HasShape(b.Tensor(1), {1, rows, 512})) continue;
    auto valid_fc = [&](int j, int in, int out) {
      const auto& w = tensors[b.In(j, 1)];
      const auto& bias = tensors[b.In(j, 2)];
      return w.type == kTfLiteInt8 && w.data.int8 && HasShape(w, {out, in}) &&
             bias.type == kTfLiteInt32 && bias.data.i32 && HasShape(bias, {out});
    };
    if (!valid_fc(0, 512, 2048) || !valid_fc(1, 2048, 512)) continue;
    auto params = [&](int j) {
      return FullyConnectedParamsQuantized(
          *static_cast<const OpDataFullyConnected*>(b.ops[j].node.user_data));
    };
    auto expand = params(0), project = params(1);
    if (expand.output_offset != -128 || project.input_offset != 128 ||
        project.weights_offset != 0 || project.output_shift > 0 ||
        project.output_shift < -31) continue;

    // The 32 KiB panel holds 16, 32 or 64 outputs depending on how many
    // features survive expansion. Transpose each source byte once and
    // write all three layouts from the same 32-by-16 block.
    const auto* src = tensors[b.In(1, 1)].data.int8;
    OrderFfn(tensors[b.In(0, 1)].data.int8, src, order[n]);
    for (int tile = 0; tile < 8; ++tile) {
      for (int k = 0; k < 2048; k += 32) {
        for (int q = 0; q < 4; ++q) {
          Stripe block[32];
          const int group = 4 * tile + q;
          for (int c = 0; c < 16; ++c) {
            const auto* row = src + (group * 16 + c) * 2048;
            for (int j = 0; j < 32; ++j)
              block[j].lane[c] = row[order[n][k + j]];
          }
          for (int j = 0; j < 32; ++j) {
            weights[n][0][group * 2048 + k + j] = block[j];
            weights[n][1][(group / 2 * 2048 + k + j) * 2 + q % 2] = block[j];
            weights[n][2][(tile * 2048 + k + j) * 4 + q] = block[j];
          }
        }
      }
    }
    const uint32_t offsets = uint8_t(project.input_offset) |
                             (uint8_t(project.output_offset) << 16);
    const uint32_t limits = -project.output_shift |
        (uint8_t(project.quantized_activation_min) << 8) |
        (uint8_t(project.quantized_activation_max) << 16);
    runs[n] = {rows, weights[n][0][0].lane, nullptr, order[n], &b.Tensor(0),
               &b.Tensor(1), tensors[b.In(1, 2)].data.i32, &plan[b.Out(1)],
               offsets, limits, project.output_multiplier};
    plan[b.Out(0)].ffn = &runs[n++];
  }
}

// Each 128-output tile keeps the original 64 KiB stride. The header holds
// 128 bias words and the number of data words in the packed stream.
constexpr int kTileWords = 16384;
struct WeightStream {
  const int8_t* original;
  const int32_t* bias;
  const int8_t* packed;
  int rows, cols;
  const TfLiteEvalTensor* input;
  TfLiteEvalTensor* output;
  uint32_t offsets;
  uint32_t limits;
  int32_t multiplier;
};

// The compressed stream contains both weights and bias. Only activation
// pointers and ownership of the on-chip LayerNorm buffer vary at Eval.
bool RunStream(const WeightStream& s, int layout) {
  const auto* input = s.input->data.int8;
  int8_t* out = layout >= 1 && layout <= 3 ? PackedBuffer(layout)
                                           : s.output->data.int8;
  bool resident;
  const bool owned = bert::ContinueGemm(input, &resident);
  if (!BertAligned(input, s.packed, out, s.bias)) return false;
  const bool reuse = resident && s.rows == kTokens && layout;
  const auto* product = layout == 1 ? active_gemm->shared_product : nullptr;
  const uint32_t shape = (uint32_t(product != nullptr) << 25) | (1u << 24) |
                         (s.rows << 16) | 512;
  cfu_op0_hw(10, s.offsets, s.multiplier);
  cfu_op0_hw(11, s.limits, layout);
  BertOperands(input, s.packed, out, s.bias, owned);
  if (cfu_op0_hw(12, shape, s.cols | (int(reuse) << 14))) return false;
  if (product) {
    if (!bert::ReduceValues(*product, out, PackedBuffer(4))) return false;
    // Commit both operations only after the reduction reaches DDR.
    // The original FC input is still intact on either failure path.
    bert::PackedGemmDone();
    active_gemm = &plan[Output(*product)];
    active_gemm->skip = true;
    bert::PackedGemmDone();
    bert::FinishGemmDma(nullptr);
    return true;
  }
  bert::FinishGemmDma(layout == 1 ? out : layout == 3 ? input : nullptr);
  if (layout >= 1 && layout <= 3) bert::PackedGemmDone();
  return true;
}

bool RunFfn(const FfnRun& run) {
  // Each burst stays within one aligned 1 KiB group of input stripes.
  if (reinterpret_cast<uintptr_t>(run.weights) & 1023) return false;
  auto* hidden = run.hidden->data.int8;
  auto* output = run.output->data.int8;
  if (!BertAligned(hidden, run.weights, output, run.bias)) return false;
  // Layout 5 keeps the entire hidden tensor on chip. Neither command
  // transfers it to or from DDR. Always submit the pair consecutively.
  if (!run.expand || !run.expand->input || !RunStream(*run.expand, 5))
    return false;
  // Only a successful expansion reaches this point. Submit its companion
  // directly with the same prevalidated 16, 32 and 64-column layouts.
  active_gemm = run.projection;
  bool resident;
  const bool owned = bert::ContinueGemm(hidden, &resident);
  cfu_op0_hw(10, run.offsets, run.multiplier);
  cfu_op0_hw(11, run.limits, 6);
  BertOperands(hidden, run.weights, output, run.bias, owned);
  if (cfu_op0_hw(12, (run.rows << 16) | 2048, 512 | (3u << 16))) return false;
  bert::FinishGemmDma(nullptr);
  return true;
}
bool EncodeTile(const uint8_t* src, const int32_t* bias, uint32_t* tile,
                const uint32_t code[4][256]) {
  if (bias) memcpy(tile, bias, 512);
  else memset(tile, 0, 512);
  uint32_t word = 0;
  int used = 0, next = 129;
  // Append at most 28 bits at a time so every shift fits RV32.
  auto put = [&](uint32_t value, int count) {
    word |= value << used;
    used += count;
    if (used >= 32) {
      if (next == kTileWords) return false;
      tile[next++] = word;
      used -= 32;
      word = value >> (count - used);
    }
    return true;
  };
  // Tags travel four groups ahead. Each 32-bit word of tags
  // describes 16 weights. The last four groups carry dummy tags.
  auto tags = [&](int j) {
    return (code[0][src[j]] | code[1][src[j + 1]] |
            code[2][src[j + 2]] | code[3][src[j + 3]]) & 255u;
  };
  tile[next++] = tags(0) | (tags(4) << 8) | (tags(8) << 16) | (tags(12) << 24);
  for (int j = 0; j < 65536; j += 4) {
    const uint32_t header = j < 65520 ? tags(j + 16) : 0;
    const uint32_t a = code[0][src[j]], b = code[1][src[j + 1]];
    const uint32_t c = code[2][src[j + 2]], d = code[3][src[j + 3]];
    const int ab = (a >> 30) + (b >> 30);
    const int abc = ab + (c >> 30);
    const uint32_t tail = ((a >> 28) & 3) | (((b >> 28) & 3) << (a >> 30)) |
                          (((c >> 28) & 3) << ab) | (((d >> 28) & 3) << abc);
    if (!put(((a | b | c | d) & 0x0fffff00) | header, 28) ||
        !put(tail, abc + (d >> 30))) return false;
  }
  if (used) {
    if (next == kTileWords) return false;
    tile[next++] = word;
  }
  tile[128] = next - 129;
  return true;
}

void PlanCompression(NodeAndRegistration* ops, TfLiteEvalTensor* tensors, int count) {
  constexpr int kTiles = 224;
  alignas(65536) static uint32_t storage[kTiles * kTileWords];
  static WeightStream streams[kTiles / 4];
  static uint32_t code[4][256];
  // The low 28 bits place the tag and five data bits in their final
  // positions. The top nibble stores the extra bits and their length.
  for (int i = 0; i < 256; ++i) {
    int w = i < 128 ? i : i - 256;
    uint32_t z = w < 0 ? -2 * w - 1 : 2 * w;
    uint32_t tag = z < 64 ? z >> 5 : z < 128 ? 2 : 3;
    // Index by the upper three ZigZag bits. Entries encode
    // (suffix length << 2) | suffix. A direct map avoids a variable
    // mask that GCC 10 can discard when building the tag branches.
    static constexpr uint8_t suffix[8] = {0, 0, 4, 5, 8, 9, 10, 11};
    const uint32_t control = uint32_t(suffix[z >> 5]) << 28;
    for (int j = 0; j < 4; ++j)
      code[j][i] = (tag << (2 * j)) | ((z & 31) << (8 + 5 * j)) |
                   control;
  }
  int used = 0;
  for (int i = 0; i < count; ++i) {
    Block b{ops + i, tensors};
    if (b.Code(0) != BuiltinOperator_FULLY_CONNECTED || plan[b.Out(0)].skip ||
        b.Tensor(0).type != kTfLiteInt8) continue;
    const auto& w = tensors[b.In(0, 1)];
    if (w.type != kTfLiteInt8 || !w.data.int8 ||
        !(HasShape(w, {512, 512}) || HasShape(w, {2048, 512}))) continue;
    int cols = w.dims->data[0];
    int tiles = cols / 128;
    if (used + tiles > kTiles) continue;
    const int32_t* bias = nullptr;
    if (b.ops[0].node.inputs->size > 2 && b.In(0, 2) >= 0) {
      const auto& t = tensors[b.In(0, 2)];
      if (t.type != kTfLiteInt32 || !t.data.i32 || !HasShape(t, {cols})) continue;
      bias = t.data.i32;
    }
    auto* dst = storage + used * kTileWords;
    // The expansion row, its bias and the matching projection column
    // move together. The original model remains in its original order.
    auto* ffn = plan[b.Out(0)].ffn;
    int tile = 0;
    for (; tile < tiles; ++tile) {
      const auto* src = w.data.uint8 + tile * 65536;
      const auto* offsets = bias ? bias + tile * 128 : nullptr;
      if (ffn) {
        alignas(32) static uint8_t rows[128 * 512];
        static int32_t reordered[128];
        for (int c = 0; c < 128; ++c) {
          int k = ffn->order[tile * 128 + c];
          memcpy(rows + c * 512, w.data.uint8 + k * 512, 512);
          reordered[c] = bias[k];
        }
        src = rows;
        offsets = reordered;
      }
      if (!EncodeTile(src, offsets, dst + tile * kTileWords, code)) break;
    }
    // Publish the mapping only if every tile fits. Otherwise the original
    // row-major weights remain valid and the next matrix reuses this space.
    if (tile != tiles) continue;
    int rows = micro::GetTensorShape(&b.Tensor(0)).FlatSize() / cols;
    auto& stream = streams[used / 4];
    stream = {w.data.int8, bias, reinterpret_cast<const int8_t*>(dst), rows, cols};
    // Shapes and quantization are final. Defer activation data pointers
    // until Eval because the memory planner still has to assign them.
    const auto& input = tensors[b.In(0)];
    if (input.type == kTfLiteInt8 && b.Tensor(0).dims->size &&
        b.Tensor(0).dims->data[b.Tensor(0).dims->size - 1] == cols &&
        micro::GetTensorShape(&input).FlatSize() == rows * 512) {
      const auto p = FullyConnectedParamsQuantized(
          *static_cast<const OpDataFullyConnected*>(b.ops[0].node.user_data));
      const int layout = plan[b.Out(0)].layout;
      if (rows > 0 && rows <= 128 && p.output_shift <= 0 && p.output_shift >= -31 &&
          (!layout || (layout <= 3 && rows == kTokens && cols == 512))) {
        stream.input = &input;
        stream.output = &b.Tensor(0);
        stream.offsets = uint8_t(p.input_offset) | (uint8_t(p.weights_offset) << 8) |
                         (uint8_t(p.output_offset) << 16);
        stream.limits = -p.output_shift | (uint8_t(p.quantized_activation_min) << 8) |
                        (uint8_t(p.quantized_activation_max) << 16);
        stream.multiplier = p.output_multiplier;
      }
    }
    // Only the paired path can consume a reordered stream. If either
    // command fails, both normal FCs must see the original channel order.
    if (ffn) ffn->expand = &stream;
    else plan[b.Out(0)].stream = &stream;
    used += tiles;
  }
}
#endif

// The arena planner sizes activation buffers from EvalTensor dimensions
// after Prepare. Copy the shapes before changing them to keep the model
// immutable and reserve the full padded size for every packed tensor.
bool Resize(TfLiteContext* ctx, TfLiteEvalTensor& t, int axis, int length = 1) {
  size_t bytes = TfLiteIntArrayGetSizeInBytes(t.dims->size);
  auto* dims = static_cast<TfLiteIntArray*>(ctx->AllocatePersistentBuffer(ctx, bytes));
  if (!dims) return false;
  memcpy(dims, t.dims, bytes);
  dims->data[axis] = length;
  t.dims = dims;
  return true;
}

void ScoreTable(const NodeAndRegistration* ops, uint8_t mask, int8_t* table) {
  const auto* scale = Data<OpDataMul>(ops[0]).table;
  const auto* add_mask = Data<OpDataAdd>(ops[1]).table;
  const auto* bias = Data<OpDataAdd>(ops[2]).table;
  for (int x = 0; x < 256; ++x)
    table[x] = bias[add_mask[(scale[x] << 8) | mask]];
  memcpy(table + 256, probability, sizeof(probability));
  table[382] = table[383] = 0;
}

// Prove the initial mask independent of all input bytes. Only elide it
// when every reader is a fused attention block with its own score table.
void PlanMask(TfLiteContext* ctx, const Block& b, int count) {
  if (count < 5) return;
  const int kinds[] = {BuiltinOperator_RESHAPE, BuiltinOperator_CAST,
                       BuiltinOperator_QUANTIZE, BuiltinOperator_SUB,
                       BuiltinOperator_MUL};
  const TfLiteType types[] = {kTfLiteInt32, kTfLiteFloat32, kTfLiteInt8,
                              kTfLiteInt8, kTfLiteInt8};
  for (int i = 0; i < 5; ++i) {
    if (b.Code(i) != kinds[i] || b.Tensor(i).type != types[i] ||
        !HasShape(b.Tensor(i), {1, 1, 1, kTokens}) ||
        (i && b.In(i, i == 3 ? 1 : 0) != b.Out(i - 1)) ||
        (i < 4 && plan[b.Out(i)].consumers != 1))
      return;
  }
  // The left input to SUB must be immutable. PrepareBinary already
  // verifies the scalar right input to MUL before setting m.scalar.
  const auto& lhs = b.tensors[b.In(3)];
  const auto& m = Data<OpDataMul>(b.ops[4]);
  if (lhs.type != kTfLiteInt8 || !HasShape(lhs, {}) || !lhs.data.int8 ||
      b.tensors[b.In(4, 1)].type != kTfLiteInt8 || !m.scalar || !m.table)
    return;
  auto* mc = GetMicroContext(ctx);
  auto* scalar = mc->AllocateTempInputTensor(&b.ops[3].node, 0);
  if (!scalar) return;
  const bool fixed = IsConstantTensor(scalar);
  mc->DeallocateTempTfLiteTensor(scalar);
  uint8_t difference;
  if (!fixed || !bert::ConstantSub(b.ops[3].node, *lhs.data.int8, &difference))
    return;
  const uint8_t mask = m.table[difference];
  alignas(32) static int8_t tables[2][384];
  int readers = 0, dynamic = 0;
  for (int i = 5; i + 3 < count; ++i) {
    const auto& p = plan[b.Out(i)];
    if (p.fused != b.ops + i || b.In(i + 1, 1) != b.Out(4)) continue;
    ++readers;
    if (!p.mask_scores) ++dynamic;
  }
  if (!readers || readers != plan[b.Out(4)].consumers || dynamic > 2) return;
  for (int i = 0; i < 5; ++i) plan[b.Out(i)].skip = true;
  for (int i = 5; i + 3 < count; ++i) {
    auto& p = plan[b.Out(i)];
    if (p.fused != b.ops + i || b.In(i + 1, 1) != b.Out(4)) continue;
    if (p.mask_scores) {
      p.skip = plan[b.Out(i + 3)].skip = true;
      b.Tensor(i + 3).data.int8 = uniform_row;
      // PlanMask has now proved that every mask value yields the same
      // softmax. Only fuse an exclusive V -> transpose -> P*V chain.
      if (i + 7 < count && plan[b.Out(i + 4)].layout == 1 &&
          plan[b.Out(i + 7)].layout == 4 && b.In(i + 7, 0) == b.Out(i + 3) &&
          b.In(i + 7, 1) == b.Out(i + 6) && plan[b.Out(i + 6)].consumers == 1)
        plan[b.Out(i + 4)].shared_product = &b.ops[i + 7].node;
    } else {
      auto* table = tables[--dynamic];
      ScoreTable(p.fused, mask, table);
      p.fixed_scores = table;
      if (p.heads) p.heads->mask = nullptr;
    }
  }
}

#ifdef __riscv
// Pad the bias-free classifier once. A complete destination word keeps
// the two extra DMA bytes outside the arena and all consumers see {1, 2}.
struct Classifier {
  const TfLiteNode* node;
  const TfLiteEvalTensor* input;
  FullyConnectedParams params;
  alignas(32) int8_t weights[4 * 512];
  alignas(32) int8_t result[4];
};
Classifier classifier;

void PlanClassifier(Block b) {
  const auto& node = b.ops[0].node;
  if (node.inputs->size != 3 || b.In(0, 2) != -1 ||
      b.Tensor(0).type != kTfLiteInt8 || !HasShape(b.Tensor(0), {1, 2}))
    return;
  const auto& input = b.tensors[b.In(0)];
  const auto& weights = b.tensors[b.In(0, 1)];
  if (input.type != kTfLiteInt8 || !HasShape(input, {1, 512}) ||
      weights.type != kTfLiteInt8 || !HasShape(weights, {2, 512}) ||
      !weights.data.int8) return;
  classifier.node = &node;
  classifier.input = &input;
  classifier.params = FullyConnectedParamsQuantized(
      *static_cast<const OpDataFullyConnected*>(node.user_data));
  memcpy(classifier.weights, weights.data.int8, 2 * 512);
  b.Tensor(0).data.int8 = classifier.result;
}
#endif

#ifdef __riscv
// Each packed result is immediately followed by its two layout operators.
// A fused V and P*V commits both pairs together. A rejected transfer must
// retain both original evaluators for the ordinary tensor layout.
bool packed_done;
const TfLiteRegistration* packed_fallback[kMaxTensors];
TfLiteStatus EvalPackedTail(TfLiteContext* ctx, TfLiteNode* node) {
  if (packed_done) return kTfLiteOk;
  return packed_fallback[Output(*node)]->invoke(ctx, node);
}

void PlanPackedTails(NodeAndRegistration* ops, int count) {
  static TfLiteRegistration copies[2];
  const TfLiteRegistration* source[2] = {};
  for (int i = 0; i + 2 < count; ++i) {
    const auto& current = plan[Output(ops[i].node)];
    if (!current.layout || current.skip ||
        Output(ops[i + 1].node) != current.first_copy ||
        Output(ops[i + 2].node) != current.second_copy) continue;
    for (int j = 1; j <= 2; ++j) {
      auto& registration = ops[i + j].registration;
      const int k = registration->builtin_code == BuiltinOperator_RESHAPE ? 0 : 1;
      if (!source[k]) {
        source[k] = registration;
        copies[k] = *registration;
        copies[k].invoke = EvalPackedTail;
      }
      if (registration == source[k]) {
        packed_fallback[Output(ops[i + j].node)] = registration;
        registration = &copies[k];
      }
    }
  }
}
#endif

TfLiteStatus EvalElided(TfLiteContext*, TfLiteNode*) { return kTfLiteOk; }

TfLiteStatus PlanAttention(TfLiteContext* ctx, TfLiteNode* node) {
  TF_LITE_ENSURE_OK(ctx, fc.prepare(ctx, node));
  // The classifier comes after all encoder operators in the bundled model.
  if (!HasShape(*micro::GetEvalOutput(ctx, node, 0), {1, 2})) return kTfLiteOk;
  const Model* model = GetModel(g_model);
  if (model->subgraphs()->size() != 1) return kTfLiteOk;
  const auto* graph = model->subgraphs()->Get(0);
  if (graph->tensors()->size() > kMaxTensors) return kTfLiteOk;
  auto* allocations = GetMicroContext(ctx)->graph().GetAllocations();
  auto* ops = allocations->node_and_registrations;
  const int count = graph->operators()->size();
  if (count < 2 || &ops[count - 2].node != node) return kTfLiteOk;
  for (int i = 0; i < count; ++i) {
    const auto& op = ops[i].node;
    if (op.outputs->size != 1) return kTfLiteOk;
    for (int j = 0; j < op.inputs->size; ++j) {
      int id = op.inputs->data[j];
      if (id >= 0) {
        ++plan[id].consumers;
        plan[id].last_reader = i;
      }
    }
  }
  for (unsigned i = 0; i < graph->outputs()->size(); ++i)
    ++plan[graph->outputs()->Get(i)].consumers;
  const TfLiteNode* cls_view = nullptr;
  for (int i = 0; i + 18 < count - 2; ++i) {
    Block b{ops + i, allocations->tensors};
    if (!b.IsAttention()) continue;
    const auto& p = *static_cast<const SoftmaxParams*>(ops[i + 10].node.user_data);
    if (!p.diff_min) {
      // Write probabilities and transposed V directly to aligned 128-byte
      // rows, including the three entries needed to round K up to 128.
      TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(10), 3, 128));
      TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(13), 2, 64));
      b.Tensor(13).dims->data[3] = 128;
      plan[b.Out(13)].packed = true;
      plan[b.Out(14)].packed = true;
      b.RouteGemm(11, 1);  // V
      b.RouteGemm(14, 4);  // P*V
    }
    int8_t score;
    if (!b.ConstantScores(&score)) {
      if (!p.diff_min && b.CanFuse()) {
        // Pad K and Q*K columns at their producers. The composed scale
        // consumes only the original 125 columns of each score row.
        TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(2), 2, 128));
        TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(6), 3, 128));
        plan[b.Out(7)].fused = plan[b.Out(10)].fused = b.ops + 7;
#ifdef __riscv
        b.Tensor(10).data.int8 = probabilities;
        bert::PlanBatch(b.ops[6].node, b.Tensor(5), b.Tensor(2), b.Tensor(6),
                        bert::Batch::Scores);
        bert::PlanBatch(b.ops[14].node, b.Tensor(10), b.Tensor(13), b.Tensor(14),
                        bert::Batch::Values);
        auto fc_zero = [&](int j) {
          const auto* p = static_cast<const OpDataFullyConnected*>(b.ops[j].node.user_data);
          return p->output_zero_point;
        };
        uint32_t range;
        uint64_t limit = bert::ScoreLimit(
            b.ops[6].node, Data<OpDataMul>(b.ops[7]).table, fc_zero(3),
            fc_zero(0), &range);
        if (limit) {
          auto* h = static_cast<HeadPlan*>(ctx->AllocatePersistentBuffer(ctx, sizeof(HeadPlan)));
          TF_LITE_ENSURE(ctx, h);
          *h = {&b.tensors[b.In(8, 1)], limit, range, b.Out(5), b.Out(2), false, 0};
          plan[b.Out(6)].heads = plan[b.Out(7)].heads = plan[b.Out(14)].heads = h;
        }
#endif
        plan[b.Out(8)].skip = plan[b.Out(9)].skip = true;
        b.RouteGemm(0, 3);  // K
        b.RouteGemm(3, 2);  // Q
      }
      continue;
    }
    for (int j = 0; j < 7; ++j) plan[b.Out(j)].skip = true;
    // The mask is broadcast over heads and queries. Every query therefore
    // gets the same probability row, P*V result and output projection.
    for (int j = 7; j <= 10; ++j)
      TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(j), 2));
    // BatchMatMul broadcasts a singleton head dimension over all V heads.
    // Compose the two rounded ADDs for every possible mask byte once.
    if (!p.diff_min && b.CanFuse()) {
      const auto* mask = Data<OpDataAdd>(b.ops[8]).table + uint8_t(score) * 256;
      const auto* bias = Data<OpDataAdd>(b.ops[9]).table;
      auto* map = static_cast<int8_t*>(ctx->AllocatePersistentBuffer(ctx, 256));
      TF_LITE_ENSURE(ctx, map);
      for (int x = 0; x < 256; ++x) map[x] = bias[mask[x]];
      for (int j = 7; j <= 10; ++j) b.Tensor(j).dims->data[1] = 1;
      plan[b.Out(7)].mask_scores = map;
      plan[b.Out(7)].fused = plan[b.Out(10)].fused = b.ops + 7;
      plan[b.Out(8)].skip = plan[b.Out(9)].skip = true;
      b.Tensor(10).data.int8 = masked_row;
#ifdef __riscv
      bert::PlanBatch(b.ops[14].node, b.Tensor(10), b.Tensor(13), b.Tensor(14),
                      bert::Batch::Shared);
#endif
    } else {
      plan[b.Out(7)].fill = true;
      plan[b.Out(7)].value = score;
    }
    TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(14), 2));
    TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(15), 1));
    TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(16), 0));
    TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(17), 0));
    if (i + 42 < count - 2 && b.ClsOnly()) {
      cls_residual = &ops[i + 18].node;
      // ClsOnly checked that the slice takes token zero. Both remaining
      // axes must also be complete forward ranges to share the input.
      const auto& slice = *static_cast<const TfLiteStridedSliceParams*>(
          b.ops[42].node.builtin_data);
      const auto& stride = b.tensors[b.In(42, 3)];
      if (slice.begin_mask == 5 && slice.end_mask == 5 &&
          stride.type == kTfLiteInt32 && stride.data.i32[0] == 1 &&
          stride.data.i32[2] == 1 && b.Tensor(42).type == kTfLiteInt8 &&
          HasShape(b.Tensor(42), {1, 512}) && plan[b.Out(42)].consumers == 1)
        cls_view = &b.ops[42].node;
      for (int j = 18; j < 42; ++j)
        TF_LITE_ENSURE(ctx, Resize(ctx, b.Tensor(j), 1));
    }
    i += 18;
  }
  PlanMask(ctx, {ops, allocations->tensors}, count);
#ifdef __riscv
  PlanClassifier({ops + count - 2, allocations->tensors});
  PlanNorms(ops, allocations->tensors, count);
  PlanFfn(ops, allocations->tensors, count);
  PlanPackedTails(ops, count);
  PlanCompression(ops, allocations->tensors, count);
  // Consecutive NPU operations can share a cache handoff. Link only
  // neighboring kernels that leave all tensor bytes untouched on the CPU.
  // The skipped copies and normalization arithmetic are part of the
  // producer. Any CPU fallback breaks the chain at run time.
  for (int i = 0; i < count; ++i) {
    const Block b{ops + i, allocations->tensors};
    auto& current = plan[b.Out(0)];
    if (current.skip) continue;
    // Q, Q*K, the fused score transformation and V are consecutive
    // DMA users for a fixed mask. A runtime score table would instead
    // require a fresh fence once the CPU has filled it.
    if (current.layout == 2 && i + 8 < count &&
        b.Code(3) == BuiltinOperator_BATCH_MATMUL &&
        plan[b.Out(4)].fixed_scores && plan[b.Out(8)].layout == 1) {
      auto& product = plan[b.Out(3)];
      auto& score = plan[b.Out(4)];
      current.next = &product;
      product.next = &score;
      score.next = &plan[b.Out(8)];
      continue;
    }
    int step = 1;
    if (current.norm) {
      step = b.Code(0) == BuiltinOperator_GATHER ? 12 : 11;
    } else if (current.layout) {
      step = 3;
    } else if (b.Code(0) != BuiltinOperator_FULLY_CONNECTED) {
      continue;
    }
    if (i + step >= count) continue;
    // A constant attention block can go straight to V. Its Q, K and
    // score transforms are elided, and the uniform mask path only sets
    // a probability pointer. EvalMul cancels this link on CPU fallback.
    if (current.norm && i + step + 11 < count && plan[b.Out(step)].skip &&
        plan[b.Out(step + 7)].mask_scores && plan[b.Out(step + 11)].layout == 1 &&
        b.In(step + 11) == b.Out(step - 1))
      step += 11;
    // The final normalization owns an independent 512-byte row. The
    // slice is a view of that same row even on normalization fallback.
    if (current.norm && current.norm->single && i + step + 1 < count &&
        &b.ops[step].node == cls_view &&
        b.Code(step + 1) == BuiltinOperator_FULLY_CONNECTED &&
        b.In(step + 1) == b.Out(step)) {
      static TfLiteRegistration view;
      view = *b.ops[step].registration;
      view.invoke = EvalElided;
      b.ops[step].registration = &view;
      b.Tensor(step).data.int8 = current.norm->output;
      ++step;
    }
    auto& next = plan[b.Out(step)];
    // A packed P*V needs no CPU transpose before the custom instruction.
    if (!next.skip && (b.Code(step) == BuiltinOperator_FULLY_CONNECTED ||
                       next.layout == 4 ||
                       (next.norm && b.Code(step) == BuiltinOperator_ADD)))
      current.next = &next;
  }
  // All flags already set by Prepare are permanent consequences of the
  // checked dataflow and quantization. Keep every registration's metadata.
  static TfLiteRegistration elided[128];
  const TfLiteRegistration* originals[128];
  int num_elided = 0;
  for (int i = 0; i < count && num_elided < 128; ++i) {
    if (plan[Output(ops[i].node)].skip) {
      int slot = 0;
      while (slot < num_elided && originals[slot] != ops[i].registration) ++slot;
      if (slot == num_elided) {
        originals[num_elided++] = ops[i].registration;
        elided[slot] = *ops[i].registration;
        elided[slot].invoke = EvalElided;
      }
      ops[i].registration = &elided[slot];
    }
  }
#endif
  return kTfLiteOk;
}

TfLiteStatus EvalFc(TfLiteContext* ctx, TfLiteNode* node) {
  if (bert::SkipAttentionNode(node)) return kTfLiteOk;
  bert::BeginGemm(node);
#ifdef __riscv
  if (node == classifier.node &&
      BertGemm(classifier.params, 1, 512, 4, classifier.input->data.int8,
               classifier.weights, nullptr, classifier.result)) {
    bert::EndGemm();
    return kTfLiteOk;
  }
  if (active_gemm && active_gemm->ffn) {
    const auto& run = *active_gemm->ffn;
    bool done = RunFfn(run);
    run.projection->skip = done;
    if (done) {
      bert::EndGemm();
      return kTfLiteOk;
    }
    // The intermediate has no DDR copy. Always regenerate
    // the full tensor before the ordinary second FC reads it.
    bert::BeginGemm(node);
  }
  if (const auto* s = active_gemm ? active_gemm->stream : nullptr) {
    if (s->input && RunStream(*s, active_gemm->layout)) {
      bert::EndGemm();
      return kTfLiteOk;
    }
  }
#endif
  TfLiteStatus status = fc.invoke(ctx, node);
  bert::EndGemm();
  return status;
}

TfLiteStatus EvalMul(TfLiteContext* ctx, TfLiteNode* node) {
  if (bert::SkipAttentionNode(node)) return kTfLiteOk;
  int id = Output(*node);
  if (id < kMaxTensors && plan[id].fused) {
    const auto* ops = plan[id].fused;
    const auto* lookup = plan[id].fixed_scores;
    const uint8_t* mask = lookup ? nullptr :
        micro::GetEvalInput(ctx, &ops[1].node, 1)->data.uint8;
    const auto* src = micro::GetEvalInput(ctx, node, 0)->data.uint8;
    // Compose three already rounded integer lookups for a uniform mask.
    // Keep column-dependent masks exact as well.
    const auto* heads = plan[id].heads;
    bool uniform = lookup || !heads || heads->uniform;
    if (!lookup && !heads)
      for (int j = 1; j < kTokens; ++j) uniform &= mask[j] == mask[0];
    uint8_t skip = heads ? heads->skip : 0;
    alignas(32) int8_t temporary[256 + 128];
    plan[Output(ops[3].node)].skip = false;
    if (const auto* map = plan[id].mask_scores) {
      auto* out = micro::GetEvalOutput(ctx, &ops[3].node, 0);
      out->data.int8 = uniform ? uniform_row : masked_row;
      plan[Output(ops[3].node)].skip = uniform;
      if (!uniform) {
        dma_next = nullptr;
        dma_resident = nullptr;
        for (int j = 0; j < kTokens; ++j) scores[j] = map[mask[j]];
      }
      return kTfLiteOk;
    }
    if (uniform) {
      if (!lookup) {
        ScoreTable(ops, mask[0], temporary);
        lookup = temporary;
      }
#ifdef __riscv
      const bool owned = dma_next == &plan[id];
      dma_next = nullptr;
      dma_resident = nullptr;
      if (skip == 255 || BertScores(src, lookup, probabilities, skip, owned)) {
        // With every head elided, no DMA command has consumed a handoff.
        if (skip != 255 || owned) dma_next = plan[id].next;
        plan[Output(ops[3].node)].skip = true;
        return kTfLiteOk;
      }
#endif
    }
    for (int r = 0; r < 8 * kTokens; ++r, src += 128) {
      auto* row = scores + r * kTokens;
      if ((skip >> (r / kTokens)) & 1) {
        // Q*K was elided. A tied row is sufficient on software fallback.
        memset(row, 0, kTokens);
      } else if (uniform) {
        for (int j = 0; j < kTokens; ++j) row[j] = lookup[src[j]];
      } else {
        const auto* scale = Data<OpDataMul>(ops[0]).table;
        const auto* add_mask = Data<OpDataAdd>(ops[1]).table;
        const auto* bias = Data<OpDataAdd>(ops[2]).table;
        for (int j = 0; j < kTokens; ++j)
          row[j] = bias[add_mask[(scale[src[j]] << 8) | mask[j]]];
      }
    }
    return kTfLiteOk;
  }
  if (id < kMaxTensors && plan[id].fill) {
    auto* out = micro::GetEvalOutput(ctx, node, 0);
    memset(out->data.int8, plan[id].value, 8 * kTokens);
    return kTfLiteOk;
  }
  return mul.invoke(ctx, node);
}

TfLiteStatus EvalAdd(TfLiteContext* ctx, TfLiteNode* node) {
  if (bert::SkipAttentionNode(node)) return kTfLiteOk;
#ifdef __riscv
  const int id = Output(*node);
  if (id < kMaxTensors && plan[id].norm) {
    const auto& run = *plan[id].norm;
    const auto* a = run.lhs->data.int8;
    const auto* b = run.rhs->data.int8;
    // The single-row path consumes only the first residual token. If a
    // command fails, all ten remaining nodes use their ordinary kernels.
    bool done = BertNorm(a, b, run.output, &run.descriptor, run.broadcast,
                         nullptr, dma_next == &plan[id], run.single);
    dma_next = done ? plan[id].next : nullptr;
    dma_resident = dma_next && !run.single ? run.output : nullptr;
    norm_done = done;
    if (done) return kTfLiteOk;
  }
#endif
  if (node != cls_residual) return add.invoke(ctx, node);
  // The residual is still needed at full length by the V projection.
  auto* rhs = ctx->GetEvalTensor(ctx, node->inputs->data[1]);
  auto* full = rhs->dims;
  rhs->dims = micro::GetEvalOutput(ctx, node, 0)->dims;
  TfLiteStatus status = add.invoke(ctx, node);
  rhs->dims = full;
  return status;
}

// diff_min == 0 means only ties with the row maximum survive. Each of them
// contributes exp(0), so a row of N zeros reproduces exactly the reciprocal,
// rounding and saturation of the reference kernel for N ties.
TfLiteStatus PrepareSoftmax(TfLiteContext* ctx, TfLiteNode* node) {
  TF_LITE_ENSURE_OK(ctx, softmax.prepare(ctx, node));
  const auto& params = *static_cast<const SoftmaxParams*>(node->user_data);
  if (micro::GetEvalInput(ctx, node, 0)->type == kTfLiteInt8 &&
      micro::GetEvalOutput(ctx, node, 0)->type == kTfLiteInt8 &&
      !params.diff_min && probability[1] == 0) {
    int8_t zero[kTokens] = {}, result[kTokens];
    for (int n = 1; n <= kTokens; ++n) {
      RuntimeShape shape(1, n);
      reference_ops::Softmax(params, shape, zero, shape, result);
      probability[n] = result[0];
    }
    memset(uniform_row, probability[kTokens], kTokens);
    memset(uniform_row + kTokens, -128, sizeof(uniform_row) - kTokens);
  }
  return kTfLiteOk;
}

TfLiteStatus EvalSoftmax(TfLiteContext* ctx, TfLiteNode* node) {
  if (bert::SkipAttentionNode(node)) return kTfLiteOk;
  const auto* input = micro::GetEvalInput(ctx, node, 0);
  auto* output = micro::GetEvalOutput(ctx, node, 0);
  const auto& params = *static_cast<const SoftmaxParams*>(node->user_data);
  const int last = input->dims->size - 1;
  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      params.diff_min != 0 || input->dims->data[last] != kTokens)
    return softmax.invoke(ctx, node);
  int id = Output(*node);
  auto* src = id < kMaxTensors && plan[id].fused ? scores : input->data.int8;
  auto* dst = output->data.int8;
  const int rows = micro::GetTensorShape(input).FlatSize() / kTokens;
  const int stride = output->dims->data[last];
  for (int i = 0; i < rows; ++i, src += kTokens, dst += stride) {
    int8_t peak = src[0];
    int ties = 1;
    for (int j = 1; j < kTokens; ++j) {
      if (src[j] > peak) {
        peak = src[j];
        ties = 1;
      } else {
        ties += src[j] == peak;
      }
    }
    int8_t value = probability[ties];
    if (ties == kTokens) {
      memset(dst, value, kTokens);
    } else {
      for (int j = 0; j < kTokens; ++j)
        dst[j] = src[j] == peak ? value : -128;
    }
    // -128 is the exact quantized zero required by int8 SoftmaxPrepare.
    for (int j = kTokens; j < stride; ++j) dst[j] = -128;
  }
  return kTfLiteOk;
}
}  // namespace

// A gather feeding only the first residual can read embeddings directly
// into the residual engine. The fallback recomputes the original operators.
bool tflite::bert::GatherNorm(TfLiteContext* ctx, TfLiteNode* node) {
#ifdef __riscv
  const int id = Output(*node);
  if (id < kMaxTensors && plan[id].norm) {
    const auto& run = *plan[id].norm;
    const auto* table = micro::GetEvalInput(ctx, node, 0)->data.int8;
    const auto* ids = micro::GetEvalInput(ctx, node, 1)->data.i32;
    const auto* position = run.rhs->data.int8;
    bool done = BertNorm(table, position, run.output, &run.descriptor, false, ids);
    dma_next = done ? plan[id].next : nullptr;
    dma_resident = dma_next ? run.output : nullptr;
    norm_done = done;
    plan[Output(run.ops[0].node)].skip = done;
    return done;
  }
#endif
  return false;
}

void tflite::bert::BeginGemm(const TfLiteNode* node) {
  const int id = Output(*node);
  active_gemm = id < kMaxTensors ? &plan[id] : nullptr;
#ifdef __riscv
  if (active_gemm && !active_gemm->layout && active_gemm->heads) {
    auto& h = *active_gemm->heads;
    // The mask broadcasts over heads and queries. Both packed producers
    // must have completed in hardware for their row norms to be current.
    h.uniform = true;
    if (h.mask) {
      const auto* mask = h.mask->data.uint8;
      for (int j = 1; j < kTokens; ++j) h.uniform &= mask[j] == mask[0];
    }
    h.skip = 0;
    if (h.uniform && plan[h.q].skip && plan[h.k].skip) {
      uint32_t bits = cfu_op0_hw(16, uint32_t(h.limit), uint32_t(h.limit >> 32));
      if (bits <= 255) h.skip = bits;
    }
  }
#endif
  if (active_gemm && active_gemm->layout) {
#ifdef __riscv
    packed_done = false;
#endif
    if (active_gemm->shared_product)
      plan[Output(*active_gemm->shared_product)].skip = false;
    plan[active_gemm->first_copy].skip = false;
    plan[active_gemm->second_copy].skip = false;
  }
}

void tflite::bert::EndGemm() { active_gemm = nullptr; }

uint32_t tflite::bert::UniformRange() {
  const auto* h = active_gemm ? active_gemm->heads : nullptr;
  return h && h->uniform && !active_gemm->layout ? h->range : 0;
}

void tflite::bert::MarkUniform(int head) {
  active_gemm->heads->skip |= 1u << head;
}

uint8_t tflite::bert::UniformHeads() {
  return active_gemm && active_gemm->heads ? active_gemm->heads->skip : 0;
}

const int8_t* tflite::bert::UniformRow() { return uniform_row; }

bool tflite::bert::HasValueSums(const int8_t* values) {
  return active_gemm && active_gemm->layout == 4 && dma_next == active_gemm &&
         values && dma_resident == values;
}

// Consume the handoff before checking parameters, so even a rejected
// command forces a fresh fence after the software fallback.
bool tflite::bert::ContinueGemm(const int8_t* input, bool* resident) {
  const bool owned = active_gemm && active_gemm == dma_next;
  *resident = owned && input && input == dma_resident;
  dma_next = nullptr;
  dma_resident = nullptr;
  return owned;
}

void tflite::bert::FinishGemmDma(const int8_t* resident) {
  dma_next = active_gemm ? active_gemm->next : nullptr;
  dma_resident = dma_next ? resident : nullptr;
}

#ifdef __riscv
const int8_t* tflite::bert::CompressedWeights(const int8_t* weights,
                                              const int32_t* bias, int rows, int cols) {
  const auto* s = active_gemm ? active_gemm->stream : nullptr;
  return s && s->original == weights && s->bias == bias && s->rows == rows &&
                 s->cols == cols ? s->packed : nullptr;
}
#endif

int tflite::bert::GemmLayout() { return active_gemm ? active_gemm->layout : 0; }

int8_t* tflite::bert::GemmDestination() {
  return active_gemm ? PackedBuffer(active_gemm->layout) : nullptr;
}

void tflite::bert::PackedGemmDone() {
  if (active_gemm) {
#ifdef __riscv
    packed_done = true;
#endif
    plan[active_gemm->first_copy].skip = true;
    plan[active_gemm->second_copy].skip = true;
  }
}

bool tflite::bert::PackedAttentionNode(const TfLiteNode* node) {
  int id = Output(*node);
  return id < kMaxTensors && plan[id].packed;
}

bool tflite::bert::SkipAttentionNode(const TfLiteNode* node) {
  int id = Output(*node);
  return id < kMaxTensors && plan[id].skip;
}

void tflm_register_project_ops(ProjectOpResolver* resolver) {
    memset(plan, 0, sizeof(plan));
    dma_next = nullptr;
    dma_resident = nullptr;
    cls_residual = nullptr;
#ifdef __riscv
    classifier.node = nullptr;
#endif
    active_gemm = nullptr;
    fc = tflite::Register_FULLY_CONNECTED();
    add = tflite::Register_ADD();
    mul = tflite::Register_MUL();
    softmax = tflite::Register_SOFTMAX();
    auto projection = fc;
    auto residual = add;
    auto scale = mul;
    auto attention = softmax;
    projection.prepare = PlanAttention;
    projection.invoke = EvalFc;
    residual.invoke = EvalAdd;
    scale.invoke = EvalMul;
    attention.prepare = PrepareSoftmax;
    attention.invoke = EvalSoftmax;

    resolver->AddAdd(residual);
    resolver->AddBatchMatMul();
    resolver->AddCast();
    resolver->AddDequantize();
    resolver->AddFullyConnected(projection);
    resolver->AddGather();
    resolver->AddMean();
    resolver->AddMul(scale);
    resolver->AddQuantize();
    resolver->AddReshape();
    resolver->AddRsqrt();
    resolver->AddSoftmax(attention);
    resolver->AddSquaredDifference();
    resolver->AddStridedSlice();
    resolver->AddSub();
    resolver->AddTanh();
    resolver->AddTranspose();
    resolver->AddRelu();
}
