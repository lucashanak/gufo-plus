#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp decode-width projections (one to eight token rows) over F32, F16
// and BF16 weights: one wave per weight row, the row read once while the
// tokens accumulate in registers. They follow the operator formulas in
// reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

/// One wave per weight row, kSmallGemmRows rows per block: the row is read
/// once (four consecutive elements per lane per step) while up to eight
/// tokens accumulate in registers, then a wave reduction per token.
constexpr unsigned kSmallGemmRows = 4;

template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false, unsigned kWideSteps = 0>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{blockIdx.y} * tokens * k;
    out += std::size_t{blockIdx.y} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  SmallGemmRow<type, tokens, kWhole, kWideSteps>(w, x, out, m, k, row, lane);
}

/// Two projections of one input in one launch (the shared expert's gate and
/// up rows): waves of the first m_a rows run SmallGemmKernel's row for `a`,
/// the others for `b`, so each output is the same as its own launch.
template<WeightType type, unsigned tokens, bool kWhole>
__global__ void SmallGemmPairKernel(const void* a, const void* b,
                                    const float* x, float* out_a, float* out_b,
                                    std::uint32_t m_a, std::uint32_t m_b,
                                    std::uint32_t k) {
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row < m_a) {
    SmallGemmRow<type, tokens, kWhole>(a, x, out_a, m_a, k, row, lane);
  } else if (row - m_a < m_b) {
    SmallGemmRow<type, tokens, kWhole>(b, x, out_b, m_b, k, row - m_a, lane);
  }
}

template<WeightType type, unsigned tokens>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream) {
  if constexpr (type != WeightType::kQ8_0) {
    // Rows of whole four-step passes (K 2560: router and GDN alpha/beta in
    // F16, indexer in BF16) take the unchecked vector loads, four steps at a
    // time at any width: the same products in the same order.
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                          reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0;
    if constexpr (type == WeightType::kF16 && tokens == 1) {
      // F16 projections of 2048+ rows (BF16 ones uploaded as F16): a lane's
      // whole K stride in flight (2048: 16 loads; tg128 29.5 -> 31.9 tok/s
      // on UD-Q8_K_XL). Routers and gates stay below.
      if (aligned && m >= 2048 && k % (32 * 4 * 16) == 0) {
        hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true, 16>),
                           dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                           dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m,
                           k);
        return;
      }
    }
    if (aligned && k % (32 * 4 * 4) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
    // The hyper-connection up projection of either geometry is 256 or 320
    // wide: two whole steps still load four elements per lane at a time.
    if (aligned && k % (32 * 4 * 2) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true, 2>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
  }
  hipLaunchKernelGGL((SmallGemmKernel<type, tokens>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

/// Token rows per column of a whole-pass launch over eight or more rows.
/// Every group width gives each token the same products in the same order
/// (SmallGemmRow); it only sets how many waves share a weight row's loads.
/// Projections under 512 rows (router 257, GDN alpha/beta 64) fill too few
/// blocks with eight-row groups: two-row groups ran them 6-30 % faster at
/// 16-24 rows, cold; wide ones keep eight (PLE key 8192: 0.43 against 0.61 ms).
unsigned SmallGemmGroupRows(std::uint32_t m) { return m < 512 ? 2 : 8; }

template<WeightType type, unsigned group, bool whole>
void LaunchSmallGemmGroups(const void* w, const float* x, float* out,
                           std::uint32_t m, std::uint32_t k,
                           std::uint32_t groups, hipStream_t stream) {
  hipLaunchKernelGGL((SmallGemmKernel<type, group, true, whole>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

/// Launches whole groups of `group` token rows; returns the rows consumed.
template<WeightType type, bool whole>
std::uint32_t SmallGemmGroups(const void* w, const float* x, float* out,
                              std::uint32_t tokens, std::uint32_t m,
                              std::uint32_t k, unsigned group,
                              hipStream_t stream) {
  if (group != 1 && group != 2 && group != 4)
    group = 8;
  const auto groups = tokens / group;
  if (groups == 0)
    return 0;
  switch (group) {
    case 1:
      LaunchSmallGemmGroups<type, 1, whole>(w, x, out, m, k, groups, stream);
      break;
    case 2:
      LaunchSmallGemmGroups<type, 2, whole>(w, x, out, m, k, groups, stream);
      break;
    case 4:
      LaunchSmallGemmGroups<type, 4, whole>(w, x, out, m, k, groups, stream);
      break;
    default:
      LaunchSmallGemmGroups<type, 8, whole>(w, x, out, m, k, groups, stream);
      break;
  }
  return groups * group;
}

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream, unsigned group = 0) {
  if (tokens > 8) {
    const auto consumed = SmallGemmGroups<type, false>(
        w, x, out, tokens, m, k, group != 0 ? group : 8, stream);
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

template<WeightType type>
bool SmallGemmWholeRowsForType(const void* w, const float* x, float* out,
                               std::uint32_t tokens, std::uint32_t m,
                               std::uint32_t k, hipStream_t stream,
                               unsigned group = 0) {
  // LaunchSmallGemm's whole-pass route, which a decode row of 1-8 tokens
  // takes alone: the same FMA chain per token at any group width.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (!aligned || k % (32 * 4 * 4) != 0)
    return false;
  if (tokens >= 8) {
    const auto consumed = SmallGemmGroups<type, true>(
        w, x, out, tokens, m, k, group != 0 ? group : SmallGemmGroupRows(m),
        stream);
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
  }
  if (tokens != 0)
    SmallGemmForType<type>(w, x, out, tokens, m, k, stream);
  return true;
}

}  // namespace

void SmallGemmGrouped(const void* w, WeightType type, const float* x,
                      float* out, std::uint32_t n_tokens, std::uint32_t m,
                      std::uint32_t k, unsigned group, bool whole,
                      hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      if (whole && SmallGemmWholeRowsForType<WeightType::kF32>(
                       w, x, out, n_tokens, m, k, stream, group))
        return;
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream, group);
    case WeightType::kBF16:
      if (whole && SmallGemmWholeRowsForType<WeightType::kBF16>(
                       w, x, out, n_tokens, m, k, stream, group))
        return;
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream, group);
    case WeightType::kF16:
      if (whole && SmallGemmWholeRowsForType<WeightType::kF16>(
                       w, x, out, n_tokens, m, k, stream, group))
        return;
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream, group);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

bool SmallGemmWholeRows(const void* w, WeightType type, const float* x,
                        float* out, std::uint32_t n_tokens, std::uint32_t m,
                        std::uint32_t k, hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmWholeRowsForType<WeightType::kF32>(w, x, out, n_tokens, m,
                                                         k, stream);
    case WeightType::kBF16:
      return SmallGemmWholeRowsForType<WeightType::kBF16>(w, x, out, n_tokens,
                                                          m, k, stream);
    case WeightType::kF16:
      return SmallGemmWholeRowsForType<WeightType::kF16>(w, x, out, n_tokens, m,
                                                         k, stream);
    default:
      return false;
  }
}

bool SmallGemmPair(const void* a, const void* b, WeightType type,
                   const float* x, float* out_a, float* out_b,
                   std::uint32_t n_tokens, std::uint32_t m_a, std::uint32_t m_b,
                   std::uint32_t k, hipStream_t stream) {
  // One decode row of F16 projections whose K is whole four-step passes.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(a) |
                        reinterpret_cast<std::uintptr_t>(b) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (type != WeightType::kF16 || n_tokens != 1 || !aligned ||
      k % (32 * 4 * 4) != 0)
    return false;
  hipLaunchKernelGGL((SmallGemmPairKernel<WeightType::kF16, 1, true>),
                     dim3((m_a + m_b + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, a, b, x, out_a,
                     out_b, m_a, m_b, k);
  return true;
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

}  // namespace gufo::models::qwen4exp::rocm
