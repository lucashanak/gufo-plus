// Qwen4-35B-A3B chunked Gated DeltaNet prefill (B4 go/no-go, December 12):
// the C = 32 WY form against the production GdnPrefillKernel (F16 output)
// over one prefill pass of each row count given (default 4096 16384).
//
// Prep (grid value heads x chunks, all chunks at once): normalized keys,
// cumulative log-decays G, A = tril(diag(beta) exp(G_i - G_j) K K^T, -1) and
// T = (I + A)^-1 diag(beta) by row-ordered forward substitution, all F32.
// Recurrence (one workgroup per value head, eight waves, wave w owning value
// rows 16w..16w+15 of the state as F32 WMMA accumulators): per chunk
//   W = T (K e^G), U = T V, V' = U - W S^T,
//   O = (Q e^G) S^T + tril(Q K^T e^(G_i - G_j)) V',
//   S = e^(G_C) S + V'^T (K e^(G_C - G_j)),
// with F16 WMMA operands and F32 accumulators, then the production epilogue.
//
// Checks: output and final state against the production kernel (relative
// RMS and worst element), and the row contract: a pass of n rows (n not a
// multiple of 32) gives its rows the same bits as a longer pass.
//
//   tools/bench/build.sh q4_gdn_chunk_bench && /tmp/q4_gdn_chunk_bench [rows ...]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp"

namespace q = gufo::models::qwen4exp::rocm;

// The wave64 W8A8 unit is not linked here and never called.
void q::W8A8GemmWave64(const void*, const void*, float*, std::size_t,
                       std::size_t, std::size_t, hipStream_t) {
  std::abort();
}
// GatedDeltaNet's alpha/beta projection is not linked here either.
void q::SmallGemm(const void*, q::WeightType, const float*, float*,
                  std::uint32_t, std::uint32_t, std::uint32_t, hipStream_t) {
  std::abort();
}

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr int kC = 32;          // chunk rows
constexpr int kD = 128;         // head dimension
constexpr int kWide = kD + 8;   // F16 row stride of [32][128] tiles
constexpr int kNarrow = kC + 8; // F16 row stride of [128][32] tiles

// ---- prep: T diag(beta) and G per (value head, chunk) ----------------------
__launch_bounds__(256) __global__
    void GdnChunkPrepKernel(const float* conv_out, const float* alpha_beta,
                            const float* a, const float* dt,
                            std::uint32_t n_tokens, std::uint32_t k_heads,
                            std::uint32_t v_heads, float eps, float* t_out,
                            float* g_out) {
  const int h = blockIdx.x;
  const int c = blockIdx.y;
  const int tid = threadIdx.x;
  const int kh = h % k_heads;
  const int channels = 2 * k_heads * kD + v_heads * kD;
  __shared__ float s_k[kC][kD + 1];
  __shared__ float s_a[kC][kC + 1];
  __shared__ float s_g[kC];
  __shared__ float s_beta[kC];
  {
    const int i = tid / 8;
    const int seg = tid % 8;
    const int t = c * kC + i;
    const bool live = t < static_cast<int>(n_tokens);
    float kv[16];
    float ks = 0.0F;
    const float* krow =
        conv_out + static_cast<std::size_t>(t) * channels + (k_heads + kh) * kD;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      kv[e] = live ? krow[seg * 16 + e] : 0.0F;
      ks = __builtin_fmaf(kv[e], kv[e], ks);
    }
    ks += XorLane(ks, 1);
    ks += XorLane(ks, 2);
    ks += XorLane(ks, 4);
    const float inv_k = rsqrtf(ks + eps);
#pragma unroll
    for (int e = 0; e < 16; ++e)
      s_k[i][seg * 16 + e] = kv[e] * inv_k;
  }
  if (tid < kC) {
    const int t = c * kC + tid;
    const bool live = t < static_cast<int>(n_tokens);
    const float* ab = alpha_beta + static_cast<std::size_t>(t) * 2 * v_heads;
    s_g[tid] = live ? a[h] * SoftplusF(ab[h] + dt[h]) : 0.0F;
    s_beta[tid] = live ? SigmoidF(ab[v_heads + h]) : 0.0F;
  }
  __syncthreads();
  if (tid == 0) {
    float run = 0.0F;
    for (int i = 0; i < kC; ++i) {
      run += s_g[i];
      s_g[i] = run;
    }
  }
  __syncthreads();
  for (int p = tid; p < kC * kC; p += 256) {
    const int i = p / kC;
    const int j = p % kC;
    float v = 0.0F;
    if (j < i) {
      float dot = 0.0F;
      for (int e = 0; e < kD; ++e)
        dot = __builtin_fmaf(s_k[i][e], s_k[j][e], dot);
      v = s_beta[i] * __expf(s_g[i] - s_g[j]) * dot;
    }
    s_a[i][j] = v;
  }
  __syncthreads();
  if (tid < kC) {
    // Column `tid` of T = (I + A)^-1, row by row.
    const int col = tid;
    float tc[kC];
#pragma unroll
    for (int i = 0; i < kC; ++i) {
      float v = i == col ? 1.0F : 0.0F;
#pragma unroll
      for (int j = 0; j < i; ++j)
        v = __builtin_fmaf(-s_a[i][j], tc[j], v);
      tc[i] = v;
    }
    float* dst = t_out + (static_cast<std::size_t>(h) * gridDim.y + c) * kC * kC;
#pragma unroll
    for (int i = 0; i < kC; ++i)
      dst[i * kC + col] = tc[i] * s_beta[col];
    g_out[(static_cast<std::size_t>(h) * gridDim.y + c) * kC + col] = s_g[col];
  }
}

// v3b prep: one block per (key head, chunk) for both value heads that share
// the key head (h = kh and kh + k_heads). The key dot products are computed
// once, four per thread in a 2 x 2 block (one LDS read per FMA instead of
// two), each in the same order as GdnChunkPrepKernel, and the two
// substitutions run in parallel waves: T and G are bit-identical to it.
__launch_bounds__(256) __global__
    void GdnChunkPrepKernel2(const float* conv_out, const float* alpha_beta,
                             const float* a, const float* dt,
                             std::uint32_t n_tokens, std::uint32_t k_heads,
                             std::uint32_t v_heads, float eps, float* t_out,
                             float* g_out) {
  const int kh = blockIdx.x;
  const int c = blockIdx.y;
  const int tid = threadIdx.x;
  const int channels = 2 * k_heads * kD + v_heads * kD;
  __shared__ float s_k[kC][kD + 1];
  __shared__ float s_d[kC][kC + 1];
  __shared__ float s_a[2][kC][kC + 1];
  __shared__ float s_g[2][kC];
  __shared__ float s_beta[2][kC];
  {
    const int i = tid / 8;
    const int seg = tid % 8;
    const int t = c * kC + i;
    const bool live = t < static_cast<int>(n_tokens);
    float kv[16];
    float ks = 0.0F;
    const float* krow =
        conv_out + static_cast<std::size_t>(t) * channels + (k_heads + kh) * kD;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      kv[e] = live ? krow[seg * 16 + e] : 0.0F;
      ks = __builtin_fmaf(kv[e], kv[e], ks);
    }
    ks += XorLane(ks, 1);
    ks += XorLane(ks, 2);
    ks += XorLane(ks, 4);
    const float inv_k = rsqrtf(ks + eps);
#pragma unroll
    for (int e = 0; e < 16; ++e)
      s_k[i][seg * 16 + e] = kv[e] * inv_k;
  }
  if (tid < 2 * kC) {
    const int hh = tid / kC;
    const int row = tid % kC;
    const int h = kh + hh * static_cast<int>(k_heads);
    const int t = c * kC + row;
    const bool live = t < static_cast<int>(n_tokens);
    const float* ab = alpha_beta + static_cast<std::size_t>(t) * 2 * v_heads;
    s_g[hh][row] = live ? a[h] * SoftplusF(ab[h] + dt[h]) : 0.0F;
    s_beta[hh][row] = live ? SigmoidF(ab[v_heads + h]) : 0.0F;
  }
  __syncthreads();
  if (tid % kC == 0 && tid < 2 * kC) {
    const int hh = tid / kC;
    float run = 0.0F;
    for (int i = 0; i < kC; ++i) {
      run += s_g[hh][i];
      s_g[hh][i] = run;
    }
  }
  {
    const int bi = tid / 16;
    const int bj = tid % 16;
    if (bj <= bi) {
      const int i0 = 2 * bi;
      const int j0 = 2 * bj;
      float d00 = 0.0F, d01 = 0.0F, d10 = 0.0F, d11 = 0.0F;
      for (int e = 0; e < kD; ++e) {
        const float a0 = s_k[i0][e], a1 = s_k[i0 + 1][e];
        const float b0 = s_k[j0][e], b1 = s_k[j0 + 1][e];
        d00 = __builtin_fmaf(a0, b0, d00);
        d01 = __builtin_fmaf(a0, b1, d01);
        d10 = __builtin_fmaf(a1, b0, d10);
        d11 = __builtin_fmaf(a1, b1, d11);
      }
      s_d[i0][j0] = d00;
      s_d[i0][j0 + 1] = d01;
      s_d[i0 + 1][j0] = d10;
      s_d[i0 + 1][j0 + 1] = d11;
    }
  }
  __syncthreads();
  for (int p = tid; p < 2 * kC * kC; p += 256) {
    const int hh = p / (kC * kC);
    const int i = (p / kC) % kC;
    const int j = p % kC;
    s_a[hh][i][j] = j < i ? s_beta[hh][i] * __expf(s_g[hh][i] - s_g[hh][j]) * s_d[i][j]
                          : 0.0F;
  }
  __syncthreads();
  if (tid < 2 * kC) {
    const int hh = tid / kC;
    const int h = kh + hh * static_cast<int>(k_heads);
    const int col = tid % kC;
    float tc[kC];
#pragma unroll
    for (int i = 0; i < kC; ++i) {
      float v = i == col ? 1.0F : 0.0F;
#pragma unroll
      for (int j = 0; j < i; ++j)
        v = __builtin_fmaf(-s_a[hh][i][j], tc[j], v);
      tc[i] = v;
    }
    float* dst = t_out + (static_cast<std::size_t>(h) * gridDim.y + c) * kC * kC;
#pragma unroll
    for (int i = 0; i < kC; ++i)
      dst[i * kC + col] = tc[i] * s_beta[hh][col];
    g_out[(static_cast<std::size_t>(h) * gridDim.y + c) * kC + col] = s_g[hh][col];
  }
}

// ---- recurrence --------------------------------------------------------------
// Sixteen halves from 16-byte aligned LDS (kernels_attention's LoadFrag).
__device__ __forceinline__ v16h LoadFrag16(const _Float16* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// A fragment: row (l % 16) of a row-major F16 tile, 16 K values.
__device__ __forceinline__ v16h FragRow(const _Float16* base, int stride,
                                        int row0, int k0) {
  const int lane = threadIdx.x & 31;
  return LoadFrag16(base + ((row0 + (lane & 15)) * stride) + k0);
}

// B fragment of an accumulator tile D[m][n] (lane: n = l % 16, m = 2r + l/16)
// as rows n with K = m: the halves swap their eight values.
__device__ __forceinline__ v16h FragFromAcc(const v8f& acc) {
  const int half = (threadIdx.x & 31) >> 4;
  v16h f;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float other = XorLane(acc[r], 16);
    f[2 * r] = static_cast<_Float16>(half ? other : acc[r]);
    f[2 * r + 1] = static_cast<_Float16>(half ? acc[r] : other);
  }
  return f;
}

// Accumulator tile to a row-major buffer: element (m, n) at m * stride + n.
template<typename T>
__device__ __forceinline__ void StoreAcc(const v8f& acc, T* base, int stride,
                                         int m0, int n0) {
  const int lane = threadIdx.x & 31;
  const int n = lane & 15;
  const int half = lane >> 4;
#pragma unroll
  for (int r = 0; r < 8; ++r)
    base[(m0 + 2 * r + half) * stride + n0 + n] = static_cast<T>(acc[r]);
}

struct ChunkLds {
  union {
    struct {
      _Float16 khat[kC][kWide];
      _Float16 qhat[kC][kWide];
    } in;
    float o[kC][kD + 4];
  } u;
  _Float16 qg[kC][kWide];
  _Float16 kt[kD][kNarrow];  // K e^G, then K e^(G_C - G)
  _Float16 vt[kD][kNarrow];
  _Float16 w[kC][kWide];
  _Float16 m[kC][kNarrow];
  _Float16 tb[kC][kNarrow];
  float g[kC];
};

// kLoads false: q, k, v and z come from registers (timing probe of the
// recurrence without its global reads; the output is meaningless).
template<bool kLoads = true>
__launch_bounds__(256) __global__ void GdnChunkKernel(
    const float* conv_out, const float* t_in, const float* g_in,
    const float* z, std::uint32_t z_stride, const float* norm_w, float* state,
    __half* out_half, std::uint32_t n_tokens, std::uint32_t n_chunks,
    std::uint32_t k_heads, std::uint32_t v_heads, float eps) {
  extern __shared__ __attribute__((aligned(16))) unsigned char lds_raw[];
  ChunkLds& L = *reinterpret_cast<ChunkLds*>(lds_raw);
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int kh = h % k_heads;
  const int channels = 2 * k_heads * kD + v_heads * kD;
  const int v0 = wave * 16;  // this wave's value rows

  // S^T tiles: acc[kt] = D[m = key kt*16..][n = value v0..v0+15].
  v8f s_acc[8];
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    const float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        s_acc[kt][r] = st[(v0 + n) * kD + kt * 16 + 2 * r + half];
  }
  v16h s_frag[8];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt)
    s_frag[kt] = FragFromAcc(s_acc[kt]);

  float nw[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    nw[r] = norm_w[r * 32 + lane];

  for (std::uint32_t c = 0; c < n_chunks; ++c) {
    const float* tb_src = t_in + (static_cast<std::size_t>(h) * n_chunks + c) * kC * kC;
    const float* g_src = g_in + (static_cast<std::size_t>(h) * n_chunks + c) * kC;
    if (tid < kC)
      L.g[tid] = g_src[tid];
    for (int p = tid; p < kC * kC; p += 256)
      L.tb[p / kC][p % kC] = static_cast<_Float16>(tb_src[p]);
    __syncthreads();
    const int live_rows = min(kC, static_cast<int>(n_tokens) - static_cast<int>(c) * kC);
    const float g_last = L.g[live_rows - 1];
    {
      const int i = tid / 8;
      const int seg = tid % 8;
      const int t = static_cast<int>(c) * kC + i;
      const bool live = i < live_rows;
      const float* row = conv_out + static_cast<std::size_t>(t) * channels;
      float qv[16];
      float kv[16];
      float vv[16];
      float qs = 0.0F;
      float ks = 0.0F;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        if constexpr (kLoads) {
          qv[e] = live ? row[kh * kD + seg * 16 + e] : 0.0F;
          kv[e] = live ? row[(k_heads + kh) * kD + seg * 16 + e] : 0.0F;
          vv[e] = live ? row[(2 * k_heads + h) * kD + seg * 16 + e] : 0.0F;
        } else {
          qv[e] = live ? 0.01F * static_cast<float>((i + e) & 7) : 0.0F;
          kv[e] = live ? 0.01F * static_cast<float>((i * 3 + e) & 7) : 0.0F;
          vv[e] = live ? 0.01F * static_cast<float>((i * 5 + e) & 7) : 0.0F;
        }
        qs = __builtin_fmaf(qv[e], qv[e], qs);
        ks = __builtin_fmaf(kv[e], kv[e], ks);
      }
      qs += XorLane(qs, 1);
      ks += XorLane(ks, 1);
      qs += XorLane(qs, 2);
      ks += XorLane(ks, 2);
      qs += XorLane(qs, 4);
      ks += XorLane(ks, 4);
      const float inv_k = rsqrtf(ks + eps);
      const float q_scale = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(kD));
      const float eg = live ? __expf(L.g[i]) : 0.0F;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int d = seg * 16 + e;
        const float kn = kv[e] * inv_k;
        const float qn = qv[e] * q_scale;
        L.u.in.khat[i][d] = static_cast<_Float16>(kn);
        L.u.in.qhat[i][d] = static_cast<_Float16>(qn);
        L.qg[i][d] = static_cast<_Float16>(qn * eg);
        L.kt[d][i] = static_cast<_Float16>(kn * eg);
        L.vt[d][i] = static_cast<_Float16>(vv[e]);
      }
    }
    __syncthreads();
    // M = tril(Q K^T e^(G_i - G_j)) on waves 0-3; W = T (K e^G) on 4-7.
    if (wave < 4) {
      const int mt = wave >> 1;
      const int nt = wave & 1;
      v8f acc = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks)
        acc = Wmma(FragRow(&L.u.in.qhat[0][0], kWide, mt * 16, ks * 16),
                   FragRow(&L.u.in.khat[0][0], kWide, nt * 16, ks * 16), acc);
      const int n = lane & 15;
      const int half = lane >> 4;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = mt * 16 + 2 * r + half;
        const int j = nt * 16 + n;
        L.m[i][j] = static_cast<_Float16>(
            j <= i ? acc[r] * __expf(L.g[i] - L.g[j]) : 0.0F);
      }
    } else {
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int tile = (wave - 4) * 4 + x;  // 16 tiles: 2 rows x 8 keys
        const int mt = tile >> 3;
        const int nt = tile & 7;
        v8f acc = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          acc = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                     FragRow(&L.kt[0][0], kNarrow, nt * 16, ks * 16), acc);
        StoreAcc(acc, &L.w[0][0], kWide, mt * 16, nt * 16);
      }
    }
    __syncthreads();
    // K e^(G_C - G_j) replaces K e^G (W is done).
    for (int p = tid; p < kC * kD; p += 256) {
      const int j = p / kD;
      const int d = p % kD;
      const float decay = j < live_rows ? __expf(g_last - L.g[j]) : 0.0F;
      L.kt[d][j] =
          static_cast<_Float16>(static_cast<float>(L.u.in.khat[j][d]) * decay);
    }
    // V' = T V - W S^T for this wave's value rows (two row tiles).
    v8f vp[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f u = {};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        u = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                 FragRow(&L.vt[0][0], kNarrow, v0, ks * 16), u);
      v8f ws = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt)
        ws = Wmma(FragRow(&L.w[0][0], kWide, mt * 16, kt * 16), s_frag[kt], ws);
#pragma unroll
      for (int r = 0; r < 8; ++r)
        vp[mt][r] = u[r] - ws[r];
    }
    const v16h vp_frag[2] = {FragFromAcc(vp[0]), FragFromAcc(vp[1])};
    // O = (Q e^G) S^T + M V'.
    v8f o[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f acc = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt)
        acc = Wmma(FragRow(&L.qg[0][0], kWide, mt * 16, kt * 16), s_frag[kt],
                   acc);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.m[0][0], kNarrow, mt * 16, ks * 16), vp_frag[ks],
                   acc);
      o[mt] = acc;
    }
    __syncthreads();  // kt holds K e^(G_C - G); khat/qhat are free for O
    const float decay_c = __expf(g_last);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      v8f acc;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        acc[r] = s_acc[kt][r] * decay_c;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.kt[0][0], kNarrow, kt * 16, ks * 16),
                   vp_frag[ks], acc);
      s_acc[kt] = acc;
      s_frag[kt] = FragFromAcc(acc);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      StoreAcc(o[mt], &L.u.o[0][0], kD + 4, mt * 16, v0);
    __syncthreads();
    for (int x = 0; x < 4; ++x) {
      const int i = wave * 4 + x;
      if (i >= live_rows)
        break;
      const std::size_t t = static_cast<std::size_t>(c) * kC + i;
      float v[4];
      float zv[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        v[r] = L.u.o[i][r * 32 + lane];
        zv[r] = kLoads ? z[t * z_stride + h * kD + r * 32 + lane] : 0.5F;
      }
      GdnEpilogueRow(v, zv, nw, t * v_heads + h, lane, v_heads, eps, nullptr,
                     nullptr, out_half, nullptr, 0);
    }
    __syncthreads();
  }
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        st[(v0 + n) * kD + kt * 16 + 2 * r + half] = s_acc[kt][r];
  }
}


// v2: the recurrence with the next chunk's q, k, v, z, T and G loaded into
// registers while this chunk computes; barriers wait for LDS only (a full
// __syncthreads would also drain those loads), and the state's B fragments
// are rebuilt from the accumulators where they are used.
__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

struct ChunkInputs {
  float4 q[4];
  float4 k[4];
  float4 v[4];
  float4 tb;
  float g;
  float z[4][4];
};

__device__ __forceinline__ void LoadChunk(
    ChunkInputs& in, const float* conv_out, const float* t_in,
    const float* g_in, const float* z, std::uint32_t z_stride, int h, int kh,
    int c, int n_chunks, int n_tokens, int k_heads, int channels,
    bool with_z = true) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  if (c >= n_chunks)
    return;
  const int i = tid / 8;
  const int seg = tid % 8;
  const int t = min(c * kC + i, n_tokens - 1);  // dead rows are zeroed at use
  const float4* row =
      reinterpret_cast<const float4*>(conv_out + static_cast<std::size_t>(t) * channels);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    in.q[e] = row[(kh * kD + seg * 16) / 4 + e];
    in.k[e] = row[((k_heads + kh) * kD + seg * 16) / 4 + e];
    in.v[e] = row[((2 * k_heads + h) * kD + seg * 16) / 4 + e];
  }
  const std::size_t hc = static_cast<std::size_t>(h) * n_chunks + c;
  in.tb = reinterpret_cast<const float4*>(t_in + hc * kC * kC)[tid];
  in.g = g_in[hc * kC + lane];
  if (!with_z)
    return;
#pragma unroll
  for (int x = 0; x < 4; ++x) {
    const int tz = min(c * kC + wave * 4 + x, n_tokens - 1);
#pragma unroll
    for (int r = 0; r < 4; ++r)
      in.z[x][r] = z[static_cast<std::size_t>(tz) * z_stride + h * kD + r * 32 + lane];
  }
}

__launch_bounds__(256) __global__ void GdnChunkKernel2(
    const float* conv_out, const float* t_in, const float* g_in,
    const float* z, std::uint32_t z_stride, const float* norm_w, float* state,
    __half* out_half, std::uint32_t n_tokens, std::uint32_t n_chunks,
    std::uint32_t k_heads, std::uint32_t v_heads, float eps) {
  extern __shared__ __attribute__((aligned(16))) unsigned char lds_raw[];
  ChunkLds& L = *reinterpret_cast<ChunkLds*>(lds_raw);
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int kh = h % k_heads;
  const int channels = 2 * k_heads * kD + v_heads * kD;
  const int v0 = wave * 16;

  v8f s_acc[8];
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    const float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        s_acc[kt][r] = st[(v0 + n) * kD + kt * 16 + 2 * r + half];
  }
  float nw[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    nw[r] = norm_w[r * 32 + lane];

  ChunkInputs in;
  LoadChunk(in, conv_out, t_in, g_in, z, z_stride, h, kh, 0, n_chunks,
            n_tokens, k_heads, channels);
  for (int c = 0; c < static_cast<int>(n_chunks); ++c) {
    const int live_rows = min(kC, static_cast<int>(n_tokens) - c * kC);
    // This chunk's inputs into LDS, then the next chunk's loads go out.
    if (tid < kC)
      L.g[tid] = in.g;
    {
      const int p = tid * 4;
      L.tb[p / kC][p % kC] = static_cast<_Float16>(in.tb.x);
      L.tb[p / kC][p % kC + 1] = static_cast<_Float16>(in.tb.y);
      L.tb[p / kC][p % kC + 2] = static_cast<_Float16>(in.tb.z);
      L.tb[p / kC][p % kC + 3] = static_cast<_Float16>(in.tb.w);
    }
    float zc[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        zc[x][r] = in.z[x][r];
    float qv[16];
    float kv[16];
    float vv[16];
    {
      const bool live = tid / 8 < live_rows;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float4 a = in.q[e], b = in.k[e], d = in.v[e];
        qv[4 * e] = live ? a.x : 0.0F; qv[4 * e + 1] = live ? a.y : 0.0F;
        qv[4 * e + 2] = live ? a.z : 0.0F; qv[4 * e + 3] = live ? a.w : 0.0F;
        kv[4 * e] = live ? b.x : 0.0F; kv[4 * e + 1] = live ? b.y : 0.0F;
        kv[4 * e + 2] = live ? b.z : 0.0F; kv[4 * e + 3] = live ? b.w : 0.0F;
        vv[4 * e] = live ? d.x : 0.0F; vv[4 * e + 1] = live ? d.y : 0.0F;
        vv[4 * e + 2] = live ? d.z : 0.0F; vv[4 * e + 3] = live ? d.w : 0.0F;
      }
    }
    LoadChunk(in, conv_out, t_in, g_in, z, z_stride, h, kh, c + 1, n_chunks,
              n_tokens, k_heads, channels);
    LdsBarrier();
    const float g_last = L.g[live_rows - 1];
    {
      const int i = tid / 8;
      const int seg = tid % 8;
      const bool live = i < live_rows;
      float qs = 0.0F;
      float ks = 0.0F;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        qs = __builtin_fmaf(qv[e], qv[e], qs);
        ks = __builtin_fmaf(kv[e], kv[e], ks);
      }
      qs += XorLane(qs, 1);
      ks += XorLane(ks, 1);
      qs += XorLane(qs, 2);
      ks += XorLane(ks, 2);
      qs += XorLane(qs, 4);
      ks += XorLane(ks, 4);
      const float inv_k = rsqrtf(ks + eps);
      const float q_scale = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(kD));
      const float eg = live ? __expf(L.g[i]) : 0.0F;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int d = seg * 16 + e;
        const float kn = kv[e] * inv_k;
        const float qn = qv[e] * q_scale;
        L.u.in.khat[i][d] = static_cast<_Float16>(kn);
        L.u.in.qhat[i][d] = static_cast<_Float16>(qn);
        L.qg[i][d] = static_cast<_Float16>(qn * eg);
        L.kt[d][i] = static_cast<_Float16>(kn * eg);
        L.vt[d][i] = static_cast<_Float16>(vv[e]);
      }
    }
    LdsBarrier();
    if (wave < 4) {
      const int mt = wave >> 1;
      const int nt = wave & 1;
      v8f acc = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks)
        acc = Wmma(FragRow(&L.u.in.qhat[0][0], kWide, mt * 16, ks * 16),
                   FragRow(&L.u.in.khat[0][0], kWide, nt * 16, ks * 16), acc);
      const int n = lane & 15;
      const int half = lane >> 4;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = mt * 16 + 2 * r + half;
        const int j = nt * 16 + n;
        L.m[i][j] = static_cast<_Float16>(
            j <= i ? acc[r] * __expf(L.g[i] - L.g[j]) : 0.0F);
      }
    } else {
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int tile = (wave - 4) * 4 + x;
        const int mt = tile >> 3;
        const int nt = tile & 7;
        v8f acc = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          acc = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                     FragRow(&L.kt[0][0], kNarrow, nt * 16, ks * 16), acc);
        StoreAcc(acc, &L.w[0][0], kWide, mt * 16, nt * 16);
      }
    }
    LdsBarrier();
    for (int p = tid; p < kC * kD; p += 256) {
      const int j = p / kD;
      const int d = p % kD;
      const float decay = j < live_rows ? __expf(g_last - L.g[j]) : 0.0F;
      L.kt[d][j] =
          static_cast<_Float16>(static_cast<float>(L.u.in.khat[j][d]) * decay);
    }
    v8f vp[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f u = {};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        u = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                 FragRow(&L.vt[0][0], kNarrow, v0, ks * 16), u);
      v8f ws = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt)
        ws = Wmma(FragRow(&L.w[0][0], kWide, mt * 16, kt * 16),
                  FragFromAcc(s_acc[kt]), ws);
#pragma unroll
      for (int r = 0; r < 8; ++r)
        vp[mt][r] = u[r] - ws[r];
    }
    const v16h vp_frag[2] = {FragFromAcc(vp[0]), FragFromAcc(vp[1])};
    v8f o[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f acc = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt)
        acc = Wmma(FragRow(&L.qg[0][0], kWide, mt * 16, kt * 16),
                   FragFromAcc(s_acc[kt]), acc);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.m[0][0], kNarrow, mt * 16, ks * 16), vp_frag[ks],
                   acc);
      o[mt] = acc;
    }
    LdsBarrier();
    const float decay_c = __expf(g_last);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      v8f acc;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        acc[r] = s_acc[kt][r] * decay_c;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.kt[0][0], kNarrow, kt * 16, ks * 16),
                   vp_frag[ks], acc);
      s_acc[kt] = acc;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      StoreAcc(o[mt], &L.u.o[0][0], kD + 4, mt * 16, v0);
    LdsBarrier();
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const int i = wave * 4 + x;
      if (i < live_rows) {
        const std::size_t t = static_cast<std::size_t>(c) * kC + i;
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
          v[r] = L.u.o[i][r * 32 + lane];
        GdnEpilogueRow(v, zc[x], nw, t * v_heads + h, lane, v_heads, eps,
                       nullptr, nullptr, out_half, nullptr, 0);
      }
    }
    LdsBarrier();
  }
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        st[(v0 + n) * kD + kt * 16 + 2 * r + half] = s_acc[kt][r];
  }
}

__launch_bounds__(256) __global__ void GdnChunkKernel3(
    const float* conv_out, const float* t_in, const float* g_in,
    const float* z, std::uint32_t z_stride, const float* norm_w, float* state,
    __half* out_half, std::uint32_t n_tokens, std::uint32_t n_chunks,
    std::uint32_t k_heads, std::uint32_t v_heads, float eps) {
  extern __shared__ __attribute__((aligned(16))) unsigned char lds_raw[];
  ChunkLds& L = *reinterpret_cast<ChunkLds*>(lds_raw);
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int kh = h % k_heads;
  const int channels = 2 * k_heads * kD + v_heads * kD;
  const int v0 = wave * 16;

  v8f s_acc[8];
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    const float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        s_acc[kt][r] = st[(v0 + n) * kD + kt * 16 + 2 * r + half];
  }
  float nw[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    nw[r] = norm_w[r * 32 + lane];

  ChunkInputs in;
  LoadChunk(in, conv_out, t_in, g_in, z, z_stride, h, kh, 0, n_chunks,
            n_tokens, k_heads, channels, false);
  for (int c = 0; c < static_cast<int>(n_chunks); ++c) {
    const int live_rows = min(kC, static_cast<int>(n_tokens) - c * kC);
    // v3: no copies of the staged rows (v2 spilled, and spill reloads wait
    // for the prefetch too): T and G go to LDS, the rows are normalized and
    // stored straight from the staging registers, then the next chunk's
    // loads go out. This chunk's z rows load now and land during the WMMAs.
    if (tid < kC)
      L.g[tid] = in.g;
    {
      const int p = tid * 4;
      L.tb[p / kC][p % kC] = static_cast<_Float16>(in.tb.x);
      L.tb[p / kC][p % kC + 1] = static_cast<_Float16>(in.tb.y);
      L.tb[p / kC][p % kC + 2] = static_cast<_Float16>(in.tb.z);
      L.tb[p / kC][p % kC + 3] = static_cast<_Float16>(in.tb.w);
    }
    float zc[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const int tz = min(c * kC + wave * 4 + x, static_cast<int>(n_tokens) - 1);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        zc[x][r] = z[static_cast<std::size_t>(tz) * z_stride + h * kD + r * 32 + lane];
    }
    LdsBarrier();
    const float g_last = L.g[live_rows - 1];
    {
      const int i = tid / 8;
      const int seg = tid % 8;
      const bool live = i < live_rows;
      const float lv = live ? 1.0F : 0.0F;
      float qs = 0.0F;
      float ks = 0.0F;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float4 a4 = in.q[e], b4 = in.k[e];
        qs = __builtin_fmaf(a4.x, a4.x, qs); qs = __builtin_fmaf(a4.y, a4.y, qs);
        qs = __builtin_fmaf(a4.z, a4.z, qs); qs = __builtin_fmaf(a4.w, a4.w, qs);
        ks = __builtin_fmaf(b4.x, b4.x, ks); ks = __builtin_fmaf(b4.y, b4.y, ks);
        ks = __builtin_fmaf(b4.z, b4.z, ks); ks = __builtin_fmaf(b4.w, b4.w, ks);
      }
      qs += XorLane(qs, 1);
      ks += XorLane(ks, 1);
      qs += XorLane(qs, 2);
      ks += XorLane(ks, 2);
      qs += XorLane(qs, 4);
      ks += XorLane(ks, 4);
      const float inv_k = rsqrtf(ks + eps) * lv;
      const float q_scale = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(kD)) * lv;
      const float eg = live ? __expf(L.g[i]) : 0.0F;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float4 a4 = in.q[e], b4 = in.k[e], d4 = in.v[e];
        const float qq[4] = {a4.x, a4.y, a4.z, a4.w};
        const float kk[4] = {b4.x, b4.y, b4.z, b4.w};
        const float vv[4] = {d4.x, d4.y, d4.z, d4.w};
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const int d = seg * 16 + 4 * e + f;
          const float kn = kk[f] * inv_k;
          const float qn = qq[f] * q_scale;
          L.u.in.khat[i][d] = static_cast<_Float16>(kn);
          L.u.in.qhat[i][d] = static_cast<_Float16>(qn);
          L.qg[i][d] = static_cast<_Float16>(qn * eg);
          L.kt[d][i] = static_cast<_Float16>(kn * eg);
          L.vt[d][i] = static_cast<_Float16>(vv[f] * lv);
        }
      }
    }
    LoadChunk(in, conv_out, t_in, g_in, z, z_stride, h, kh, c + 1, n_chunks,
              n_tokens, k_heads, channels, false);
    LdsBarrier();
    if (wave < 4) {
      const int mt = wave >> 1;
      const int nt = wave & 1;
      v8f acc = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks)
        acc = Wmma(FragRow(&L.u.in.qhat[0][0], kWide, mt * 16, ks * 16),
                   FragRow(&L.u.in.khat[0][0], kWide, nt * 16, ks * 16), acc);
      const int n = lane & 15;
      const int half = lane >> 4;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = mt * 16 + 2 * r + half;
        const int j = nt * 16 + n;
        L.m[i][j] = static_cast<_Float16>(
            j <= i ? acc[r] * __expf(L.g[i] - L.g[j]) : 0.0F);
      }
    } else {
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int tile = (wave - 4) * 4 + x;
        const int mt = tile >> 3;
        const int nt = tile & 7;
        v8f acc = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          acc = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                     FragRow(&L.kt[0][0], kNarrow, nt * 16, ks * 16), acc);
        StoreAcc(acc, &L.w[0][0], kWide, mt * 16, nt * 16);
      }
    }
    LdsBarrier();
    for (int p = tid; p < kC * kD; p += 256) {
      const int j = p / kD;
      const int d = p % kD;
      const float decay = j < live_rows ? __expf(g_last - L.g[j]) : 0.0F;
      L.kt[d][j] =
          static_cast<_Float16>(static_cast<float>(L.u.in.khat[j][d]) * decay);
    }
    v8f vp[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f u = {};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        u = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                 FragRow(&L.vt[0][0], kNarrow, v0, ks * 16), u);
      v8f ws = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt)
        ws = Wmma(FragRow(&L.w[0][0], kWide, mt * 16, kt * 16),
                  FragFromAcc(s_acc[kt]), ws);
#pragma unroll
      for (int r = 0; r < 8; ++r)
        vp[mt][r] = u[r] - ws[r];
    }
    const v16h vp_frag[2] = {FragFromAcc(vp[0]), FragFromAcc(vp[1])};
    v8f o[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f acc = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt)
        acc = Wmma(FragRow(&L.qg[0][0], kWide, mt * 16, kt * 16),
                   FragFromAcc(s_acc[kt]), acc);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.m[0][0], kNarrow, mt * 16, ks * 16), vp_frag[ks],
                   acc);
      o[mt] = acc;
    }
    LdsBarrier();
    const float decay_c = __expf(g_last);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      v8f acc;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        acc[r] = s_acc[kt][r] * decay_c;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.kt[0][0], kNarrow, kt * 16, ks * 16),
                   vp_frag[ks], acc);
      s_acc[kt] = acc;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      StoreAcc(o[mt], &L.u.o[0][0], kD + 4, mt * 16, v0);
    LdsBarrier();
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const int i = wave * 4 + x;
      if (i < live_rows) {
        const std::size_t t = static_cast<std::size_t>(c) * kC + i;
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
          v[r] = L.u.o[i][r * 32 + lane];
        GdnEpilogueRow(v, zc[x], nw, t * v_heads + h, lane, v_heads, eps,
                       nullptr, nullptr, out_half, nullptr, 0);
      }
    }
    LdsBarrier();
  }
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        st[(v0 + n) * kD + kt * 16 + 2 * r + half] = s_acc[kt][r];
  }
}

__launch_bounds__(256) __global__ void GdnChunkKernel4(
    const float* conv_out, const float* t_in, const float* g_in,
    const float* z, std::uint32_t z_stride, const float* norm_w, float* state,
    __half* out_half, std::uint32_t n_tokens, std::uint32_t n_chunks,
    std::uint32_t k_heads, std::uint32_t v_heads, float eps) {
  extern __shared__ __attribute__((aligned(16))) unsigned char lds_raw[];
  ChunkLds& L = *reinterpret_cast<ChunkLds*>(lds_raw);
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int kh = h % k_heads;
  const int channels = 2 * k_heads * kD + v_heads * kD;
  const int v0 = wave * 16;

  v8f s_acc[8];
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    const float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        s_acc[kt][r] = st[(v0 + n) * kD + kt * 16 + 2 * r + half];
  }
  float nw[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    nw[r] = norm_w[r * 32 + lane];

  ChunkInputs in;
  LoadChunk(in, conv_out, t_in, g_in, z, z_stride, h, kh, 0, n_chunks,
            n_tokens, k_heads, channels, false);
  for (int c = 0; c < static_cast<int>(n_chunks); ++c) {
    const int live_rows = min(kC, static_cast<int>(n_tokens) - c * kC);
    // v3: no copies of the staged rows (v2 spilled, and spill reloads wait
    // for the prefetch too): T and G go to LDS, the rows are normalized and
    // stored straight from the staging registers, then the next chunk's
    // loads go out. This chunk's z rows load now and land during the WMMAs.
    if (tid < kC)
      L.g[tid] = in.g;
    {
      const int p = tid * 4;
      L.tb[p / kC][p % kC] = static_cast<_Float16>(in.tb.x);
      L.tb[p / kC][p % kC + 1] = static_cast<_Float16>(in.tb.y);
      L.tb[p / kC][p % kC + 2] = static_cast<_Float16>(in.tb.z);
      L.tb[p / kC][p % kC + 3] = static_cast<_Float16>(in.tb.w);
    }
    float zc[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const int tz = min(c * kC + wave * 4 + x, static_cast<int>(n_tokens) - 1);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        zc[x][r] = z[static_cast<std::size_t>(tz) * z_stride + h * kD + r * 32 + lane];
    }
    LdsBarrier();
    const float g_last = L.g[live_rows - 1];
    {
      const int i = tid / 8;
      const int seg = tid % 8;
      const bool live = i < live_rows;
      const float lv = live ? 1.0F : 0.0F;
      float qs = 0.0F;
      float ks = 0.0F;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float4 a4 = in.q[e], b4 = in.k[e];
        qs = __builtin_fmaf(a4.x, a4.x, qs); qs = __builtin_fmaf(a4.y, a4.y, qs);
        qs = __builtin_fmaf(a4.z, a4.z, qs); qs = __builtin_fmaf(a4.w, a4.w, qs);
        ks = __builtin_fmaf(b4.x, b4.x, ks); ks = __builtin_fmaf(b4.y, b4.y, ks);
        ks = __builtin_fmaf(b4.z, b4.z, ks); ks = __builtin_fmaf(b4.w, b4.w, ks);
      }
      qs += XorLane(qs, 1);
      ks += XorLane(ks, 1);
      qs += XorLane(qs, 2);
      ks += XorLane(ks, 2);
      qs += XorLane(qs, 4);
      ks += XorLane(ks, 4);
      const float inv_k = rsqrtf(ks + eps) * lv;
      const float q_scale = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(kD)) * lv;
      const float eg = live ? __expf(L.g[i]) : 0.0F;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float4 a4 = in.q[e], b4 = in.k[e], d4 = in.v[e];
        const float qq[4] = {a4.x, a4.y, a4.z, a4.w};
        const float kk[4] = {b4.x, b4.y, b4.z, b4.w};
        const float vv[4] = {d4.x, d4.y, d4.z, d4.w};
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const int d = seg * 16 + 4 * e + f;
          const float kn = kk[f] * inv_k;
          const float qn = qq[f] * q_scale;
          L.u.in.khat[i][d] = static_cast<_Float16>(kn);
          L.u.in.qhat[i][d] = static_cast<_Float16>(qn);
          L.qg[i][d] = static_cast<_Float16>(qn * eg);
          L.kt[d][i] = static_cast<_Float16>(kn * eg);
          L.vt[d][i] = static_cast<_Float16>(vv[f] * lv);
        }
      }
    }
    LoadChunk(in, conv_out, t_in, g_in, z, z_stride, h, kh, c + 1, n_chunks,
              n_tokens, k_heads, channels, false);
    LdsBarrier();
    if (wave < 4) {
      const int mt = wave >> 1;
      const int nt = wave & 1;
      v8f acc = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks)
        acc = Wmma(FragRow(&L.u.in.qhat[0][0], kWide, mt * 16, ks * 16),
                   FragRow(&L.u.in.khat[0][0], kWide, nt * 16, ks * 16), acc);
      const int n = lane & 15;
      const int half = lane >> 4;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = mt * 16 + 2 * r + half;
        const int j = nt * 16 + n;
        L.m[i][j] = static_cast<_Float16>(
            j <= i ? acc[r] * __expf(L.g[i] - L.g[j]) : 0.0F);
      }
    } else {
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int tile = (wave - 4) * 4 + x;
        const int mt = tile >> 3;
        const int nt = tile & 7;
        v8f acc = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          acc = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                     FragRow(&L.kt[0][0], kNarrow, nt * 16, ks * 16), acc);
        StoreAcc(acc, &L.w[0][0], kWide, mt * 16, nt * 16);
      }
    }
    LdsBarrier();
    for (int p = tid; p < kC * kD; p += 256) {
      const int j = p / kD;
      const int d = p % kD;
      const float decay = j < live_rows ? __expf(g_last - L.g[j]) : 0.0F;
      L.kt[d][j] =
          static_cast<_Float16>(static_cast<float>(L.u.in.khat[j][d]) * decay);
    }
    // v3c: each state B fragment is built once and feeds both W S^T and
    // Qg S^T for both row tiles (v3 rebuilt it four times and kept the
    // copies live); every accumulator sums in the same order as v3.
    v8f ws[2] = {};
    v8f oq[2] = {};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const v16h sf = FragFromAcc(s_acc[kt]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        ws[mt] = Wmma(FragRow(&L.w[0][0], kWide, mt * 16, kt * 16), sf, ws[mt]);
        oq[mt] = Wmma(FragRow(&L.qg[0][0], kWide, mt * 16, kt * 16), sf, oq[mt]);
      }
    }
    v8f vp[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f u = {};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        u = Wmma(FragRow(&L.tb[0][0], kNarrow, mt * 16, ks * 16),
                 FragRow(&L.vt[0][0], kNarrow, v0, ks * 16), u);
#pragma unroll
      for (int r = 0; r < 8; ++r)
        vp[mt][r] = u[r] - ws[mt][r];
    }
    const v16h vp_frag[2] = {FragFromAcc(vp[0]), FragFromAcc(vp[1])};
    v8f o[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      v8f acc = oq[mt];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.m[0][0], kNarrow, mt * 16, ks * 16), vp_frag[ks],
                   acc);
      o[mt] = acc;
    }
    LdsBarrier();
    const float decay_c = __expf(g_last);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      v8f acc;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        acc[r] = s_acc[kt][r] * decay_c;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        acc = Wmma(FragRow(&L.kt[0][0], kNarrow, kt * 16, ks * 16),
                   vp_frag[ks], acc);
      s_acc[kt] = acc;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      StoreAcc(o[mt], &L.u.o[0][0], kD + 4, mt * 16, v0);
    LdsBarrier();
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const int i = wave * 4 + x;
      if (i < live_rows) {
        const std::size_t t = static_cast<std::size_t>(c) * kC + i;
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
          v[r] = L.u.o[i][r * 32 + lane];
        GdnEpilogueRow(v, zc[x], nw, t * v_heads + h, lane, v_heads, eps,
                       nullptr, nullptr, out_half, nullptr, 0);
      }
    }
    LdsBarrier();
  }
  {
    const int n = lane & 15;
    const int half = lane >> 4;
    float* st = state + static_cast<std::size_t>(h) * kD * kD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        st[(v0 + n) * kD + kt * 16 + 2 * r + half] = s_acc[kt][r];
  }
}

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

std::uint32_t rng = 0x1234567U;
float Random(float scale, float offset) {
  rng ^= rng << 13;
  rng ^= rng >> 17;
  rng ^= rng << 5;
  return offset +
         scale * static_cast<float>(static_cast<int>(rng & 0xFFFFU) - 32768) /
             32768.0F;
}

std::vector<float> HostRandom(std::size_t n, float scale, float offset = 0.0F) {
  std::vector<float> v(n);
  for (float& x : v)
    x = Random(scale, offset);
  return v;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* d = nullptr;
  Check(hipMalloc(&d, host.size() * sizeof(T) + 256), "hipMalloc");
  Check(hipMemcpy(d, host.data(), host.size() * sizeof(T),
                  hipMemcpyHostToDevice),
        "upload");
  return d;
}

template<typename T>
std::vector<T> Download(const T* d, std::size_t n) {
  std::vector<T> host(n);
  Check(hipMemcpy(host.data(), d, n * sizeof(T), hipMemcpyDeviceToHost),
        "download");
  return host;
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

int main(int argc, char** argv) {
  using namespace gufo::models::qwen4exp::rocm;
  constexpr std::uint32_t kKHeads = 16, kVHeads = 32;
  constexpr std::uint32_t kChannels = 2 * kKHeads * kD + kVHeads * kD;
  constexpr std::uint32_t kZ = kVHeads * kD;
  constexpr float kEps = 1e-6F;
  std::vector<std::uint32_t> sizes = {4096, 16384};
  if (argc > 1) {
    sizes.clear();
    for (int i = 1; i < argc; ++i)
      sizes.push_back(static_cast<std::uint32_t>(std::atoi(argv[i])));
  }
  const std::uint32_t max_rows = *std::max_element(sizes.begin(), sizes.end());
  const std::uint32_t max_chunks = (max_rows + kC - 1) / kC;
  float* conv = Upload(HostRandom(std::size_t{max_rows + 4} * kChannels, 1.0F));
  float* alpha_beta = Upload(HostRandom(std::size_t{max_rows} * 2 * kVHeads, 2.0F));
  float* a = Upload(HostRandom(kVHeads, 0.5F, -0.6F));
  float* dt = Upload(HostRandom(kVHeads, 1.0F));
  float* z = Upload(HostRandom(std::size_t{max_rows} * kZ, 1.0F));
  float* norm_w = Upload(HostRandom(kD, 0.5F, 1.0F));
  const auto initial = HostRandom(std::size_t{kVHeads} * kD * kD, 0.1F);
  float* state = Upload(initial);
  __half* out = nullptr;
  Check(hipMalloc(&out, std::size_t{max_rows} * kZ * sizeof(__half)), "out");
  float* t_buf = nullptr;
  float* g_buf = nullptr;
  Check(hipMalloc(&t_buf, std::size_t{kVHeads} * max_chunks * kC * kC * sizeof(float)), "t");
  Check(hipMalloc(&g_buf, std::size_t{kVHeads} * max_chunks * kC * sizeof(float)), "g");
  const std::size_t lds = sizeof(ChunkLds);
  for (const void* f : {reinterpret_cast<const void*>(&GdnChunkKernel<true>),
                        reinterpret_cast<const void*>(&GdnChunkKernel<false>),
                        reinterpret_cast<const void*>(&GdnChunkKernel2),
                        reinterpret_cast<const void*>(&GdnChunkKernel3),
                        reinterpret_cast<const void*>(&GdnChunkKernel4)})
    Check(hipFuncSetAttribute(f, hipFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(lds)),
          "lds attribute");
  std::printf("chunk kernel LDS %zu bytes\n", lds);

  const auto prod = [&](std::uint32_t rows) {
    hipLaunchKernelGGL(GdnPrefillKernel<GdnOutput::kHalf>, dim3(kVHeads),
                       dim3(kGdnPrefillWaves * 32), 0, nullptr, conv,
                       alpha_beta, a, dt, z, kZ, norm_w, state, nullptr,
                       nullptr, out, nullptr, 0, rows, kKHeads, kVHeads, kEps,
                       GdnCheckpoint{});
  };
  // part: 0 prep + recurrence, 1 prep alone, 2 recurrence alone,
  // 3 recurrence without global reads, 4 prep + pipelined recurrence (v2),
  // 5 v2 recurrence alone.
  const auto chunked = [&](std::uint32_t rows, int part = 0) {
    const std::uint32_t chunks = (rows + kC - 1) / kC;
    if (part == 8 || part == 9 || part == 10)
      hipLaunchKernelGGL(GdnChunkPrepKernel2, dim3(kKHeads, chunks), dim3(256),
                         0, nullptr, conv, alpha_beta, a, dt, rows, kKHeads,
                         kVHeads, kEps, t_buf, g_buf);
    if (part <= 1 || part == 4 || part == 6)
      hipLaunchKernelGGL(GdnChunkPrepKernel, dim3(kVHeads, chunks), dim3(256),
                         0, nullptr, conv, alpha_beta, a, dt, rows, kKHeads,
                         kVHeads, kEps, t_buf, g_buf);
    if (part == 0 || part == 2)
      hipLaunchKernelGGL(GdnChunkKernel<true>, dim3(kVHeads), dim3(256), lds,
                         nullptr, conv, t_buf, g_buf, z, kZ, norm_w, state,
                         out, rows, chunks, kKHeads, kVHeads, kEps);
    if (part == 3)
      hipLaunchKernelGGL(GdnChunkKernel<false>, dim3(kVHeads), dim3(256), lds,
                         nullptr, conv, t_buf, g_buf, z, kZ, norm_w, state,
                         out, rows, chunks, kKHeads, kVHeads, kEps);
    if (part >= 10)
      hipLaunchKernelGGL(GdnChunkKernel4, dim3(kVHeads), dim3(256), lds,
                         nullptr, conv, t_buf, g_buf, z, kZ, norm_w, state,
                         out, rows, chunks, kKHeads, kVHeads, kEps);
    if (part == 6 || part == 7 || part == 8)
      hipLaunchKernelGGL(GdnChunkKernel3, dim3(kVHeads), dim3(256), lds,
                         nullptr, conv, t_buf, g_buf, z, kZ, norm_w, state,
                         out, rows, chunks, kKHeads, kVHeads, kEps);
    if (part == 4 || part == 5)
      hipLaunchKernelGGL(GdnChunkKernel2, dim3(kVHeads), dim3(256), lds,
                         nullptr, conv, t_buf, g_buf, z, kZ, norm_w, state,
                         out, rows, chunks, kKHeads, kVHeads, kEps);
  };
  const auto reset = [&] {
    Check(hipMemcpy(state, initial.data(), initial.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "state reset");
  };
  const auto to_float = [](const std::vector<__half>& h) {
    std::vector<float> f(h.size());
    for (std::size_t i = 0; i < h.size(); ++i)
      f[i] = __half2float(h[i]);
    return f;
  };
  const auto compare = [](const char* what, const std::vector<float>& ref,
                          const std::vector<float>& got) {
    double num = 0, den = 0, worst = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = static_cast<double>(got[i]) - ref[i];
      num += d * d;
      den += static_cast<double>(ref[i]) * ref[i];
      worst = std::max(worst, std::abs(d));
    }
    std::printf("  %s: relative RMS %.3e, worst abs %.3e\n", what,
                std::sqrt(num / std::max(den, 1e-30)), worst);
  };

  // Accuracy against production, and the row contract.
  for (const int part : {0, 4, 6})
  for (const std::uint32_t rows : {std::uint32_t{1000}, std::uint32_t{4096}}) {
    reset();
    prod(rows);
    Check(hipDeviceSynchronize(), "prod");
    const auto o_ref = to_float(Download(out, std::size_t{rows} * kZ));
    const auto s_ref = Download(state, initial.size());
    reset();
    Check(hipMemset(out, 0, std::size_t{rows} * kZ * sizeof(__half)), "clear");
    chunked(rows, part);
    Check(hipDeviceSynchronize(), "chunked");
    const auto o_raw = Download(out, std::size_t{rows} * kZ);
    const auto s_got = Download(state, initial.size());
    std::printf("%s rows %u against GdnPrefillKernel:\n",
                part == 0 ? "v1" : part == 4 ? "v2" : "v3", rows);
    compare("output", o_ref, to_float(o_raw));
    compare("state", s_ref, s_got);
    if (rows == 1000) {
      reset();
      chunked(1013, part);
      Check(hipDeviceSynchronize(), "chunked longer");
      const auto longer = Download(out, std::size_t{rows} * kZ);
      const bool same = std::memcmp(longer.data(), o_raw.data(),
                                    o_raw.size() * sizeof(__half)) == 0;
      std::printf("  row contract (1000 rows of a 1000-row pass = of a 1013-row pass): %s\n",
                  same ? "identical" : "DIFFERENT");
    }
  }

  // The shared-key prep must reproduce GdnChunkPrepKernel's T and G exactly.
  for (const std::uint32_t rows : {std::uint32_t{1013}, std::uint32_t{4096}}) {
    const std::size_t chunks = (rows + kC - 1) / kC;
    chunked(rows, 1);
    Check(hipDeviceSynchronize(), "prep");
    const auto t1 = Download(t_buf, std::size_t{kVHeads} * chunks * kC * kC);
    const auto g1 = Download(g_buf, std::size_t{kVHeads} * chunks * kC);
    chunked(rows, 9);
    Check(hipDeviceSynchronize(), "prep2");
    const auto t2 = Download(t_buf, t1.size());
    const auto g2 = Download(g_buf, g1.size());
    const bool same = std::memcmp(t1.data(), t2.data(), t1.size() * sizeof(float)) == 0 &&
                      std::memcmp(g1.data(), g2.data(), g1.size() * sizeof(float)) == 0;
    std::printf("shared-key prep rows %u: T and G %s\n", rows,
                same ? "identical" : "DIFFERENT");
  }

  // v3c must reproduce v3 bit for bit (output and state).
  for (const std::uint32_t rows : {std::uint32_t{1013}, std::uint32_t{4096}}) {
    reset();
    chunked(rows, 6);
    Check(hipDeviceSynchronize(), "v3");
    const auto o3 = Download(out, std::size_t{rows} * kZ);
    const auto s3 = Download(state, initial.size());
    reset();
    chunked(rows, 10);
    Check(hipDeviceSynchronize(), "v3c");
    const auto o4 = Download(out, o3.size());
    const auto s4 = Download(state, s3.size());
    const bool same =
        std::memcmp(o3.data(), o4.data(), o3.size() * sizeof(__half)) == 0 &&
        std::memcmp(s3.data(), s4.data(), s3.size() * sizeof(float)) == 0;
    std::printf("v3c rows %u: output and state %s to v3\n", rows,
                same ? "identical" : "DIFFERENT");
  }

  hipEvent_t start = nullptr, stop = nullptr;
  Check(hipEventCreate(&start), "event");
  Check(hipEventCreate(&stop), "event");
  for (const std::uint32_t rows : sizes) {
    static const char* const kNames[] = {
        "GdnPrefillKernel", "chunked (prep + recurrence)", "  prep alone",
        "  recurrence alone", "  recurrence, no reads",
        "v2 (prep + pipelined)", "  v2 recurrence alone",
        "v3 (prep + no-spill pipelined)", "  v3 recurrence alone",
        "v3b (shared-key prep + v3)", "  shared-key prep alone",
        "v3c (shared-key prep + one S fragment)", "  v3c recurrence alone"};
    for (int variant = 0; variant < 13; ++variant) {
      const auto run = [&] {
        variant == 0 ? prod(rows) : chunked(rows, variant - 1);
      };
      run();
      Check(hipDeviceSynchronize(), "warmup");
      float best = 1e30F;
      for (int r = 0; r < 5; ++r) {
        Check(hipEventRecord(start), "record");
        run();
        Check(hipEventRecord(stop), "record");
        Check(hipEventSynchronize(stop), "sync");
        float ms = 0.0F;
        Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
        best = std::min(best, ms);
      }
      std::printf("rows %5u %-28s %.3f ms per layer, %.3f us per row per layer\n",
                  rows, kNames[variant],
                  best, best * 1000.0F / static_cast<float>(rows));
    }
  }
  return 0;
}
