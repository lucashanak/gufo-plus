// Qwen4-35B-A3B production chunked GDN prefill (B4, December 13): the
// LaunchGdnChunked route of kernels_gdn.hip.cpp (prep, recurrence, pending
// copies) against GdnPrefillKernel, timed hot and after a cache flush
// (COLD MiB, default 256), for rows given (default 3586 4096 16384) with 0 and
// 17 pending rows. q4_gdn_chunk_bench.hip holds the kernel variants; this
// one times the kernel the engine launches.
//
//   tools/bench/build.sh q4_gdn_chunk_src_bench && /tmp/q4_gdn_chunk_src_bench
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp"

namespace q = gufo::models::qwen4exp::rocm;

// Neither unit is linked here or called.
void q::W8A8GemmWave64(const void*, const void*, float*, std::size_t,
                       std::size_t, std::size_t, hipStream_t) {
  std::abort();
}
void q::SmallGemm(const void*, q::WeightType, const float*, float*,
                  std::uint32_t, std::uint32_t, std::uint32_t, hipStream_t) {
  std::abort();
}

namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

std::uint32_t rng = 0x1234567U;
std::vector<float> HostRandom(std::size_t n, float scale, float offset = 0.0F) {
  std::vector<float> v(n);
  for (float& x : v) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    x = offset + scale *
                     static_cast<float>(static_cast<int>(rng & 0xFFFFU) - 32768) /
                     32768.0F;
  }
  return v;
}

float* Upload(const std::vector<float>& host) {
  float* d = nullptr;
  Check(hipMalloc(&d, host.size() * sizeof(float) + 256), "hipMalloc");
  Check(hipMemcpy(d, host.data(), host.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "upload");
  return d;
}

std::vector<__half> Download(const __half* d, std::size_t n) {
  std::vector<__half> host(n);
  Check(hipMemcpy(host.data(), d, n * sizeof(__half), hipMemcpyDeviceToHost),
        "download");
  return host;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace gufo::models::qwen4exp::rocm;
  constexpr std::uint32_t kKHeads = 16, kVHeads = 32, kD = kGdnDim;
  constexpr std::uint32_t kChannels = 2 * kKHeads * kD + kVHeads * kD;
  constexpr std::uint32_t kZ = kVHeads * kD;
  constexpr float kEps = 1e-6F;
  std::vector<std::uint32_t> sizes = {3586, 4096, 16384};
  if (argc > 1) {
    sizes.clear();
    for (int i = 1; i < argc; ++i)
      sizes.push_back(static_cast<std::uint32_t>(std::atoi(argv[i])));
  }
  const std::uint32_t max_rows = *std::max_element(sizes.begin(), sizes.end());
  const std::uint32_t row_floats = GdnPendingRowFloats(kKHeads, kVHeads, kD);
  float* conv = Upload(HostRandom(std::size_t{max_rows + 4} * kChannels, 1.0F));
  float* alpha_beta =
      Upload(HostRandom(std::size_t{max_rows} * 2 * kVHeads, 2.0F));
  float* a = Upload(HostRandom(kVHeads, 0.5F, -0.6F));
  float* dt = Upload(HostRandom(kVHeads, 1.0F));
  float* z = Upload(HostRandom(std::size_t{max_rows} * kZ, 1.0F));
  float* norm_w = Upload(HostRandom(kD, 0.5F, 1.0F));
  const auto initial = HostRandom(std::size_t{kVHeads} * kD * kD, 0.1F);
  float* state = Upload(initial);
  const auto pending_init =
      HostRandom(std::size_t{kGdnPendingRows} * row_floats, 1.0F);
  float* pending_rows = Upload(pending_init);
  __half* out = nullptr;
  Check(hipMalloc(&out, std::size_t{max_rows} * kZ * sizeof(__half)), "out");
  float* t_buf = Upload(std::vector<float>(
      GdnChunkScratchT(max_rows + kGdnPendingRows, kVHeads)));
  float* g_buf = Upload(std::vector<float>(
      GdnChunkScratchG(max_rows + kGdnPendingRows, kVHeads)));
  const char* cold_env = std::getenv("COLD");
  const std::size_t flush_bytes =
      std::size_t{cold_env ? static_cast<std::size_t>(std::atoi(cold_env)) : 256}
      << 20;
  void* flush = nullptr;
  Check(hipMalloc(&flush, flush_bytes), "flush");

  const auto prod = [&](std::uint32_t rows) {
    hipLaunchKernelGGL(GdnPrefillKernel<GdnOutput::kHalf>, dim3(kVHeads),
                       dim3(kGdnPrefillWaves * 32), 0, nullptr, conv,
                       alpha_beta, a, dt, z, kZ, norm_w, state, nullptr,
                       nullptr, out, nullptr, 0, rows, kKHeads, kVHeads, kEps,
                       GdnCheckpoint{});
  };
  const auto chunked = [&](std::uint32_t rows, std::uint32_t pending) {
    // No rows_out: the incoming pending rows stay for the next repetition.
    const GdnRowSource src{conv,    alpha_beta, pending_rows,
                           pending, pending + rows, kKHeads,
                           kVHeads, kChannels,  row_floats};
    const GdnChunked c{pending_rows, pending, t_buf, g_buf};
    if (!LaunchGdnChunked(src, a, dt, z, kZ, norm_w, state, nullptr, nullptr,
                          out, nullptr, 0, false, kEps, GdnCheckpoint{}, c,
                          nullptr, nullptr)) {
      std::fprintf(stderr, "LaunchGdnChunked refused the shape\n");
      std::exit(1);
    }
  };
  const auto reset = [&] {
    Check(hipMemcpy(state, initial.data(), initial.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "state reset");
  };

  // Sanity: with no pending rows the chunked output is close to production.
  {
    const std::uint32_t rows = 4096;
    reset();
    prod(rows);
    Check(hipDeviceSynchronize(), "prod");
    const auto ref = Download(out, std::size_t{rows} * kZ);
    reset();
    chunked(rows, 0);
    Check(hipDeviceSynchronize(), "chunked");
    const auto got = Download(out, ref.size());
    double num = 0, den = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double r = __half2float(ref[i]);
      const double d = __half2float(got[i]) - r;
      num += d * d;
      den += r * r;
    }
    std::printf("chunked vs GdnPrefillKernel, 4096 rows: relative RMS %.3e\n",
                std::sqrt(num / std::max(den, 1e-30)));
  }

  // Split contract: a pass of `prefix` rows gives its rows the bytes of a
  // 40-row pass from the same state (no pending rows).
  {
    const auto pass = [&](std::uint32_t rows) {
      reset();
      Check(hipMemset(out, 0, std::size_t{max_rows} * kZ * sizeof(__half)),
            "clear");
      const GdnRowSource src{conv,    alpha_beta, pending_rows,
                             0,       rows,       kKHeads,
                             kVHeads, kChannels,  row_floats};
      const GdnChunked c{pending_rows, 0, t_buf, g_buf};
      LaunchGdnChunked(src, a, dt, z, kZ, norm_w, state, nullptr, nullptr, out,
                       nullptr, 0, false, kEps, GdnCheckpoint{}, c, nullptr,
                       nullptr);
      Check(hipDeviceSynchronize(), "split pass");
      return Download(out, std::size_t{rows} * kZ);
    };
    const auto whole = pass(40);
    for (const std::uint32_t prefix : {1U, 2U, 3U, 4U, 5U, 17U, 31U}) {
      const auto head = pass(prefix);
      const bool same = std::memcmp(head.data(), whole.data(),
                                    head.size() * sizeof(__half)) == 0;
      std::printf("split contract, %2u of 40 rows: %s\n", prefix,
                  same ? "identical" : "DIFFERENT");
    }
  }

  hipEvent_t start = nullptr, stop = nullptr;
  Check(hipEventCreate(&start), "event");
  Check(hipEventCreate(&stop), "event");
  for (const std::uint32_t rows : sizes) {
    for (int variant = 0; variant < 3; ++variant) {
      const std::uint32_t pending = variant == 2 ? 17 : 0;
      const auto run = [&] { variant == 0 ? prod(rows) : chunked(rows, pending); };
      reset();
      run();
      Check(hipDeviceSynchronize(), "warmup");
      float best = 1e30F;
      float best_cold = 1e30F;
      for (int r = 0; r < 10; ++r) {
        const bool cold = r % 2 == 1;
        if (cold)
          Check(hipMemsetAsync(flush, r, flush_bytes, nullptr), "flush");
        Check(hipEventRecord(start), "record");
        run();
        Check(hipEventRecord(stop), "record");
        Check(hipEventSynchronize(stop), "sync");
        float ms = 0.0F;
        Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
        (cold ? best_cold : best) = std::min(cold ? best_cold : best, ms);
      }
      std::printf("rows %5u %-26s hot %.3f ms, %.3f us/row; cold %.3f ms, "
                  "%.3f us/row (per layer)\n",
                  rows,
                  variant == 0   ? "GdnPrefillKernel"
                  : variant == 1 ? "LaunchGdnChunked pending 0"
                                 : "LaunchGdnChunked pending 17",
                  best, best * 1000.0F / static_cast<float>(rows), best_cold,
                  best_cold * 1000.0F / static_cast<float>(rows));
    }
  }
  return 0;
}
