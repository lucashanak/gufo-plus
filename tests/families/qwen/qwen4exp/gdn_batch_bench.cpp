// Times GatedDeltaNetBatch at Qwen4 35B-A3B decode geometry (16 key heads,
// 32 value heads, 128-wide state): `sessions` requests of `rows` rows each,
// chained through a GDN ring as the batched decode does (state read once,
// stored only on a flush). Usage: gdn_batch_bench [sessions rows replay reps
// layers] (defaults 8 3 2 400 30): `layers` sets of requests, one per launch in
// turn, so the states stream from DRAM as in a decode pass (30 layers x 8
// sessions x 2 MiB; a single set stays in the 32 MiB MALL). Prints the mean launch time and the state bandwidth,
// and a hash of the raw outputs so two builds can be compared.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

constexpr std::uint32_t kKHeads = 16, kVHeads = 32, kDim = 128;
constexpr std::uint32_t kChannels = 2 * kKHeads * kDim + kVHeads * kDim;
constexpr std::uint32_t kZ = kVHeads * kDim;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

float* Alloc(std::size_t n, std::uint32_t* seed, float scale) {
  std::vector<float> h(n);
  for (auto& v : h) {
    *seed = *seed * 1664525U + 1013904223U;
    v = scale * (static_cast<float>(*seed >> 8) / 16777216.0F - 0.5F);
  }
  float* d = nullptr;
  Check(hipMalloc(&d, n * sizeof(float)), "hipMalloc");
  Check(hipMemcpy(d, h.data(), n * sizeof(float), hipMemcpyHostToDevice),
        "upload");
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t sessions = argc > 1 ? std::atoi(argv[1]) : 8;
  const std::uint32_t rows = argc > 2 ? std::atoi(argv[2]) : 3;
  const std::uint32_t replay = argc > 3 ? std::atoi(argv[3]) : 2;
  const int reps = argc > 4 ? std::atoi(argv[4]) : 400;
  const std::uint32_t layers = argc > 5 ? std::atoi(argv[5]) : 30;
  std::uint32_t seed = 4242;
  const std::size_t ring_row = std::size_t{kKHeads} * kDim + kVHeads * (kDim + 2);
  std::vector<q::GdnBatchItem> items(sessions * layers);
  std::vector<float*> state(sessions * layers), state0(sessions * layers),
      raw(sessions * layers);
  for (std::uint32_t s = 0; s < sessions * layers; ++s) {
    auto& it = items[s];
    it.qkv = Alloc(std::size_t{rows} * kChannels, &seed, 1.0F);
    it.z = Alloc(std::size_t{rows} * kZ, &seed, 1.0F);
    it.alpha_beta = Alloc(std::size_t{rows} * 2 * kVHeads, &seed, 1.0F);
    it.conv_state = Alloc(3 * std::size_t{kChannels}, &seed, 1.0F);
    it.conv_scratch = Alloc(std::size_t{rows} * kChannels, &seed, 0.0F);
    it.qn = Alloc(std::size_t{rows} * kKHeads * kDim, &seed, 0.0F);
    it.kn = Alloc(std::size_t{rows} * kKHeads * kDim, &seed, 0.0F);
    it.raw = raw[s] = Alloc(std::size_t{rows} * kZ, &seed, 0.0F);
    state0[s] = Alloc(std::size_t{kVHeads} * kDim * kDim, &seed, 0.2F);
    it.state = state[s] = Alloc(std::size_t{kVHeads} * kDim * kDim, &seed, 0.0F);
    it.out = Alloc(std::size_t{rows} * kZ, &seed, 0.0F);
    it.n_tokens = rows;
    it.ring = Alloc(q::kGdnChainSlots * ring_row, &seed, 0.05F);
    it.chain = {0, 0, replay, 0};
  }
  const float* conv_w = Alloc(std::size_t{kChannels} * 4, &seed, 0.5F);
  const float* a = Alloc(kVHeads, &seed, 1.0F);
  const float* dt = Alloc(kVHeads, &seed, 1.0F);
  const float* norm_w = Alloc(kDim, &seed, 1.0F);
  q::GdnBatchItem* d_items = nullptr;
  Check(hipMalloc(&d_items, items.size() * sizeof(q::GdnBatchItem)), "items");
  Check(hipMemcpy(d_items, items.data(), items.size() * sizeof(q::GdnBatchItem),
                  hipMemcpyHostToDevice),
        "items upload");
  const std::size_t state_bytes = std::size_t{kVHeads} * kDim * kDim * 4;
  const auto reset = [&] {
    for (std::uint32_t s = 0; s < sessions * layers; ++s)
      Check(hipMemcpy(state[s], state0[s], state_bytes, hipMemcpyDeviceToDevice),
            "state reset");
  };
  const std::uint32_t active = (1U << sessions) - 1;
  std::uint32_t layer = 0;
  const auto launch = [&] {
    const q::GdnBatchItem* set = d_items + std::size_t{layer} * sessions;
    layer = (layer + 1) % layers;
    if (!q::GatedDeltaNetBatch(set, sessions, rows, active, kChannels, kZ,
                               conv_w, a, dt, norm_w, kKHeads, kVHeads, 1e-6F,
                               nullptr))
      throw std::runtime_error("GatedDeltaNetBatch failed");
  };
  reset();
  launch();
  Check(hipDeviceSynchronize(), "first launch");
  layer = 0;
  std::uint64_t hash = 1469598103934665603ULL;
  for (std::uint32_t s = 0; s < sessions; ++s) {
    std::vector<float> h(std::size_t{rows} * kZ);
    Check(hipMemcpy(h.data(), raw[s], h.size() * 4, hipMemcpyDeviceToHost),
          "raw download");
    for (float v : h) {
      std::uint32_t b;
      std::memcpy(&b, &v, 4);
      hash = (hash ^ b) * 1099511628211ULL;
    }
  }
  hipEvent_t e0, e1;
  Check(hipEventCreate(&e0), "event");
  Check(hipEventCreate(&e1), "event");
  for (int i = 0; i < 20; ++i)
    launch();
  Check(hipEventRecord(e0, nullptr), "record");
  for (int i = 0; i < reps; ++i)
    launch();
  Check(hipEventRecord(e1, nullptr), "record");
  Check(hipEventSynchronize(e1), "sync");
  float ms = 0;
  Check(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  const double us = 1e3 * ms / reps;
  std::printf("gdn batch layers %u sessions %u rows %u replay %u  %8.2f us/launch  state %6.1f GB/s  hash %016llx\n",
              layers, sessions, rows, replay, us,
              sessions * static_cast<double>(state_bytes) / us / 1e3,
              static_cast<unsigned long long>(hash));
  return 0;
}
