// Prefill split invariance on real weights (#1843): a prompt synced in two
// passes, split at every row, must leave the same final logits, bit for bit,
// as one whole-prompt pass. The server splits a prompt this way whenever it
// resumes from a checkpoint, so a tail of a few rows must keep the arithmetic
// of a wide pass, or a greedy reply depends on what the cache holds.
// The same holds when the first part comes back from a snapshot's bytes (as
// from the disk cache) or from an in-pass checkpoint: the recurrence's
// pending rows (a prefill ends inside a 32-row chunk) travel with both.
//   qwen4_35b_a3b_split_prefill_test [MODEL.gguf]
// Without an argument, QWEN4_35B_A3B_MODEL names the first GGUF shard; the
// test is skipped when it is unset.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"

namespace q = gufo::models::qwen4exp;

namespace {

constexpr std::uint32_t kContext = 1024;

}  // namespace

int main(int argc, char** argv) {
  std::string path;
  if (argc == 2) {
    path = argv[1];
  } else if (argc == 1) {
    const char* model = std::getenv("QWEN4_35B_A3B_MODEL");
    if (!model || !*model) {
      std::cerr << "QWEN4_35B_A3B_MODEL is not set; skipping\n";
      return 77;
    }
    path = model;
  } else {
    std::cerr << "Usage: qwen4_35b_a3b_split_prefill_test [MODEL.gguf]\n";
    return 2;
  }
  q::ModelOptions options;
  options.max_context = kContext;
  options.traits = &gufo::models::qwen4_35b_a3b::Traits();
  options.ops = &gufo::models::qwen4_35b_a3b::rocm::Ops();
  std::string error;
  auto model = q::Model::Load(path, options, &error);
  if (!model) {
    std::cerr << "load: " << error << '\n';
    return 1;
  }
  bool passed = true;
  // Both are longer than two vector batches, so splits leave short pieces on
  // either side as well as two wide ones.
  for (const char* text :
       {"Describe a lighthouse at night in two short sentences.",
        "You are reviewing a short story about a lighthouse keeper who finds "
        "a message in a bottle. Summarize the plot in three sentences."}) {
    const auto prompt = model->Tokenize(text);
    auto whole = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      kContext, &error);
    if (!whole || !whole->Sync(prompt, &error)) {
      std::cerr << "sync: " << error << '\n';
      return 1;
    }
    const std::vector<float> expected(whole->Logits().begin(),
                                      whole->Logits().end());
    whole.reset();
    std::size_t differing = 0;
    for (std::size_t split = 1; split < prompt.size(); ++split) {
      auto session = model->CreateSession(
          gufo::core::SessionMode::kAutoregressive, kContext, &error);
      if (!session || !session->Sync(std::span(prompt).first(split), &error) ||
          !session->Sync(prompt, &error)) {
        std::cerr << "split sync: " << error << '\n';
        return 1;
      }
      const auto got = session->Logits();
      if (got.size() != expected.size() ||
          std::memcmp(got.data(), expected.data(),
                      expected.size() * sizeof(float)) != 0) {
        float worst = 0.0F;
        for (std::size_t i = 0; i < got.size() && i < expected.size(); ++i)
          worst = std::max(worst, std::abs(got[i] - expected[i]));
        std::cerr << prompt.size() << "-token prompt split " << split << '+'
                  << prompt.size() - split << " changed the final logits (max "
                  << worst << ")\n";
        ++differing;
      }
    }
    std::cout << prompt.size()
              << "-token prompt: " << prompt.size() - 1 - differing << '/'
              << prompt.size() - 1 << " splits bit-identical\n";
    passed = passed && differing == 0;
    std::size_t restored_differing = 0;
    for (std::size_t split = 1; split < prompt.size(); ++split) {
      auto first = model->CreateSession(
          gufo::core::SessionMode::kAutoregressive, kContext, &error);
      std::vector<std::unique_ptr<q::SessionSnapshot>> boundaries;
      const std::uint32_t boundary[] = {static_cast<std::uint32_t>(split)};
      // An in-pass checkpoint at the split, and a snapshot's bytes of a
      // session that ends there.
      if (!first ||
          !first->SyncThrough(prompt, boundary, &boundaries, &error) ||
          boundaries.size() != 1 || !boundaries[0]) {
        std::cerr << "checkpoint sync: " << error << '\n';
        return 1;
      }
      auto ended = model->CreateSession(
          gufo::core::SessionMode::kAutoregressive, kContext, &error);
      if (!ended || !ended->Sync(std::span(prompt).first(split), &error)) {
        std::cerr << "split sync: " << error << '\n';
        return 1;
      }
      auto snapshot = ended->SaveSnapshot(&error);
      if (!snapshot) {
        std::cerr << "save: " << error << '\n';
        return 1;
      }
      const auto bytes = snapshot->bytes();
      const std::vector<std::uint8_t> payload(bytes.begin(), bytes.end());
      snapshot.reset();
      ended.reset();
      const auto checkpoint_bytes = boundaries[0]->bytes();
      const std::vector<std::uint8_t> checkpoint(checkpoint_bytes.begin(),
                                                 checkpoint_bytes.end());
      boundaries.clear();
      first.reset();
      for (const auto* source : {&payload, &checkpoint}) {
        auto session = model->CreateSession(
            gufo::core::SessionMode::kAutoregressive, kContext, &error);
        if (!session || !session->RestoreSnapshot(*source, &error) ||
            !session->Sync(prompt, &error)) {
          std::cerr << "restored sync: " << error << '\n';
          return 1;
        }
        const auto got = session->Logits();
        if (got.size() != expected.size() ||
            std::memcmp(got.data(), expected.data(),
                        expected.size() * sizeof(float)) != 0) {
          std::cerr << prompt.size() << "-token prompt split " << split
                    << (source == &payload ? " (snapshot bytes)"
                                           : " (in-pass checkpoint)")
                    << " changed the final logits\n";
          ++restored_differing;
        }
      }
    }
    std::cout << prompt.size() << "-token prompt: "
              << 2 * (prompt.size() - 1) - restored_differing << '/'
              << 2 * (prompt.size() - 1) << " restored splits bit-identical\n";
    passed = passed && restored_differing == 0;
  }
  std::cout << (passed ? "PASS" : "FAIL") << '\n';
  return passed ? 0 : 1;
}
