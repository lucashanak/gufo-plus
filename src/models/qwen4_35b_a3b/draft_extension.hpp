#ifndef GUFO_MODELS_QWEN4_35B_A3B_DRAFT_EXTENSION_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_DRAFT_EXTENSION_HPP_

#include <cstdint>
#include <vector>

namespace gufo::tokenization {
class QwenTokenizer;
}

namespace gufo::models::qwen4_35b_a3b {

/// Groups of tokens above the draft prefix that a request's MTP draft table
/// takes on demand, each in whole (draft_vocab.hpp, DraftVocab::CatchUp with
/// an extension). A group's `triggers` are the tokens, anywhere in the
/// vocabulary, whose first commit adds the group to the request's table.
/// Groups are disjoint and at most speculative::kDraftExtensionGroups. Only
/// proposals change: the target verifies every drafted token over the full
/// vocabulary, so greedy output does not.
struct DraftExtensionGroup {
  std::vector<std::int32_t> ids;       ///< ascending, above the prefix
  std::vector<std::int32_t> triggers;  ///< ascending
};
struct DraftExtensionTokens {
  std::vector<DraftExtensionGroup> groups;
};

/// One extension group per writing system: the non-special tokens above the
/// draft prefix that are Latin words or word pieces with an optional leading
/// space ("ování", " nebo"), and for each other script the tokens holding one
/// of its letters (Greek, Cyrillic, Armenian, Hebrew, Arabic, the Indic
/// scripts, Thai, Georgian, Hangul, Kana, Han). A group is triggered by any
/// token holding one of its letters, for Latin one outside ASCII ("é", "ř"),
/// so English and code keep their table until they write such a letter.
/// Tokens are classified by their decoded text alone, so any vocabulary gets
/// the groups its tokens fall into.
[[nodiscard]] DraftExtensionTokens DraftExtension(
    const tokenization::QwenTokenizer& tokenizer, std::uint32_t prefix,
    std::uint32_t vocab);

}  // namespace gufo::models::qwen4_35b_a3b

#endif
