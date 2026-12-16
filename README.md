# Gufo Plus

A fork of [Gufo](https://github.com/gufo-org/gufo) for AMD Strix Halo (`gfx1151`, 128 GiB). It tracks upstream and carries work that has not been merged there yet; finished pieces are sent upstream as pull requests.

**Current branch: [`fork/v043`](https://github.com/lucashanak/gufo-plus/tree/fork/v043)**, which is upstream `main` after v0.42.0 (4401dfac, 2026-12-16) plus the changes below. It runs every text model in production here since 2026-12-16: Qwen4-35B-A3B, Flash-Next, Ornith and Qwen3.8-27B. Flash-Next, Ornith and Qwen3.8-27B give byte-identical greedy output to the previous production build (12 of 12 requests each, alone and concurrent). Qwen4 now runs on upstream's current `qwen4exp` engine, including its exact WMMA block scorer in place of this fork's approximate prefill tiles, with the fork's Qwen4 changes ported on top; against the previous build its mean KL changes by −0.0006 ± 0.0006 on 2K windows and +0.0004 ± 0.0005 on a 16K window, and prefill and decode speed are unchanged within noise. One open point: in one long test sequence, greedy DFlash2 output differed from AR on 8 of 49 prompts on a server that holds both drafters; four shorter sequences did not reproduce it, and I have not found the cause.

## What this fork adds

- **Exact outputs, also on ROCm 10.1.**
  - Qwen3.8 Flash-Next gives the same tokens regardless of batch size, how a prompt is split into prefill passes, position, context length or timing.
  - ROCm 10.1's new offload driver re-optimizes device code with full LTO, which reorders fast-math arithmetic. This fork builds HIP with `--no-offload-new-driver` and pins a few kernels, so ROCm 10.1 output is byte-identical to ROCm 7.2.
  - Every upstream merge is gated on byte-identical greedy output across all production models.
  - Qwen4-35B-A3B is the exception. It runs on upstream's shared `qwen4exp` engine, built with the new offload driver. Since `fork/v041-loomport` its arithmetic may differ from upstream's when quality holds: against llama.cpp on the CPU, mean KL may rise by at most 0.001 and next-token NLL by at most 0.003 (paired 95 % intervals), and top-1 agreement may drop by at most 0.3 points. Speculative decoding still gives AR's exact output, and batch width and seeded sampling still do not change any bytes. Prompt splitting does not change the bytes of short prompts; the split test covers every split point of two short prompts. Long prompts were not split-invariant even before the capped union below: an 84K-token prompt prefilled in 2,050-row passes instead of 2,048-row passes gives different logits (97.4 % argmax agreement, NLL −0.0004).
- **Flash-Next expert formats.** Decode handles 18 expert formats found in llama.cpp and Unsloth mixes (IQ1–IQ4, IQ4_NL, Q2_K–Q6_K, Q4_0/Q4_1/Q5_0/Q5_1, Q8_0), with WMMA prefill for the common ones.
- **Flash-Next speed.**
  - Long prompt-lookup copies are verified 64 rows wide and extended by derived lookup, which speeds up code rewrites severalfold over plain decode.
  - The draft head reads a vocabulary subset, and the IQ4_XS HC path is fused.
  - Prefill waits sleep instead of spinning a CPU core. On Strix Halo a busy core takes package power from the GPU, which matters at a power limit.
- **8-bit K/V rows.** Flash-Next and Qwen3.8-27B store K/V in 8 bits with an F16 scale per 16 values, inside upstream's growing K/V regions. 27B verifies drafts through shared-row 8-bit attention (+8 % decode at 39K context).
- **Flash-Next on its own engine.** Upstream runs Flash-Next and Qwen4 on one shared `qwen4exp` engine. This fork keeps Flash-Next on its previous engine until the shared one gives the same bytes.
- **Qwen4-35B-A3B speed** (on upstream's shared engine).
  - Prompt-lookup drafts are copied from tool results while the model writes them.
  - The small MTP head drafts in every batch, and PLE rows of MTP chains are prefetched while they are drafted.
  - Copies keep the widest width that shared session state allows.
  - Prompt passes of 8,192 rows or more are waited for asleep.
  - **Prefill indexer scorer on WMMA.** In prompt passes, the sparse-attention indexer scores its key blocks on F16 WMMA, with the queries split into high and low halves (about 22 bits) and 32-query tiles that share key panels in LDS. Decode, verification and batched rows keep the F32 scorer. A 175K-token prompt is processed 4.4 % faster. Mean KL on a 16K window rises by 0.00006 ± 0.00037, and NLL is unchanged.
  - **Output head on int8 WMMA.** The Q6_K output head (248,320 × 2,048) runs on int8 WMMA in one weight pass for up to 32 rows. Each workgroup decodes 32 head rows once into LDS, and the next block's loads are issued behind the current matrix work. It takes 2.0 ms for 1–16 rows and 2.6–2.8 ms for 17–32, against 1.8 ms for one row and 5.2–10.4 ms for 16–32 rows with the previous dp4a kernel. Every width gives a row its one-row result bit for bit, so speculative decoding still matches AR. Eight-user decode is 3.8 % faster, and replayed coding-agent traffic is 8 % faster at four parallel requests (2.7 % single-stream).
  - **Routed down projection per expert run.** Slots that share an expert read its Q5_K/Q6_K down rows once per run of up to eight. Outputs are byte-identical.
  - **Batched decode rounds.** A decode batch's PLE rows project from a device copy of the n-gram embeddings instead of mapped host memory. The router selects and groups routed experts in one launch. GDN and shared-expert epilogues keep their Q8_1 rows, and the HC down projection runs in one launch. Q4_K and Q5_K expert gate/up run in split waves, and Q5_K down runs are staged in LDS. Text sessions of vision-capable models now batch their sparse attention; before, the empty mRoPE descriptor sent every row through its own launch. Outputs are byte-identical. Eight-user decode is 7 % faster, four-user 5.5 %, and single-stream 3–6.5 %.
  - **Prefill block selection** scores 128 queries per workgroup, byte-identical.
  - **Chunked GDN prefill.** Prompt passes run the Gated DeltaNet recurrence in its chunked (WY) form on WMMA, in 32-row chunks counted from where the stored state stands. The rows of a last, partial chunk (at most 31) stay pending beside the state, in session and snapshot state, and rejoin the next pass's first chunk, so a prompt split anywhere gives the same bits as the unsplit pass. Decode and verification keep the token recurrence. On gfx1151 an output row of a WMMA product depends on the B rows that its zero A entries meet, so the triangular products run their diagonal 16×16 blocks on VALU and only the strictly lower blocks on WMMA. The router GEMM uses 128×64 tiles. Prompts of 8K–175K tokens are processed 2.8–3.6 % faster; decode and concurrent serving are unchanged. Mean KL on a 16K window changes by −0.00016 ± 0.00042 and NLL by +0.00013.
  - **Drafter per request.** Started with `--speculative mtp --dflash-model PATH`, the server loads DFlash2 beside MTP (about +0.5 GB). A chat, Messages or Responses request may send `"speculative": "mtp"` or `"dflash2"`; without the field a greedy request that does not think drafts with MTP, byte-identical to an MTP-only server. The drafter is part of the prompt cache identity, so cached prefixes and RAM snapshots never cross drafters. Mixed batches work. On replayed coding-agent traffic (sampled, thinking on, tools) DFlash2 decodes 13 % faster single-stream and 8 % faster at 4 parallel requests.
  - **Sampled requests draft with DFlash2.** A request that samples (temperature above zero, including the model's default sampling) and names no drafter uses DFlash2 when the server offers it; `"speculative": "mtp"` keeps MTP. Sampled MTP keeps fewer proposals per verification than greedy MTP, and DFlash2 holds up better. Greedy output does not change, and a fixed seed still gives the same bytes alone or in a batch of eight. On chat requests at the model's default sampling (thinking on, Czech and English), single-stream decode is 4–9 % faster, with Czech the lower end. Four users get 12.6 % more aggregate throughput and eight users 11.4 %.
  - **Thinking requests draft with DFlash2 too.** A greedy request whose prompt opens reasoning (thinking on) and names no drafter also uses DFlash2; greedy requests without thinking keep MTP. With greedy decoding both drafters accept about as many tokens per step (3.25 against 3.24 with thinking on), and DFlash2's step is cheaper. On the 149-question IQ suite (greedy, thinking on, eight requests at a time), generation takes 397.7 s instead of 423.6 s (−6.1 %), with identical answers. Without thinking, DFlash2 would be 3 % slower and 14–19 % slower on Czech and Russian, so those requests stay on MTP. The choice reads only the request, so greedy output never depends on it and seeded output stays reproducible.
  - **Capped sparse-attention union (approximate).** In prompt passes, each four-query group of the sparse attention gathers its key blocks from the union of the four selections. For Qwen4 that union is now capped at 640 blocks, the way Loom does it: blocks chosen by all four queries go first, then by three, two and one, each tier in block order. The always-visible tail stays, and every query keeps its own mask inside the capped union. Flash-Next keeps the exact union. Prompts of 43K tokens are processed 3.6 % faster and of 175K 5.1 %; up to 31K the change is within 2.5 %, and decode is unchanged. This is the one change here that misses the KL criterion: mean KL on a 16K window rises by 0.0033 ± 0.0006 and top-1 agreement drops by 0.28 points. I kept it because NLL on real text does not get worse (+0.0011 ± 0.0023 on the 2K-window set, +0.0003 ± 0.0015 on an 84K prompt, −0.0022 ± 0.0012 on a 175K code prompt) and because on 22 IQ questions, each asked in four whitespace variants, it passes 65 of 88 against 63 for the previous build. Prompts of at most 2K tokens give the same bytes as before. The output depends on how the queries fall into groups of four, so splitting a long prompt at a point that is not a multiple of four changes it; long prompts were not split-invariant before this change either (see above).
- **Fine-tuned MTP head for Swift 1.5.** Swift ships the base model's MTP head. A head trained on Swift's own outputs raises draft acceptance by 4–6 points (+3–5 % decode), with byte-identical outputs.
- **Qwen3.6-35B-A3B / Ornith 1.5 35B** (extension `qwen36_35b_a3b`).
  - Native MTP, history drafting and DFlash2 next to MTP.
  - 8-bit K/V capped by `--kv-cache-bytes`.
  - A fused decode MoE prologue (+3 %).
- **Serving.**
  - `--reasoning-budget-fraction` sets the thinking budget as a share of `max_tokens`, with Qwen's wrap-up.
  - `POST /v1/messages/render` shows the prompt that an Anthropic Messages request becomes.

## Results

149-question quality suite on one Strix Halo, 8 sessions, speculative decoding on:

| Model | IQ | Suite time | Tokens |
| --- | ---: | ---: | ---: |
| Swift 1.5 Qwen3.8 Flash-Next IQ4_XS + fine-tuned MTP head | 95.3 | **957 s** | 82,267 |
| Ornith 1.5 35B Q6dense | 90.6 | 951 s | 125,223 |
| Qwen3.8 Flash-Next, v3 recipe | 95.3 | 1,361 s | 133,578 |
| Halogen (closed source), same machine | 95.3 | 1,789 s | 136,589 |
| Qwen4-35B-A3B UD-Q4_K_XL ¹ | 95.3 | 506 s | 68,237 |
| Swift-Qwen4-35B-A3B Q4_K_XL ² | 96.6 | 358 s | 53,490 |

The first four scores use the suite's original answer keys. `fork/v041-drafter` produces byte-identical outputs to the Flash-Next and Ornith runs.

¹ Scored with the corrected keys (148 questions), on `fork/v041-loomport`. `fork/v041` scored the same 95.3 (141/148) with 68,466 tokens in 559 s, and the same questions failed on both. The model scored 96.6 on `fork/v040`. The difference is greedy output that changed with upstream's numerics (#1674, #1712, #1754); the per-question changes look like trajectory noise. With the chunked GDN prefill the branch scored 93.2 (138/148, 64,575 tokens): five answers were lost and two gained. On 18 borderline questions reworded in three whitespace-only ways, the previous build passes 39 of 54 and this one 40 of 54, and the previous build's own greedy answer changes in 18 of the 54 rewordings (none on six control questions), so I read the drop as greedy noise; the KL gate passes.

² [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B), a fine-tune that thinks in fewer tokens, scored with the corrected keys (143/148) on `fork/v043` 5b773857; it serves Qwen4 here since 2026-12-15. On `fork/v041-loomport` 04a6a415 it scored 95.9 (142/148, 53,617 tokens, 381 s). The comparisons that follow are from that build. On the same build, UD-Q4_K_XL scored 93.9 (139/148, 64,562 tokens, 443 s). Engine speed is the same for both weights (8-session decode 158 vs 157 tok/s, 31K prefill 3,181 vs 3,186 tok/s). On 22 borderline questions, each asked in four whitespace variants, Swift passes 69 of 92 and UD-Q4_K_XL 68, with 21 % fewer tokens, so I read the IQ gap as noise and the token saving as real. The agentic score is the same (75.0, 4.0 turns).

## Upstream status

| PR | Change | State |
| --- | --- | --- |
| [#875](https://github.com/gufo-org/gufo/pull/875) | Prefill rows independent of the pass route | merged, v0.28.1 |
| [#882](https://github.com/gufo-org/gufo/pull/882) | Confidence-gated MTP chains | merged, v0.28.1 |
| [#876](https://github.com/gufo-org/gufo/pull/876) | Dense sweep of pre-budget rows in budget-crossing chains | merged, v0.29.0 |
| [#877](https://github.com/gufo-org/gufo/pull/877) | Four-token prefill alignment, disk readahead progress | merged, v0.29.0 |
| [#881](https://github.com/gufo-org/gufo/pull/881) | Idle-spill polling backoff | merged, v0.29.0 |
| [#883](https://github.com/gufo-org/gufo/pull/883) | Every GGML block format in core | merged as [#930](https://github.com/gufo-org/gufo/pull/930), v0.29.0 |
| [#884](https://github.com/gufo-org/gufo/pull/884) | Q8_0 PLE n-gram tables | merged, v0.29.0 |
| [#890](https://github.com/gufo-org/gufo/pull/890) | Register-resident routed prefill experts | merged, v0.29.0 |
| [#891](https://github.com/gufo-org/gufo/pull/891) | 16,384-row prefill passes | merged as [#933](https://github.com/gufo-org/gufo/pull/933), v0.29.0 |
| [#894](https://github.com/gufo-org/gufo/pull/894) | One-launch decode HC mixer | merged, v0.29.0 |
| [#895](https://github.com/gufo-org/gufo/pull/895) | Fused prefill DeltaNet | merged, v0.29.0 |
| [#950](https://github.com/gufo-org/gufo/pull/950) | BF16 HC inject rows widened to F32 | merged, v0.29.0 |
| [#961](https://github.com/gufo-org/gufo/pull/961) | Long prompt-lookup copies verified in one wide pass | merged, v0.29.0 |
| [#990](https://github.com/gufo-org/gufo/pull/990) | IQ4 small-batch K-quant steps without ROCm 10.1 spills | merged, v0.29.0 |
| [#992](https://github.com/gufo-org/gufo/pull/992) | Wide prompt-lookup verification for Qwen3.8-27B | merged, v0.29.0 |
| [#993](https://github.com/gufo-org/gufo/pull/993) | Draft hidden row counted in session bytes | merged, v0.29.0 |
| [#963](https://github.com/gufo-org/gufo/pull/963) | Prompt checkpoints inside prefill passes | merged, v0.30.0 |
| [#1404](https://github.com/gufo-org/gufo/pull/1404) | Messages `tool_reference` results and mid-session tool changes | merged, v0.38.0 |
| [#1438](https://github.com/gufo-org/gufo/pull/1438) | Over-long Messages prompts answered in Anthropic's prompt-too-long wording | merged, v0.38.0 |
| [#1440](https://github.com/gufo-org/gufo/pull/1440) | Tool call marker banned under `tool_choice` none | merged, v0.38.0 |
| [#1439](https://github.com/gufo-org/gufo/pull/1439) | `response_format` with a root `anyOf` of objects; typeless `const`/`enum` | merged, after v0.38.1 |
| [#1694](https://github.com/gufo-org/gufo/pull/1694) | Qwen4 mixed MTP head batches projected by the head each row chose | merged, v0.41.0 |
| [#1695](https://github.com/gufo-org/gufo/pull/1695) | Qwen4 skips verifying a weak final proposal when decoding alone | merged, v0.41.0 |
| [#1696](https://github.com/gufo-org/gufo/pull/1696) | Qwen4 Q6_K head reads two rows per wave | merged, v0.41.0 |
| [#1697](https://github.com/gufo-org/gufo/pull/1697) | Qwen4 Q5_K expert batches over eight rows through split kernels | merged, v0.41.0 |
| [#1363](https://github.com/gufo-org/gufo/pull/1363) | State page reclaim braked by page-cache refaults | merged, after v0.41.0 |
| [#1861](https://github.com/gufo-org/gufo/pull/1861) | Shortest remaining prompt prefilled first, with aging | merged, after v0.41.0 |
| [#1872](https://github.com/gufo-org/gufo/pull/1872) | Qwen4 MTP draft table extended by the scripts a request writes | merged, after v0.41.0; replaced #1698 and #1862 |
| [#1871](https://github.com/gufo-org/gufo/issues/1871) (issue) | Seeded sampled Qwen4 requests price MTP drafts at the configured `--sessions` row | open |
| [#1437](https://github.com/gufo-org/gufo/pull/1437) | GPU TLB flush after every remap settle | closed; upstream's [#1429](https://github.com/gufo-org/gufo/pull/1429) (v0.38.0) fixes the same fault |
| [#893](https://github.com/gufo-org/gufo/pull/893) | 8-bit growing K/V | closed; growth is upstream (#1251, #1258), 8-bit rows stay here |
| [#878](https://github.com/gufo-org/gufo/pull/878) | `--reasoning-budget-fraction` | closed (`--reasoning-budget` covers it upstream); kept here |
| [#879](https://github.com/gufo-org/gufo/pull/879) | Model-chosen prefill budget | closed; superseded by upstream's layer-split prefill |
| [#892](https://github.com/gufo-org/gufo/pull/892), [#962](https://github.com/gufo-org/gufo/pull/962) | Prefill waits without busy-polling | closed (~1 % slower serve prefill at stock ~141 W; upstream [#987](https://github.com/gufo-org/gufo/issues/987) tracks enabling it on power-limited hosts); kept here for a 120 W package limit |
| [#880](https://github.com/gufo-org/gufo/pull/880) | Grid checkpoints keep long passes whole | closed (slower partial restores); replaced by #963 |
| [#985](https://github.com/gufo-org/gufo/pull/985) | Four-token passes and checkpoints | closed as a duplicate of #877 |

Building, running and model documentation are the same as upstream; the original README follows.

---

# Gufo: The ***Open Source*** Strix Halo AI engine 

<p align="center">
  <img src="assets/gufo-logo.jpg" alt="Gufo logo" width="180">
</p>

Gufo is a vertical local inference engine for Linux and Windows, specifically built and optimized for AMD Strix Halo hardware:
Ryzen AI MAX+ 395 systems with Radeon 8060S (`gfx1151`), up to 128 GiB of unified memory.

**Contributions are welcome!**

See the [changelog](CHANGELOG.md) and [GitHub Releases](https://github.com/gufo-org/gufo/releases)
for user-facing changes and release history.

> [!TIP]
> Check out **[Gufo RDMA for Dual Strix Halo](https://github.com/neuhaus/gufo)**, a Gufo variant that has not been merged yet!

## Models and benchmarks

All model documentation lives under [docs/models](docs/models/README.md):

| Model | Inference modes | Hugging Face weights | Benchmarks | Quality |
| --- | --- | --- | --- | --- |
| [Qwen3.8 27B](docs/models/qwen3.8-27b/README.md) | Q4/Q8, images, AR, DFlash2 | Unsloth [Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q4_K_XL.gguf) / [Q8_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q8_K_XL.gguf) · [DFlash2 Q4_K_M](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/blob/2d9571f8ce46e151f61c6499c99dee6079e1d610/Qwen3.8-27B-DFlash2-Q4_K_M.gguf) | Q4: **648.89 tok/s pp**; up to **71.55 tok/s tg** single user and **128.42 aggregated tok/s** on 8 concurrent requests with DFlash2 · [Benchmarks](docs/models/qwen3.8-27b/BENCHMARKS.md) | [Quality](docs/models/qwen3.8-27b/QUALITY.md) |
| [Qwen3.8 Flash-Next](docs/models/qwen3.8-flash-next/README.md) | Q4, images, AR, MTP | Unsloth [Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL) · [MTP Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/38bb39ee97821de2c9009abb7e93950eec396e66/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf) | **1,801.01 tok/s pp** (AR); up to **116.93 tok/s tg** single user and **245.81 aggregated tok/s** on 8 concurrent requests with MTP · [Benchmarks](docs/models/qwen3.8-flash-next/BENCHMARKS.md) | [Quality](docs/models/qwen3.8-flash-next/QUALITY.md) |
| [Qwen3.6 35B-A3B](docs/models/qwen3.6-35b-a3b/README.md) | Q6dense, AR, MTP | [Q6dense with native MTP](https://huggingface.co/ligamentexceed/Qwen3.6-35B-A3B-Q6dense-GGUF/blob/cd429bbcdc0a2843bdc509c804088013ed7212a4/Qwen3.6-35B-A3B-Q6dense.gguf) | **3,095.44 tok/s pp** at 4,096 depth; up to **190.67 tok/s tg** single user and **334.35 aggregated tok/s** on 8 concurrent requests with MTP · [Benchmarks](docs/models/qwen3.6-35b-a3b/BENCHMARKS.md) | [Quality](docs/models/qwen3.6-35b-a3b/QUALITY.md) |
| [DeepSeek V4 Flash](docs/models/deepseek-v4-flash/README.md) | AR, DSpark | [antirez Flash 0731 IQ2XXS](https://huggingface.co/antirez/deepseek-v4-gguf/blob/1cd7b564460821938add0475a60b942c409295e0/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf) · [DSpark](https://huggingface.co/antirez/deepseek-v4-gguf/blob/e7f04037032990db0346398d249baf9fb9df1ccc/DeepSeek-V4-Flash-DSpark-support-0731.gguf) | **484.62 tok/s pp**; up to **26.62 tok/s tg** single user and **54.74 aggregated tok/s** on 8 concurrent requests with DSpark · [Benchmarks](docs/models/deepseek-v4-flash/BENCHMARKS.md) | [Quality](docs/models/deepseek-v4-flash/QUALITY.md) |
| [Qwen3-ASR 1.7B](docs/models/qwen3-asr/README.md) | Speech recognition | [BF16](https://huggingface.co/Qwen/Qwen3-ASR-1.7B/tree/7278e1e70fe206f11671096ffdd38061171dd6e5) | **15.27× realtime** · [Benchmarks](docs/models/qwen3-asr/BENCHMARKS.md) | [Quality](docs/models/qwen3-asr/QUALITY.md) |
| [EmbeddingGemma 2](docs/models/embeddinggemma-2/README.md) | Text and image embeddings | [BF16](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b) | Up to **41.5k tokens/s** over HTTP; **13.0 ms** for a 404-token request · [Benchmarks](docs/models/embeddinggemma-2/BENCHMARKS.md) | [Quality](docs/models/embeddinggemma-2/QUALITY.md) |
| [Qwen3-TTS 1.7B](docs/models/qwen3-tts/README.md) | Speech synthesis and voice cloning | BF16 [CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) / [VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) / [Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Up to **2.54× realtime**; **201 ms** to first audio (CustomVoice) · [Benchmarks](docs/models/qwen3-tts/BENCHMARKS.md) | [Quality](docs/models/qwen3-tts/QUALITY.md) |
| [Qwen-Image-2.1](docs/models/qwen-image-2.1/README.md) | BF16 image generation and editing | [Complete pipeline](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/b3179ad355be050328e483a9dfdd9e60cd62adfa) | In progress · [Benchmarks](docs/models/qwen-image-2.1/BENCHMARKS.md) | [Quality](docs/models/qwen-image-2.1/QUALITY.md) |
| [MiniMax H3](docs/models/minimax-h3/README.md) | BF16 text to video/audio | [FL2VA pipeline](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe/FL2VA) | In progress · [Benchmarks](docs/models/minimax-h3/BENCHMARKS.md) | [Quality](docs/models/minimax-h3/QUALITY.md) |

Peak measured workloads; text pp is autoregressive (AR), while tg uses the
named speculative mode. Peaks include repetitive output; aggregate tg sums
individual request decode rates. Qwen27B's single-user peak uses the short-prompt
C1 workload. Audio excludes loading.
Each model guide lists the required files and complete benchmark settings.

## Philosophy

- Contributions are welcome! We need the help of Strix Halo community to keep improving gufo!
- We would like this to be the one-stop shop for Strix Halo Local AI enthusiasts: batteries included for text, audio, image, and video models.
- Build and optimize specifically for the Strix Halo 128 GiB hardware. Smaller memory configurations should still work and preserve the speed benefits for models that can fit on memory.
- Support only the best available models for their size that can run on this hardware: less code to maintain, more focused optimization and testing work.
- Preserve quality when optimizing. Each model's quality report records independent numerical checks, execution consistency and unresolved gaps. Don't reuse kernels across different models to limit blast radius of a code change.
- Treat concurrent requests, cancellation and conversation caching as first-class workloads.
- Keep production dependencies small and development tools separate.

## Quickstart

```sh
hf download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q8_K_XL.gguf \
  --revision 4ca720788d1e01f1bff70c033e0d0028fd02e502 \
  --repo-type model \
  --local-dir models/Qwen3.8-27B-GGUF
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF \
  Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --revision 2d9571f8ce46e151f61c6499c99dee6079e1d610 \
  --repo-type model \
  --local-dir models/Qwen3.8-27B-DFlash2-GGUF
podman pull ghcr.io/gufo-org/toolboxes/gufo-runtime:latest
podman run --rm \
  --userns=keep-id:uid=1000,gid=1000 \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add keep-groups \
  --ulimit memlock=-1 \
  -p 8080:8080 \
  -v ./models:/models:ro \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:latest \
  gufo serve --host 0.0.0.0 --port 8080 llm \
  --model /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  --speculative dflash2 \
  --dflash-model /models/Qwen3.8-27B-DFlash2-GGUF/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
```

Rootless Podman needs `crun` for `--group-add keep-groups`. Your host user must
have read/write access to `/dev/kfd` and `/dev/dri/renderD*`, usually through the
`render` and `video` groups; log out and back in after changing membership.
Container groups named `video`/`render` do not preserve host supplementary
groups. Check `id`, `ls -l /dev/kfd /dev/dri/renderD*`, and
`podman info --format '{{.Host.OCIRuntime.Name}}'` if ROCm reports no device.
See [Podman's rootless group-access guidance](https://github.com/containers/podman/blob/main/troubleshooting.md#20-passed-in-devices-or-files-cant-be-accessed-in-rootless-container).

On Fedora or another SELinux-enforcing host, GPU enumeration can succeed while
SELinux blocks mapping `/dev/kfd`, causing ROCr to report a misleading
“Memory critical” error. Check the **host** audit log:

```sh
sudo ausearch -m avc -ts recent | grep -E '/dev/kfd|hsa_device_t'
```

If it shows a denied `map` for the container, Podman documents this fix:

```sh
sudo setsebool -P container_use_devices true
```

This persistently allows containers to access device labels for devices passed
into them; it affects all containers on that host. Review that policy scope
before enabling it. See [Podman's device documentation](https://docs.podman.io/en/latest/markdown/podman-run.1.html#device-host-device-container-device-permissions)
and the [SELinux container policy](https://github.com/containers/container-selinux/blob/main/container.te).

Then, from another terminal, ask it something through the OpenAI-compatible API:

```sh
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B-UD-Q8_K_XL",
    "messages": [{"role": "user", "content": "Say something"}]
  }'
```

For Open WebUI, VS Code, OpenAI SDK and Responses-API clients (for example
Codex), set the API base URL to `http://localhost:8080/v1`. Chat Completions and
Responses support text, images, function tools, structured output and streaming.
See the [API contract](docs/SERVER.md).

The text server uses the model's native context by default and generates until
EOS or the context is full. `--context N` sets context capacity per session;
`--max-tokens N` sets a default response limit that clients can override.
Reasoning tokens count toward that response limit.

## Harness notes

- **Qwen with Codex:** Codex sends developer messages mid-conversation, after
  compaction or a settings change. Qwen's template accepts only one leading
  system turn, so Gufo moves them there. The request that introduces one is
  prefilled again; later requests reuse the cache. See the
  [API contract](docs/SERVER.md).
- **Qwen with Claude Code:** not supported. Claude Code adds a system message
  to `messages` on every turn, so Gufo moves a new one to the leading system
  turn each time and every request prefills the whole history again (#522).

## Build from source

Production packages target Linux x86-64 on AMD Strix Halo (`gfx1151`).
Windows x86-64 is a supported native build target for development; see
[BUILD-WINDOWS.md](BUILD-WINDOWS.md). CMake owns
one production configuration for both Nix and ordinary Linux builds. Tests,
profilers, tuning executables and Python reference runners are not installed
with the production package. No `build.sh` wrapper is needed.

### With Nix

```sh
nix build
./result/bin/gufo diagnose
./result/bin/gufo serve llm --model /path/to/model.gguf
```

[flake.lock](flake.lock) pins the dependencies. `nix develop` adds profiling,
model-download and independent evaluation tools; these are not runtime
requirements. Optional benchmark baselines are selected separately with
`nix shell .#ds4-reference`, `.#llama-cpp-reference` or
`.#llama-cpp-mtp-reference`; see [benchmarking](docs/BENCHMARKS.md).
See [testing](docs/TESTING.md) for the small hosted CI suite and
explicit local quality checks.

Prebuilt store paths are published to the `gufo` Cachix cache. The flake
declares it in `nixConfig`: users listed in `trusted-users` are asked to accept
it, or pass `--accept-flake-config`. Nix ignores it for other users; add it
system-wide with `cachix use gufo` or in `/etc/nix/nix.conf`:

```
extra-substituters = https://gufo.cachix.org
extra-trusted-public-keys = gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE=
```

The Nix package and development shell use ROCm 10.1.0 (HIP Clang 24)
from the pinned [nixpkgs ROCm 10.1 update](https://github.com/NixOS/nixpkgs/pull/573885).
Python, Python packages and general build dependencies come from the pinned
`nixos-unstable` input. The ROCm package set comes from the separate fork,
retaining its compiler/runtime dependencies to reuse the gfx1151 binaries on
`gufo.cachix.org`. All Nix workflows configure this cache explicitly.
Both include a [queue-memory patch](.devops/nix/patches/rocr-fixed-cwsr-rocm10.patch)
for Strix Halo. It keeps queue save/restore buffers, launch/copy arenas and
code-loading staging resident during host memory compaction, while retaining
managed-memory support and the ordinary fine-grained host-allocation policy.

### Without Nix

Install a C++20 compiler, CMake 3.21+, Ninja, pkg-config and the
following development libraries. The pinned Nix toolchain uses GCC
16.2 and ROCm 10.1.0 (HIP Clang 24). Attention and audio convolution kernels are compiled
directly from HIP. Python, Triton/AOTriton, Composable Kernel and MIOpen are
not production build or runtime requirements.
For the same protection against queue evictions as the Nix build, apply the
ROCr patch above when building your runtime. Flash-Next's host buffers also use
Linux long-term pins, with ordinary HIP registration retained when system
limits disallow those pins. Gufo leaves `HSA_USERPTR_FOR_PAGED_MEM` unchanged.

| Dependency | Used for |
| --- | --- |
| ROCm HIP compiler/runtime, hipBLAS, hipBLASLt, rocBLAS | GPU execution and matrix multiplication |
| hipCUB, rocPRIM, rocWMMA headers | Compiled GPU kernels |
| ICU, libcurl, OpenSSL, libpng, libjpeg, libwebp | Tokenization, HTTPS, hashing and images |
| FFmpeg development libraries | Video embedding decoding and RGB conversion |
| libsndfile, libsoxr | Audio decoding and reference-compatible resampling |
| FFmpeg and ffprobe | Video/audio output; invoked as separate executables |

Install ROCm using [AMD's Linux instructions](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/).
Use the development packages for the libraries above. ROCm normally installs
under `/opt/rocm`.

For example, on Debian/Ubuntu the ordinary system libraries are:

```sh
sudo apt install build-essential cmake ninja-build pkg-config \
  libicu-dev libcurl4-openssl-dev libssl-dev libpng-dev libjpeg-dev libwebp-dev libsndfile1-dev libsoxr-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev ffmpeg

# ROCm libraries from the table, named as AMD's repository ships them.
sudo apt install hipblas-dev hipblaslt-dev rocblas-dev \
  hipcub-dev rocprim-dev rocwmma-dev

cmake --preset release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build --preset release --parallel 4
./build/release/gufo diagnose
./build/release/gufo serve llm --model /path/to/model.gguf
```

Configuring fails at `find_package(hipblas)` when those ROCm packages are
missing. Other distributions name them `-devel` instead of `-dev`.
For nonstandard installations, pass ordinary CMake paths, for example
`cmake --preset release -DCMAKE_PREFIX_PATH="/opt/rocm"`.
If compiler discovery picks a system Clang, also pass
`-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++`.
Use `cmake --install build/release` to install Gufo,
its runtime data and license notices. The GPU driver must allow your user to
access `/dev/kfd` and `/dev/dri`; model weights are acquired separately.

The same source, compiler flags and install rules serve both builds. Nix pins
the complete toolchain for reproducible comparisons; changing the compiler or
math libraries requires the affected model's quality checks.

## License

Gufo's original code is [MIT licensed](LICENSE). Adapted code and dependencies
retain their own notices in [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
and `licenses/`, installed under `share/licenses/gufo`. Model weights are not
bundled and retain their publishers' terms.

## Reference Projects

The initial design is informed by the following open source projects:

- [llama.cpp](https://github.com/ggml-org/llama.cpp) for compact model serving, GGUF, and CPU/GPU correctness paths.
- [LaurentZuijdwijk/llama.cpp](https://github.com/LaurentZuijdwijk/llama.cpp), [Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp), and [gaetan-puleo/llama-cpp-strix-halo](https://github.com/gaetan-puleo/llama-cpp-strix-halo) for Strix Halo optimization inspiration.
- [vLLM](https://github.com/vllm-project/vllm) for continuous batching and paged request scheduling.
- [hipEngine](https://github.com/shisa-ai/hipEngine) for torch-free HIP execution, and native speculative-cycle work.
- [ds4](https://github.com/antirez/ds4) for DeepSeek V4 Flash, MoE scheduling, and DSpark.
- [audio.cpp](https://github.com/0xShug0/audio.cpp) for audio models for tts and asr tasks.
