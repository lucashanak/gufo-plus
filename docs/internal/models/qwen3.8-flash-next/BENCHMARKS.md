# Qwen3.8 Flash-Next benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Unsloth `UD-Q4_K_XL` target
with shared-Q8_0 MTP; adaptive drafting. HTTP, greedy, thinking off.
Gufo `fec4759d` (October 18, 2026); llama.cpp `b11069` AR and `6fcaa16f` MTP
(September 22–23). Positive gain favors Gufo.
[Quality and measurement details](QUALITY.md#benchmark-method) · [Model identities](artifacts/model-identities.json)

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.
Context capacities differ between engines; see the measurement details.

<!-- bench:single-ar -->
| Flash-Next Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1801.01 | 489.59 | +267.9% | 28.29 | 22.20 | +27.4% |
| 4,096 | 1727.95 | 455.24 | +279.6% | 28.27 | 21.21 | +33.3% |
| 8,192 | 1721.41 | 428.85 | +301.4% | 28.27 | 20.40 | +38.6% |
| 12,288 | 1710.64 | 400.21 | +327.4% | 28.21 | 19.64 | +43.6% |
| 16,384 | 1706.86 | 375.89 | +354.1% | 28.25 | 18.95 | +49.1% |
| 32,768 | 1672.60 | 301.31 | +455.1% | 28.18 | 16.54 | +70.4% |
| 65,536 | 1602.93 | 221.94 | +622.2% | 28.09 | 11.62 | +141.7% |
| 131,072 | 1557.18 | 144.78 | +975.5% | 27.85 | 7.98 | +249.0% |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, MTP

pp is the highest measured rate per engine and depth across mixed/repetitive
text, including Gufo predictor catch-up.

<!-- bench:single-mtp -->
| Flash-Next Q4 MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1734.96 ± 0.85 | 468.76 | +270.1% | 35.79 | 31.73 | +12.8% | 116.93 ± 0.10 | 48.12 | +143.0% |
| 4,096 | 1676.83 ± 1.73 | 423.79 | +295.7% | 37.64 | 34.48 | +9.2% | 116.41 ± 0.07 | 45.71 | +154.7% |
| 8,192 | 1669.91 | 394.98 | +322.8% | 36.91 | 32.20 | +14.6% | 114.08 ± 0.01 | 44.31 | +157.5% |
| 12,288 | 1660.54 ± 1.22 | 365.91 | +353.8% | 39.28 | 32.32 | +21.5% | 105.48 ± 0.15 | 43.53 | +142.3% |
| 16,384 | 1635.18 | 341.98 | +378.2% | 40.54 | 32.07 | +26.4% | 113.32 ± 0.23 | 43.66 | +159.6% |
| 32,768 | 1618.63 | 277.61 | +483.1% | 39.97 | 25.41 | +57.3% | 105.38 ± 0.17 | 39.28 | +168.3% |
| 65,536 | 1556.32 | 208.04 | +648.1% | 39.23 | 19.65 | +99.6% | 104.78 ± 0.21 | 27.75 | +277.6% |
| 131,072 | 1481.19 | 135.42 | +993.8% | 39.87 | 14.63 | +172.5% | 108.37 | 20.96 | +417.0% |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-mtp.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
All sessions prefilled before timed decoding; throughput sums individual rates.
llama.cpp re-evaluates its four-token checkpoint tail.

<!-- bench:multi-ar -->
| Flash-Next Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 28.24 | 22.34 | +26.4% |
| 2 | 50.66 | 37.08 | +36.6% |
| 4 | 86.01 | 54.82 | +56.9% |
| 6 | 108.34 | 65.34 | +65.8% |
| 8 | 125.48 | 68.79 | +82.4% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, MTP

Same pp2048 mixed/repetitive prompts as single-user d0, tg128, context 4096
per user. All sessions prefilled before timed decoding; rates sum individual
request decode rates. C1 cross-checks the single-user table.

<!-- bench:multi-mtp -->
| Flash-Next Q4 MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35.74 | 31.77 | +12.5% | 116.50 | 46.93 | +148.2% |
| 2 | 61.30 | 42.79 | +43.3% | 165.50 | 52.57 | +214.8% |
| 4 | 88.77 | 48.78 | +82.0% | 218.12 | 48.23 | +352.2% |
| 6 | 109.74 | 52.59 | +108.7% | 231.85 | 48.51 | +377.9% |
| 8 | 127.02 | 61.92 | +105.1% | 245.81 | 58.13 | +322.9% |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-mtp.svg)

## DFlash2 against MTP (December 1, 2026)

HTTP decode, gfx1151, UD-Q4_K_XL target; DFlash2 is incoai's Q4_K_M drafter,
MTP the shared Q8_0 head on main `9ed257a7`. One matched run per cell. Eight chat prompts (code, prose,
Italian, JSON, C++, math, rewrite, reasoning; thinking on), geometric mean of
per-request decode tok/s; concurrent rows are the aggregate of each wave
(`--sessions 8 --context 65536`: MTP does not fit eight 262,144-token
sessions). Greedy outputs are identical across AR, MTP and DFlash2 in every
cell.

| Workload | AR | MTP | DFlash2 | DFlash2 vs MTP |
| --- | ---: | ---: | ---: | ---: |
| C1 greedy, 400 tokens | 31.9 | 63.11 | 66.55 | +5.4% |
| C1 sampled (default), seeds 100 / 200 / 300 / 400 | | 56.7 / 57.9 / 55.4 / 58.7 | 61.9 / 67.2 / 61.2 / 64.3 | +11.3% (geomean) |
| C4 greedy, 300 tokens (two waves) | | 75.5 / 82.4 | 86.6 / 87.3 | +10.1% |
| C4 sampled, seed 9 (two waves) | | 66.6 / 70.4 | 88.6 / 76.3 | +20.3% |
| C8 greedy, 300 tokens | 81.9 | 90.3 | 102.7 | +13.8% |
| C8 sampled, seed 9 | | 81.7 | 99.9 | +22.2% |
| C1 greedy, 8K shared context | | 62.85 | 65.24 | +3.8% |
| C1 greedy, 30K shared context | | 62.21 | 62.47 | +0.4% |
| C4 greedy, 30K (aggregate / per-request geomean) | | 83.1 / 24.3 | 86.0 / 28.0 | +3.5% / +15.2% |
| 4 interleaved 3-turn chats, turn 1 / 2 / 3 | | 58.5 / 52.4 / 55.4 | 60.7 / 54.2 / 53.2 | +3.7% / +3.5% / −4.0% |
| Copy prompts after 3K tokens of code (copy / code / edit, thinking on) | | 78.8 / 65.3 / 69.8 | 76.5 / 67.4 / 72.7 | +1.4% |
| Verbatim copies, thinking off (raw / renamed), 800 tokens | | 194.5 / 164.4 | 186.6 / 156.9 | −4.3% |

A verbatim copy of text more than 2,048 tokens back starts with a few
cycles the drafter cannot predict (it sees the last 2,048 positions) until
the prompt lookup's 12-token match takes over; MTP's head predicts them.
Once a request's copies mostly fail, a new copy source must match 24
tokens before it replaces the drafter's proposal (thinking-heavy copy
prompts +5.5%). Sampled outputs differ between modes (the same distribution, different
draws), so sampled cells compare different texts of the same prompts; a
single seed moves by up to ±7%.

A C1 greedy cycle spends 93% of its time in verification (37.0 / 41.7 /
45.9 / 50.0 / 53.5 / 58.3 / 63.0 ms for 2..8 rows), 2.2 ms proposing seven
tokens (drafter layers 1.4 ms, the draft-vocabulary Q2_K shortlist 0.4 ms,
the rest small kernels), 0.24 ms injecting the kept rows and about 0.2 ms in
host gaps; MTP pays about 4.8 ms per proposal. At 30K tokens verification
costs only about 1 ms more. Eight sessions share a 5.6 ms draft pass (3.3%
of their cycle), and a verification of n sessions costs 31.6 (1) .. 95.5
(8) ms plus about 4.2 ms per further row. Read at full DRAM bandwidth the
drafter's 377 MB per cycle would take 1.6 ms: at most 2% is left in the
drafter. Where MTP leads (follow-up turns that rework earlier answers), its
full-context head accepts more of its drafts (for example 69% against 51%
in the third turn of the JSON chat).

### Round 4 (December 1, 2026)

Same harness, prompts and settings, against the build of the table above
(`41683779`). Block verification decides each sampled block jointly (+1.6
points of kept drafts); batched decode passes chain their recurrent state
instead of storing it (and its first-row snapshot) every pass; ungated
batched projections take one matrix launch per 32 rows. Greedy outputs are
byte-identical in every greedy cell.

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| C1 greedy | 66.54 | 66.60 | flat |
| C1 sampled, seeds 100 / 200 / 300 / 400 | 62.0 / 67.2 / 61.2 / 64.2 | 64.4 / 65.4 / 63.7 / 68.6 | +3.0% (geomean) |
| C2 greedy (sum of four waves) | 298.3 | 305.8 | +2.5% |
| C2 sampled, seed 9 (sum of four waves) | 295.1 | 291.4 | −1.2% |
| C4 sampled, seed 9 (two waves) | 85.1 / 76.3 | 93.2 / 87.5 | +11.9% |
| C8 greedy | 103.3 | 107.4 | +4.0% |
| MTP C8 greedy | 89.8 | 95.9 | +6.7% |

The sampled concurrent cells compare different draws of the same prompts. At
C8 a pass of 23.8 rows takes 147 ms: routed experts 95 ms (at the
distinct-expert byte floor), dense projections and head 40 ms (about twice
their byte floor at 24 rows; at 1-8 rows the vector kernels are at it),
recurrent layers 8.6 ms and attention 3.4 ms.

Width-policy replays of full-width traces (every draft verified) put the
calibrated policy within 1% of the best fixed gate and 16% below a perfect
predictor; faster-forgetting calibrations, per-position calibration and cost
scaling were all within ±0.5%. Proposal temperatures 0.5x and 0.7x the
request's lowered sampled acceptance from 62% to 53-57%; 1.25x and 1.5x
did not raise it. Restoring the cached drafter window gained
3–4% on interleaved chats' later turns and nothing measurable on single
deep prompts. Capturing the drafter's proposal as a HIP graph did not change
C1 speed (65.57 against 65.55): the GPU is not launch bound there.

## Short repeated cycles (December 3, 2026)

Raw `/v1/completions`, greedy, `ignore_eos`, 256 tokens: `buffer = [` +
`"0, "` × 300 continues with `0, 0, ...` and `seq = [` + `"1, 2, "` × 200
with `1, 2, ...`. The newest, longest match of a short cycle is one period
back, and copies stopped at the end of the committed history: one period a
cycle, too short for the copy-first gate (3 tokens) or a wide copy. A greedy
copy now continues past the history from the chain and its own proposals
(the repetition's period); sampled copies stay within the prompt. Decode
tok/s (second run, cached prompt), main → change:

| Prompt | MTP cycles | MTP | DFlash2 cycles | DFlash2 |
| --- | --- | --- | --- | --- |
| `0, ` cycle | 83 → 10 | 66.8 → 208.2 | 32 → 10 | 122.3 → 208.9 |
| `1, 2, ` cycle | 43 → 10 | 103.8 → 205.6 | 42 → 10 | 105.0 → 206.2 |

With MTP and 8 sessions (`--context 16384`), 512 tokens per user of the two
cycles and `'abab...`, aggregate tok/s went from 66.2 / 91.7 / 136.3 to
220.8 / 211.2 / 247.9 at C1 / C4 / C8. Outputs are identical in every cell.
Code continuation, a 584-space prompt, a dash line, a counted colour list
and three chat prompts (code, verbatim copy, table) keep the same cycles,
outputs and timings in both modes; `tests/functional/prompt_lookup.py`
passes with MTP and DFlash2.

## Loading time

C1, context capacity 262144, MTP. Cold target/sidecar files to HTTP readiness.

<!-- bench:loading -->
| Flash-Next Q4<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 16.42 | 117.83 | +617.6% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 133121, AR. Peak memory reported by HIP.

<!-- bench:memory -->
| Flash-Next Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 88.78 | 84.84 | -4.4% |
| 16K prefix, pp4096 + tg128 | 90.53 | 85.31 | -5.8% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Long-prompt prefill (October 27, 2026)

v3 recipe + shared-Q8_0 MTP. Baseline: fn-c8 `9e23078a` built with the
candidate's toolchain; candidate: the two host-side prefill changes
([experiments](EXPERIMENTS.md#long-prompt-prefill-october-27-2026)). Greedy
256-token replies to 8,779/21,022/34,812-token prompts through `gufo serve`
at production flags are byte-identical in AR and MTP; all 25
`qwen38_flash_next` ctests pass.

| `gufo bench` MTP prefill (tok/s), r=1 | Baseline (two rounds) | Candidate (two rounds) |
| --- | ---: | ---: |
| pp2048 | 1,683.7 / 1,692.1 | 1,675.3 / 1,613.9 |
| pp4096 | 1,701.7 / 1,699.9 | 1,757.4 / 1,637.1 |
| pp8192 | 1,743.4 / 1,688.5 | 1,754.7 / 1,675.6 |
| pp16384 | 1,722.2 / 1,697.3 | 1,743.3 / 1,664.2 |
| pp32768 | 1,699.2 / 1,683.1 | 1,724.5 / 1,716.3 |
| pp65536 | 1,660.0 / 1,660.1 | 1,699.1 / 1,693.4 |
| pp131072 (one round) | 1,612.2 | 1,658.8 |

Round order baseline, candidate, candidate, baseline. Below 16K the
second candidate round fell 4–5% across every size, inside this
machine's run-to-run spread; traces of 2,048- and 4,096-row passes show
the same 4–5 ms of idle in both builds. A focused pp16384 alternation
(r=2, two rounds) measured 1,706.6/1,704.6 → 1,733.6/1,733.2.

HTTP, cold prompts through `gufo serve` (production flags), first and
second request:

| Measure | Baseline | Candidate |
| --- | ---: | ---: |
| TTFT, 57,240-token prompt | 34.37 / 36.29 s | 33.95 / 35.86 s |
| `fnab` pp8192 (7,316 tokens), median of 3, two rounds | 1,619.8 / 1,611.4 | 1,724.5 / 1,633.5 |
| `fnab` pp32768 (26,538 tokens), median of 3, two rounds | 1,591.8 / 1,591.7 | 1,609.9 / 1,614.2 |
| Lowest host MemAvailable during the TTFT runs | 30 GiB | 30 GiB |

`fnab` decode, baseline → candidate, two rounds (base, cand, cand, base):
prose 512 60.0/62.7 → 62.5/60.8, code at 0 84.7/82.1 → 80.1/81.0, code at
0.7 83.7/81.3 → 83.2/81.1 tok/s; C1/C4/C8 MTP sum of rates
59.5/96.7/191.8 and 59.9/99.4/190.5 → 57.5/97.9/192.0 and
61.0/101.4/188.0. Decode and verification never reach the changed waits
(they apply from 2,048 rows); the code-at-0 difference is inside its
per-run range (79.4–87.1 across the four runs).

## Single-user decode (October 27, 2026)

v3 recipe + shared-Q8_0 MTP, greedy, thinking off. Baseline fn-c8
`bcac0128`, candidate the single-user decode changes on top of it
([experiments](EXPERIMENTS.md#single-user-decode-october-27-2026)). The
HTTP rows use `gufo serve` with one session and 65,536 context: five fixed
prompts of 384 tokens (mean of the five decode rates) and one 32,879-token
prompt; outputs are byte-identical between the arms.

| Measure (tok/s) | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| CLI AR tg256 after pp512, two runs | 39.03 / 39.64 | 41.20 / 41.13 | +4.6% |
| CLI MTP tg256 after pp512, two runs | 71.74 / 71.74 | 72.21 / 72.83 | +1.1% |
| HTTP C1 AR, five prompts | 38.82 | 40.83 | +5.2% |
| HTTP C1 MTP, five prompts | 69.53 | 70.77 | +1.8% |
| HTTP C1 AR after 32.9K, 256 tokens, alternating | 35.17 / 34.79 | 39.15 / 39.36 | +12% |
| HTTP C1 MTP after 32.9K | 52.13 | 53.49 | +2.6% |

`fnab` (4 × 40,960, one round each), baseline → candidate: pp8192
1,620 → 1,600 and pp32768 1,627 → 1,595 (prefill code unchanged);
MTP decode 512 (prose) 60.9 → 62.9; code at 0 / 0.7 79.4 / 82.7 →
81.2 / 80.1; C1 / C4 / C8 MTP (sum of rates) 62.6 / 100.9 / 195.0 →
61.6 / 101.4 / 191.3; C4 / C8 wall aggregate 95.2 / 92.9 → 92.3 / 91.3.
The eight-way 28-question slice at production flags takes 333.3 s
(fn-c8 333.9 s) with all 28 answers identical.

## Eight-way suite replay (October 27, 2026)

The swapctl IQ suite (149 questions, `core` tier) replayed greedy by eight
workers at the production flags: v3 recipe + shared-Q8_0 MTP, 8 × 262,144,
`--kv-cache-bytes 21474836480`, `--reasoning-budget-fraction 0.7`,
`--cache-ram-bytes 4294967296`. Baseline `c9b4fc82` (fn-kvmem + upstream
0.25.0); candidate `fn-c8` on the same base. Prefill is the sum of each
request's prompt tokens over its prefill rate; decode is the rest of the wall.

| Measure | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| Wall (s) | 1,716.7 | 1,546.9 | −9.9% |
| Generated tokens | 147,180 | 147,686 | |
| Aggregate (tok/s) | 85.7 | 95.5 | +11.4% |
| Prefill (s, 428,563 prompt tokens) | 274.8 | 274.6 | 0% |
| Wall minus prefill (s) | 1,441.9 | 1,272.3 | −11.8% |
| 28-question slice wall (s) / aggregate (tok/s) | 366.1 / 77.6 | 333.9 / 85.1 | −8.8% / +9.7% |

`fnab` (4 × 40,960, one round each), tok/s:

| Measure | Baseline | Candidate |
| --- | ---: | ---: |
| pp8192 / pp32768 | 1,623 / 1,603 | 1,612 / 1,602 |
| MTP decode 512 (prose) | 60.2 | 58.9 |
| MTP code at 0 / 0.7 | 78.7 / 75.8 | 80.0 / 83.3 |
| C1 / C4 / C8 MTP (sum of rates) | 58.6 / 84.3 / 181.0 | 58.9 / 101.3 / 193.7 |
| C4 / C8 wall aggregate | 80.2 / 87.1 | 95.7 / 90.9 |

## K/V memory (October 25, 2026)

v3 recipe + shared-Q8_0 MTP, `serve` with `--cache-ram-bytes 4294967296`.
GPU memory from the loader's `gpu_device_used_mib` at readiness; host
`MemAvailable` from the Proxmox host (the serving floor is 12 GiB).

| K/V | Sessions × context | GPU used at ready (MiB) | Host available at ready (GiB) |
| --- | --- | ---: | ---: |
| F16, preallocated (`366b9c09`) | 8 × 40,960 | 91,199 | 23 |
| 8-bit, preallocated | 8 × 40,960 | 87,871 | 28 |
| 8-bit, growing | 8 × 40,960 | 82,463 | 34 |
| 8-bit, growing | 8 × 262,144 | 82,463 | 34 |
| 8-bit, growing, uncensored GGUF | 8 × 262,144 | 87,702 | 32 |
| F16, preallocated | 1 × 262,144 | 86,861 | — |
| 8-bit, preallocated | 2 × 262,144 | 88,283 | 22 |

With growing rows, eight concurrent 166K-token needle requests on
8 × 262,144 (1.33M tokens held) answered 8/8 with host `MemAvailable` at
least 14 GiB: about 15.6 KiB per held token including chunk rounding (8-bit
K and V, pooled keys and draft rows; F16 needs about 27 KiB). The uncensored
GGUF leaves about 20 GiB above the floor at readiness, room for about
1.3M held tokens across its sessions; `--kv-cache-bytes` should cap it there.
The F16 build at 2 × 262,144 did not reach readiness.

Speed, alternating rounds (F16 `366b9c09`; 8-bit preallocated; 8-bit
growing with the stream drain later removed), `fnab` at 4 × 40,960 and C1 at
depth on 2 × 163,840, tok/s:

| Measure | F16 | 8-bit preallocated | 8-bit growing |
| --- | ---: | ---: | ---: |
| pp8192 | 1,651 / 1,633 | 1,612 / 1,685 | 1,622 / 1,625 |
| pp32768 | 1,622 / 1,604 | 1,597 / 1,593 | 1,597 / 1,596 |
| MTP decode 512 (prose) | 58.9 / 56.8 | 58.1 / 58.9 | 59.1 / 60.3 |
| MTP code at 0 / 0.7 | 78.2, 76.3 / 78.0, 78.3 | 77.8, 80.0 / 77.3, 77.8 | 78.7, 77.5 / 78.7, 77.9 |
| C1 / C4 / C8 MTP (sum of rates) | 60.3, 87.6, 177.3 / 58.6, 93.0, 180.0 | 52.4, 88.7, 176.7 / 58.1, 88.3, 177.0 | 53.7, 88.2, 165.7 / 58.2, 88.3, 180.8 |
| AR prefill 25.7K / 102.6K | 1,727, 1,639 / 1,694, 1,645 | 1,685, 1,644 / 1,679, 1,679 | 1,678, 1,601 / 1,675, 1,632 |
| AR decode after 25.7K / 102.6K | 37.75, 36.88 / 37.80, 36.85 | 37.83, 36.82 / 37.75, 37.08 | 37.62, 36.73 / 37.17, 37.29 |
| 8-way replay, longctx + exec (40 requests) | 73.4 / 73.0 aggregate | 76.7 / 76.6 | 76.5 / 76.6 |

Decode is unchanged. Prefill is within about 1.5% (32K) and noisy at 128K;
in kernel traces the prefill kernels sum to −0.6% (25.7K) and +0.3% (102.6K)
against F16, the only systematic cost being sparse WMMA attention (+3.6% /
+2.6% per call). The replay aggregates differ partly by output mix (KV8
answers held more tokens); per-request decode rates are equal.

## Cache cost calibration (November 12, 2026)

Diagnostic least-squares fits of the retained single-user pp2048 depth sweeps
above, using `tools/cache/fit_cost.py`. These reuse the dated measurements;
they are not a new speed qualification. For interval `[a,b)`, seconds are
`d*(b-a) + e*(b-a)*(b+a)/200000`. Policy thresholds remain unchanged.

| Sweep | d (s/token) | e (s/token) | Maximum fit error |
| --- | ---: | ---: | ---: |
| [single-ar](artifacts/cache-cost-single-ar.csv) | 0.000573457239 | 0.000058015348 | 3.39% |
| [single-mtp](artifacts/cache-cost-single-mtp.csv) | 0.000591766466 | 0.000067029640 | 2.79% |

Restore estimates use the [measured 96 GB/s RAM control](../../design/cache-redesign/RFC.md#measured-constants)
and the [3.3 GB/s disk observation](../../cache.md). Both are approximate hardware
controls. Other quantizations, cold files and concurrent work can differ; inspect
the `cost_estimate` event beside actual request timings before using the estimates.
