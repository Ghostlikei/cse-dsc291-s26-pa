# Part 3 Report: Speculative Decoding

I implemented greedy single-sequence speculative decoding with
`EleutherAI/pythia-160m-deduped` as the draft model and
`EleutherAI/pythia-1.4b-deduped` as the target model. Both models use the same
Pythia tokenizer. The benchmark was run on an NVIDIA H100 with bf16 weights.

Benchmark prompt:

> The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy

Each setting used `max_tokens=100`, `num_runs=3`, greedy decoding, and
target-only greedy generation as the baseline.

| Speculative tokens k | Acceptance rate | Speedup | Speculative tok/s | Baseline tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 95.65% | 1.21x | 112.20 | 92.93 |
| 4 | 91.86% | 1.05x | 158.84 | 147.15 |
| 8 | 80.56% | 1.29x | 190.41 | 147.66 |
| 16 | 76.86% | 1.33x | 192.38 | 144.36 |

The draft-target agreement stays above the 75% threshold for all swept values,
but declines as `k` increases because all tokens after the first mismatch in a
draft block must be discarded. Larger `k` still improves throughput in this
prompt because one target verification pass amortizes multiple accepted draft
tokens, and the H100 runs the target model more efficiently on the wider
verification sequence than on many one-token decode steps.

Optimizations applied:

- Both models are loaded in bf16 on CUDA and set to `eval()` mode.
- Greedy decoding (`do_sample=False`) is used for both draft and baseline paths,
  which is required for deterministic argmax verification.
- The draft model uses Hugging Face generation with KV caching enabled.
- The target verifier checks all proposed tokens in one forward pass over the
  concatenated context plus draft tokens.
- The recovery token is taken from the verification logits instead of launching
  an additional target forward pass after a rejection or after accepting the
  full draft block.

I evaluated these optimizations as the final end-to-end decoder rather than as
separate ablations. The measured combined effect is the wall-clock speedup in
the table: 1.05x to 1.33x over target-only decoding across the required sweep.

No bonus tree or n-gram speculative decoder was implemented.
