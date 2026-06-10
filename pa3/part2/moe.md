# Part 2.3 — Why MoE?

DeepSeek-V3 illustrates the main MoE trade-off: the model can store roughly
671B trainable parameters while activating only a small subset for each token.
With 256 routed experts, 8 routed experts per token, and one shared expert, a
token sees far fewer MLP weights than the full parameter count would suggest.
This shifts the model toward high capacity at a lower per-token training and
inference FLOP cost than a dense model with the same total parameter count.

The concrete advantage is specialization under a fixed compute budget. Routed
experts can learn different token or domain patterns, so the model gets much
larger representational capacity without multiplying every token's MLP FLOPs by
the number of experts. Compared with a dense Llama-style model, this can make
serving cheaper at low or moderate load because each request activates only the
top-k experts plus shared experts.

The concrete disadvantage is communication and load balance. Expert parallelism
requires all-to-all token dispatch and all-to-all result return, and that
traffic scales with batch size, hidden size, and `topk`. Hot experts can become
stragglers, so inference may become expensive at high load even when the
activated parameter count is small. Dense models avoid that routing imbalance:
their compute is predictable and easier to shard with tensor/pipeline
parallelism, but they give up the extra inactive capacity that MoE provides.
