"""Model training cost analysis for Part 2.

You will implement three functions:

  - `model_training_cost_analysis_llama(config_path)`
  - `model_training_cost_analysis_deepseek(config_path)`
  - `get_optimal_N_D_from_cost(cost_budget)`

Run from the command line:

  python model_training_cost_analysis.py --model_config llama3_8b_config.json
  python model_training_cost_analysis.py --model_config deepseek_v3_config.json
  python model_training_cost_analysis.py --training_budget 5000000
"""
import argparse
import json
import math


BYTES_BF16 = 2


def _load_config(model_config_path):
    with open(model_config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def model_training_cost_analysis_llama(model_config_path):
    """Analyze training cost of a dense Llama-style model.

    Returns:
        total_params:   total trainable parameter count (int)
        flops_layer_TF: forward FLOPs of a single transformer layer (TFLOPs)
        peak_memory_GB: peak forward memory of a single transformer layer (GB)

    See the Part 2.1 writeup for the sequence-length / batch convention.
    """
    # TODO: implement.
    cfg = _load_config(model_config_path)
    hidden = cfg["hidden_size"]
    intermediate = cfg["intermediate_size"]
    layers = cfg["num_hidden_layers"]
    vocab = cfg["vocab_size"]
    seq = cfg["max_position_embeddings"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads", heads)
    head_dim = hidden // heads
    kv_dim = kv_heads * head_dim

    embed_params = vocab * hidden
    lm_head_params = 0 if cfg.get("tie_word_embeddings", False) else vocab * hidden
    attn_params = hidden * hidden + 2 * hidden * kv_dim + hidden * hidden
    mlp_params = 3 * hidden * intermediate
    norm_params = 2 * hidden
    per_layer_params = attn_params + mlp_params + norm_params
    total_params = embed_params + lm_head_params + layers * per_layer_params + hidden

    projection_flops = 2 * seq * (2 * hidden * hidden + 2 * hidden * kv_dim)
    attention_flops = 4 * heads * seq * seq * head_dim
    mlp_flops = 2 * seq * (3 * hidden * intermediate)
    flops_layer_TF = (projection_flops + attention_flops + mlp_flops) / 1e12

    layer_param_bytes = per_layer_params * BYTES_BF16
    qkv_bytes = seq * (hidden + 2 * kv_dim) * BYTES_BF16
    attn_matrix_bytes = 2 * heads * seq * seq * BYTES_BF16
    mlp_activation_bytes = 2 * seq * intermediate * BYTES_BF16
    residual_bytes = 2 * seq * hidden * BYTES_BF16
    peak_memory_GB = (
        layer_param_bytes
        + qkv_bytes
        + attn_matrix_bytes
        + mlp_activation_bytes
        + residual_bytes
    ) / 1e9

    return int(total_params), flops_layer_TF, peak_memory_GB


def model_training_cost_analysis_deepseek(model_config_path):
    """Analyze training cost of a DeepSeek-V3-style MoE model.

    Same return signature as the Llama version. See the Part 2.3 writeup
    for the MLA attention and the dense-vs-MoE layer breakdown.
    """
    # TODO: implement.
    cfg = _load_config(model_config_path)
    hidden = cfg["hidden_size"]
    layers = cfg["num_hidden_layers"]
    vocab = cfg["vocab_size"]
    seq = cfg["max_position_embeddings"]
    heads = cfg["num_attention_heads"]
    q_rank = cfg["q_lora_rank"]
    kv_rank = cfg["kv_lora_rank"]
    qk_nope = cfg["qk_nope_head_dim"]
    qk_rope = cfg["qk_rope_head_dim"]
    v_head = cfg["v_head_dim"]
    q_head_dim = qk_nope + qk_rope
    dense_intermediate = cfg["intermediate_size"]
    moe_intermediate = cfg["moe_intermediate_size"]
    dense_layers = cfg["first_k_dense_replace"]
    moe_layers = layers - dense_layers
    routed_experts = cfg["n_routed_experts"]
    shared_experts = cfg["n_shared_experts"]
    active_experts = cfg["num_experts_per_tok"]

    embed_params = vocab * hidden
    lm_head_params = 0 if cfg.get("tie_word_embeddings", False) else vocab * hidden

    q_a = hidden * q_rank
    q_a_norm = q_rank
    q_b = q_rank * heads * q_head_dim
    kv_a = hidden * (kv_rank + qk_rope)
    kv_a_norm = kv_rank
    kv_b = kv_rank * heads * (qk_nope + v_head)
    o_proj = heads * v_head * hidden
    attn_params = q_a + q_a_norm + q_b + kv_a + kv_a_norm + kv_b + o_proj

    dense_mlp_params = 3 * hidden * dense_intermediate
    one_expert_params = 3 * hidden * moe_intermediate
    moe_gate_params = hidden * routed_experts
    moe_mlp_params = (
        routed_experts * one_expert_params
        + shared_experts * one_expert_params
        + moe_gate_params
    )
    norm_params = 2 * hidden
    total_params = (
        embed_params
        + lm_head_params
        + dense_layers * (attn_params + dense_mlp_params + norm_params)
        + moe_layers * (attn_params + moe_mlp_params + norm_params)
        + hidden
    )

    q_flops = 2 * seq * (hidden * q_rank + q_rank * heads * q_head_dim)
    kv_flops = 2 * seq * (
        hidden * (kv_rank + qk_rope) + kv_rank * heads * (qk_nope + v_head)
    )
    o_flops = 2 * seq * heads * v_head * hidden
    attention_flops = 2 * heads * seq * seq * q_head_dim + 2 * heads * seq * seq * v_head
    dense_mlp_flops = 2 * seq * (3 * hidden * dense_intermediate)
    moe_mlp_flops = 2 * seq * (
        (active_experts + shared_experts) * one_expert_params
        + hidden * routed_experts
    )
    dense_layer_flops = q_flops + kv_flops + o_flops + attention_flops + dense_mlp_flops
    moe_layer_flops = q_flops + kv_flops + o_flops + attention_flops + moe_mlp_flops
    flops_layer_TF = (
        dense_layers * dense_layer_flops + moe_layers * moe_layer_flops
    ) / layers / 1e12

    qkv_bytes = seq * heads * (q_head_dim + qk_rope + v_head) * BYTES_BF16
    attn_matrix_bytes = 2 * heads * seq * seq * BYTES_BF16
    active_mlp_bytes = seq * (active_experts + shared_experts) * moe_intermediate * BYTES_BF16
    residual_bytes = 2 * seq * hidden * BYTES_BF16
    avg_layer_params = (
        dense_layers * (attn_params + dense_mlp_params + norm_params)
        + moe_layers * (attn_params + moe_mlp_params + norm_params)
    ) / layers
    peak_memory_GB = (
        avg_layer_params * BYTES_BF16
        + qkv_bytes
        + attn_matrix_bytes
        + active_mlp_bytes
        + residual_bytes
    ) / 1e9

    return int(total_params), flops_layer_TF, peak_memory_GB


def get_optimal_N_D_from_cost(cost_budget):
    """Pick the GPU and (N, D) that minimize loss under a $ training budget.

    cost_budget: a monetary training budget (in dollars)
    Returns:
        N: optimal model parameter count (absolute number)
        D: optimal training token count (absolute number)
        training_budget_flops: effective total training FLOPs
        best_gpu: name of the selected GPU, one of {'H100', 'H200', 'B200'}

    See the Part 2.2 writeup for the scaling law, the GPU price / TFLOPs
    table, and the MFU assumption.
    """
    # TODO: implement.
    gpu_options = {
        "H100": {"price_per_hour": 3.0, "peak_tflops": 989.0},
        "H200": {"price_per_hour": 4.0, "peak_tflops": 989.0},
        "B200": {"price_per_hour": 6.0, "peak_tflops": 2250.0},
    }
    mfu = 0.40

    best_gpu = None
    training_budget_flops = -1.0
    for gpu, spec in gpu_options.items():
        hours = cost_budget / spec["price_per_hour"]
        flops = hours * 3600.0 * spec["peak_tflops"] * 1e12 * mfu
        if flops > training_budget_flops:
            training_budget_flops = flops
            best_gpu = gpu

    A, alpha = 406.4, 0.34
    B, beta = 410.7, 0.29
    N = ((alpha * A) / (beta * B) * (training_budget_flops / 6.0) ** beta) ** (
        1.0 / (alpha + beta)
    )
    D = training_budget_flops / (6.0 * N)
    return N, D, training_budget_flops, best_gpu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model training cost analysis")
    parser.add_argument("--model_config", type=str, help="Path to model config")
    parser.add_argument("--training_budget", type=float, default=None,
                        help="Training budget in dollars")
    args = parser.parse_args()

    if args.model_config:
        if "deepseek" in args.model_config:
            num_parameters, num_flops, memory_cost = (
                model_training_cost_analysis_deepseek(args.model_config)
            )
        elif "llama" in args.model_config:
            num_parameters, num_flops, memory_cost = (
                model_training_cost_analysis_llama(args.model_config)
            )
        else:
            print("Unknown model type — name your config llama*.json or deepseek*.json")
            raise SystemExit(1)
        print(f"Number of parameters: {num_parameters}")
        print(f"Number of TFLOPs: {num_flops}")
        print(f"Peak memory cost: {memory_cost} GBs")

    if args.training_budget:
        N, D, training_budget_flops, best_gpu = get_optimal_N_D_from_cost(
            args.training_budget
        )
        print(f"best_gpu: {best_gpu}")
        print(f"training_budget_flops: {training_budget_flops}")
        print(f"Optimal N: {N}")
        print(f"Optimal D: {D}")
