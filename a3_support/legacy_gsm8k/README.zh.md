# GSM8K: full Qwen3-30B-A3B

This branch keeps two training deployments, each with native and unified execution.
Both use the complete 48-layer, 128-expert checkpoint. Other runnable examples have been removed.

| Deployment | Training | Rollout | Entry |
| --- | --- | --- | --- |
| One node, 16 NPUs | TP2/FSDP8/EP8/EDP2/CP1, SP off | TP2/DP8/EP16, SP off | [16-NPU launcher](scripts/run_qwen3_moe_16npu.sh) |
| Four nodes, 64 NPUs | TP4/FSDP8/EP8/EDP8/CP2, SP off | Per node: TP2/DP8/EP16, SP off | [Cluster controller](scripts/run_qwen3_moe_cluster.sh) |

These are the existing recipes, not the proposed TP4/SP-on experiment matrix.
Recipe availability does not establish real-device numerical or learning acceptance.

## One node: 50 steps

Run inside a prepared Ascend container with the checkout and RL runtime installed.
Set model/data/result paths visible inside the container. The unified mode requires
the patched V4 wheel and matching runtime dependencies described in [the runtime guide](../../docker/README.md).

```bash
export GSM8K_MODEL=/models/Qwen3-30B-A3B
export GSM8K_DATA=/data/gsm8k-6400-500
export GSM8K_RESULTS=/results/gsm8k
bash hyper_parallel/rl/examples/gsm8k/scripts/run_qwen3_moe_16npu.sh native 50
bash hyper_parallel/rl/examples/gsm8k/scripts/run_qwen3_moe_16npu.sh unified 50
```

The one-node launcher defaults to three smoke-test steps; pass 50 explicitly.
Run native and unified sequentially on the same reserved devices.

## Four nodes: 50 steps

Run from one controller with Docker and noninteractive SSH access to the nodes.
The controller selects four idle nodes and starts one worker container per node.
Review hosts, shared paths and image settings in [the four-node guide](README_64npu.md).

```bash
bash hyper_parallel/rl/examples/gsm8k/scripts/run_qwen3_moe_cluster.sh native 50
bash hyper_parallel/rl/examples/gsm8k/scripts/run_qwen3_moe_cluster.sh consistency 50
```

The cluster entry defaults to consistency mode and 50 steps; consistency is an alias for unified.
Use --dry-run to inspect the plan without contacting hosts.

## Retained files

- Four YAML recipes: native/unified for [16 NPUs](configs/qwen3_30b_a3b_gsm8k_native_16npu.yaml)
  and [64 NPUs](configs/qwen3_30b_a3b_gsm8k_native_64npu.yaml).
- The cluster controller, per-node worker and reporting helper are parts of one launch chain.
- Shared-path setup, [data preparation](scripts/prepare_baseline_data.py), and GSM8K agent/tools remain required.
- Legacy YAML data needed by runtime tests lives under ../../tests/fixtures/recipes;
  it is not a supported launch catalog.

Each run records its effective configuration, training log, environment and resource samples.
The cluster reporting helper also writes metrics and comparison plots.
