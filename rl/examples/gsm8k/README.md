# Nine GSM8K experiments on one A3 node

This is the active RL example catalog. All nine recipes use 16 **logical NPUs**,
50 synchronous GRPO steps, complete checkpoints, BF16, and the same 6400/500
GSM8K split. A3 device acceptance has **not** been performed. Do not interpret
configuration checks or A2 tests as a completed A3 experiment.

Use exactly the same `train.parquet` (6400 questions from the GSM8K training split)
and `test.parquet` (500 fixed questions from the GSM8K test split) for every recipe.
Do not resample the test subset between methods. Preflight checks both row counts
and records file hashes. Evaluation runs before training, every 10 steps and at the
end, using all 500 test questions each time.

`scripts/run_a3.sh` prepares missing data automatically with CPU-only Docker:
it first uses `GSM8K_SOURCE_DATA` (full RL-format 7473/1319 files), or the existing
`$GSM8K_SHARE_ROOT/datasets/gsm8k/prepared` directory. If neither is available,
it downloads the `main` configuration from `openai/gsm8k` on Hugging Face and
converts question/answer columns for the unchanged upstream loader. Both paths
use upstream's `random.Random(42).sample` separately per split and retain draw order.
Downloaded source revision, source indices and file hashes go into `manifest.json`.
Existing complete splits are reused. Partial/nonempty destinations are rejected.
Raw-data conversion need not reproduce the historical RL-format parquet byte hash;
use the original full RL-format inputs when reproducing that specific artifact.

To prepare data before occupying any training devices:

```bash
bash rl/examples/gsm8k/scripts/prepare_data.sh
```

Set `GSM8K_SOURCE_DATA` for offline preparation, or `HF_ENDPOINT` for an accessible
Hugging Face endpoint. Data acquisition needs pandas/pyarrow and, for downloads,
huggingface_hub in the selected runtime image. No NPU initialization is required.

## Matrix

| ID | Full model | Method | Training G | Rollout G |
| --- | --- | --- | --- | --- |
| dense_grpo | Qwen3-4B | Original numerical path | none | none |
| dense_batch | Qwen3-4B | Native model + Level 3 on both sides | none | none |
| dense_full_g4 | Qwen3-4B | Complete unified execution | 4 | 4 |
| moe_grpo | Qwen3-30B-A3B | Original numerical path, R3 off | none | none |
| moe_batch | Qwen3-30B-A3B | Native model + Level 3 on both sides, R3 off | none | none |
| moe_full_g4 | Qwen3-30B-A3B | Complete unified execution | 4 | 4 |
| moe_nonshared_g4_g2 | Qwen3-30B-A3B | Explicit inference arithmetic perturbation | 4 | 2 |
| moe_full_g8 | Qwen3-30B-A3B | Complete unified execution | 8 | 8 |
| moe_full_g16 | Qwen3-30B-A3B | Complete unified execution | 16 | 16 |

Dense training: TP4/FSDP4/EP1/CP1/SP=true; rollout: TP2/DP8/EP1/PCP1/SP=false.
MoE training: TP4/FSDP4/EP8/EDP2/CP1/SP=true; rollout: TP2/DP8/EP16/PCP1/SP=false.
PP and DCP are 1. EP is a grouping of existing ranks, not another device multiplier.
FSDP4 x 32 questions/rank x 8 responses = 128 questions and 1024 responses per step.
All methods use the Actor-recomputed old-policy anchor while independently retaining
the sampler probabilities. This follows the official recipe; it is not sampler-anchor GRPO.

The full method also changes Attention and MoE execution adapters. Its improvement
over the Batch group must not be attributed to PIK alone. Level 3 installation
is not proof that every grouped GEMM is batch invariant; run numerical acceptance.

## Immutable upstream and A3 support

`rl/hyper_rl` contains byte-identical official Hyper-RL source, executed directly.
`vendor/hyper-rl/UPSTREAM_LOCK.json` fixes its identity and the supplied HyperParallel
wheel now under `wheels/`. No official runtime file is edited. Fork-owned process
hooks live in `rl/a3_experiments`. Neither RL source tree is built or pip-installed.
The wheel is `1.2.0.dev20261128+gcb2dabb5`, SHA256
`ca9975fb970fc664c6dc6c9e3e72234857530aa90c20046890616e5aac559b60`.
The upstream artifact manifest describes it as a build from the pinned upstream
commit, not an official published release.

Existing A3 wheels under `wheels/` are unchanged. Original A3 single-node and cluster
scripts/configurations are preserved, with hashes, under `a3_support/legacy_gsm8k`.
They are historical support references, not additional active experiment entries.
The new host launcher retains the A3 image, shared-root defaults, driver mounts,
port separation, thread budgeting and resource sampling conventions.

The official RL gate only accepts SP with PIK. For the two native controls, an
explicit adapter validates the restricted TP4/CP1/PP1/dense-logprob configuration,
then uses HP's ordinary SP layout implementation without installing PIK. It also
provides Actor sequence padding and global RoPE positions for both roles.
It preserves the global padding/causal mask across the embedding SP boundary,
using the original NPU Attention kernel. No PIK is inserted into the controls.
This integration requires the supplied A2/real-device acceptance checks; it is
not established merely by changing a validation flag.

Isolated A2 checks passed for all nine resolved configurations and for tiny-model
TP4/SP forward plus production Actor optimizer updates: Dense original/full-G4,
and MoE original/Batch/full-G4. Separate two-device PIK tests passed byte comparisons
between TP1 and TP2 for G4/G8/G16 and checked the actual G2 perturbation hook against
an independent G2 reference. CPU tests cover source identities, control variables,
probability recording, version rejection and the installed inference worker hook.
These checks do not include a complete rollout-training loop or either complete
model's 50-step run. Full-model memory capacity, TP4/TP2 acceptance and A3 behavior
remain to be established on the target server.

For the nonshared-G experiment, the normal G4 shared payload/structure audit runs
first. Before graph capture, the inference PIK contexts are explicitly prepared
again with G2. Worker JSON reports mark this as an intentional numerical contract
perturbation. The upstream G4 fingerprint does not certify the ablated arithmetic.
The G2 two-leaf inference shortcut is disabled in this ablation so the generic
leaf-BMM/fixed-tree implementation is retained.

## Launch from an A3 host

From the repository root, run all nine recipes for two steps with one command:

```bash
bash rl/examples/gsm8k/scripts/run_a3.sh all 2
```

The default data directory is `/mnt/share/zjy1/datasets/gsm8k/prepared-6400-500`.
Runs are sequential and stop on the first failure. `all` defaults to two steps;
use `all 50` for the complete experiment set, or append `--dry-run` to preview.

Use Python 3.12 in a prepared ARM64 Ascend image with vLLM/vLLM-Ascend 0.30.0.
The default image is `hyper-rl:consistency-v0.30.0-cann9.2.1-a3-runtime-arm64`.
Override `GSM8K_IMAGE` if the same verified runtime has a different local tag.

```bash
export GSM8K_SHARE_ROOT=/mnt/share/zjy1
export GSM8K_DATA=$GSM8K_SHARE_ROOT/datasets/gsm8k/prepared-6400-500
export GSM8K_RESULTS=$GSM8K_SHARE_ROOT/rl-nine-experiments
runner=rl/examples/gsm8k/scripts/run_a3.sh
bash "$runner" dense_grpo 50 --dry-run
bash "$runner" dense_grpo 50
bash "$runner" dense_batch 50
bash "$runner" dense_full_g4 50
bash "$runner" moe_grpo 50
bash "$runner" moe_batch 50
bash "$runner" moe_full_g4 50
bash "$runner" moe_nonshared_g4_g2 50
bash "$runner" moe_full_g8 50
bash "$runner" moe_full_g16 50
```

Run sequentially. Each model is resolved under `$GSM8K_SHARE_ROOT/models`, or set
`GSM8K_MODEL` explicitly. Each invocation owns a fresh result directory. Start with
2-step smoke checks. The full methods fail before updating if global same-version
sampled-token log-probabilities differ; the nonshared-G ablation records differences.

The container launcher installs only wheel dependencies into a private `runtime-site`.
It runs Hyper-RL and the adapter from `rl/` through `PYTHONPATH`, and records import
origins. It never builds/installs either RL source tree or installs this checkout's
HyperParallel. Source and model mounts are read-only. See [source execution](../../README.md).

## Performance and evidence

The paper's core comparisons are recorded for every one of the nine recipes:

| Claim | Core data | File |
| --- | --- | --- |
| Same-version numerical agreement | Actor/sampler mean logprob, absolute difference mean/max/nonzero fraction, sampled-logprob byte mismatches, K3, ratio quantiles/histogram | `numerics-global.jsonl` |
| Learning behavior | Reward and fixed-test accuracy by step | `metrics.jsonl` |
| End-to-end training cost | `timing_s/step`, `rollout/tokens_per_second`, generated token count and response length | `metrics.jsonl` |

The raw sampled-token logprob pairs and action masks are retained for checking
these summaries. `logprob_diff_mean` is the mean **absolute** difference;
`logprob_diff_signed_mean` is the signed Actor-minus-sampler mean. Global statistics
weight effective action tokens and do not average DP quantiles or count TP replicas.
K3 here compares same-version implementations, separately from optimizer new/old KL.

Upstream step time covers rollout through weight publication, including the evidence
observer. It excludes evaluation, checkpoint saving and initial compilation. Report
generated-token workloads alongside latency because response lengths may differ.
Upstream device-memory peaks describe the logging training process; `resources.log`
is device sampling. Neither is a measured peak across every inference worker.

Use `--fixed-workload` for six fixed-weight rollout repeats (two warmups), repeated
GSM8K prompts, prefix caching disabled and exactly the configured output length.
This measures rollout cost, not RL step cost. The regular 50-step run measures the
instrumented full step including evidence I/O. Do not silently subtract observer time.

Use `--profile` in a separate run of at least six steps to capture training-process
CPU/NPU traces for three active steps after warmup. A two-step run does not reach
the active window. Exclude profiler runs from primary latency comparisons. These
traces can support training Attention/GEMM/PIK/communication analysis; they do not
capture the independent inference-worker processes. A complete rollout operator
breakdown requires separate worker profiling. These optional breakdowns are not
produced by the regular training runs.

Outputs include:

- `resolved_config.json`, `environment.json`, `imports.json`: actual settings and origins.
- `metrics.jsonl`: original upstream reward, validation, gradients, timing and throughput metrics.
- `raw/rank*/step*.pt`: independent log-probability pairs, token sequences, masks, trajectory IDs and versions.
- `numerics-rank*.jsonl`: per-DP-shard FP64 K3, ratio distribution, log-probability and byte differences.
- `ablation-worker-*.json`: actual perturbed G for the nonshared-G experiment.
- `resources.log`: host and NPU memory samples; `profiler/`: optional traces.
- `completed.json` and final checkpoint for a successfully completed training run.

Raw files are emitted once per TP group. Per-rank ratio quantiles must not be
averaged: use `python -m a3_experiments.aggregate RESULT_DIR` for token-weighted
global statistics. The byte observer compares sampled-token log-probability storage,
not full-vocabulary logits. Full-logit/pre-fill/decode byte validation remains a
separate numerical acceptance task; a zero K3 alone does not prove it.
