# A3 RL experiments: direct source execution

From the repository root:

```bash
bash rl/examples/gsm8k/scripts/run_a3.sh all 2
```

This runs the nine experiments sequentially, two updates each, and stops on a
failure. Use `all 50` for full runs, or `dense_full_g4 2` for a single experiment.
Default data: `/mnt/share/zjy1/datasets/gsm8k/prepared-6400-500`.
See the [experiment matrix and metric definitions](examples/gsm8k/README.md).

## Source layout

```text
rl/
  hyper_rl/          unchanged official Hyper-RL Python source
  a3_experiments/    A3 integration and numerical recording source
  examples/gsm8k/   nine configurations and launch scripts
  sitecustomize.py  source-mode plugin bootstrap for worker processes
wheels/             official pinned HyperParallel wheel and preserved A3 wheels
docker/             preserved A3 images and build recipes
```

The launcher runs `python -m a3_experiments.run` with `rl/` on `PYTHONPATH`.
It does not build or install Hyper-RL or the experiment adapter. The `hyper_rl`
directory retains the import name used throughout the official source; it is
not an installed distribution. Renaming it would require editing official code.

Only wheel dependencies are installed into each run's private `runtime-site`.
The launcher enables `ascend,hyper_rl,a3_experiments` together: vLLM applies its
plugin allowlist to platform plugins as well as general hooks. Before loading
weights, fresh processes verify NPU platform selection and the real `serve --help`
parser. Failures are saved in `vllm-preflight.log` in the run directory.
HyperParallel library source and its root build entry points have been removed;
imports must resolve to the selected wheel. Source and checkpoint mounts remain read-only.

vLLM normally discovers worker hooks through installed package entry points.
With `A3_SOURCE_RUNTIME=1`, the source bootstrap exposes the same two entry points
in memory, without creating a wheel or distribution metadata. The normal vLLM
plugin lifecycle still decides when to load them; platform plugins are preserved.

`vendor/hyper-rl/UPSTREAM_LOCK.json` verifies the unchanged official source now
under `rl/hyper_rl/` and the pinned wheel now under `wheels/`. Remaining vendor
files are provenance/reference files and are never built by the launcher.
The former embedded runtime is archived under `a3_support/legacy_embedded_rl`;
it is outside the active runtime. Original A3 deployment assets remain preserved.

## Acceptance scope

A3 full-model acceptance still requires execution on the target server. Configuration
and isolated A2 checks do not establish a completed A3 50-step run. Every method
retains independent same-version Actor/sampler probabilities and the core paper
metrics documented in the GSM8K example.
