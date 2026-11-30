# Preserved A3 deployment support

`legacy_gsm8k` preserves the former single-node 16-NPU and four-node 64-NPU
launchers, configuration files, shared-path setup and reporting utilities.
`LEGACY_SHA256.json` records their byte identities before the nine-experiment update.
Root `docker/` A3 images and `wheels/` artifacts are retained unchanged.

The active nine-entry catalog is `hyper_parallel/rl/examples/gsm8k`.
Legacy paths/root calculations are historical; use the active A3 launcher for new runs.
The new runtime uses the HyperParallel wheel supplied by official Hyper-RL,
not an editable installation of this repository's HyperParallel source.
