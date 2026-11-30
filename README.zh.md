# A3 RL 实验

本分支的使用方式见 [主说明](README.md) 和 [源码运行说明](rl/README.md)。

```bash
bash rl/examples/gsm8k/scripts/run_a3.sh all 2
```

Hyper-RL 直接从源码运行；HyperParallel 使用 `wheels/` 中的固定版本 wheel，
无需构建任何 RL 包。原 A3 wheel 和部署文件保留。
