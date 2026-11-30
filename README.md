# A3 单节点 RL 一致性实验

本分支直接运行 Hyper-RL 源码，使用官方 Hyper-RL 附带的 HyperParallel wheel。
不包含 HyperParallel 库源码，不构建或安装 Hyper-RL 和实验适配器。

在 A3 宿主机、仓库根目录运行九组实验，每组先测试两步：

```bash
git pull --ff-only origin A3_hyper_rl
bash rl/examples/gsm8k/scripts/run_a3.sh all 2
```

顺序执行，任意一组失败即停止。完整实验使用 `all 50`。
默认数据为 `/mnt/share/zjy1/datasets/gsm8k/prepared-6400-500`，复用现有
`train.parquet`（6400 条）和 `test.parquet`（500 条）。

| 活动目录 | 内容 |
| --- | --- |
| [rl/](rl/README.md) | 直接运行的官方 Hyper-RL 源码、A3 适配和指标记录 |
| [rl/examples/gsm8k/](rl/examples/gsm8k/README.md) | 完整 Qwen3-4B 和 Qwen3-30B-A3B 的九组配置及启动脚本 |
| `wheels/` | 固定版本 HyperParallel wheel、原 A3 FlashAttention 和运行依赖 wheel |
| `docker/` | 保留的部署环境文件 |
| [a3_support/](a3_support/README.md) | 历史 A3 部署文件与旧运行时归档 |
| `vendor/hyper-rl/` | 官方版本、文件哈希和参考文件 |

代码中的 `import hyper_parallel` 从私有依赖目录中的 wheel 加载。
`rl/hyper_rl` 保留官方源码的导入名，直接从源码路径加载，不需要安装为发行包。

每组记录论文所需的独立 trainer/sampler logprob、K3、ratio 分布、reward、
测试准确率、step 时间和采样吞吐。指标定义和测量边界见 GSM8K 示例说明。
旧的库测试、开发文档和历史脚本不属于九组实验的启动链路。

A3 完整模型实测仍需在目标服务器完成；配置检查和 A2 隔离检查不代表
已经完成 A3 50 步训练。原 A3 wheel 与官方源码身份由启动检查核验。
