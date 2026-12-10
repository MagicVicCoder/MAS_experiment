# 可运行入口

服务器目录：`/data/users/zjj/tracer/experiments`。所有命令先进入此目录；无需 Ollama。

```bash
cd /data/users/zjj/tracer/experiments
DyLAN/.conda_env/bin/python serve_qwen.py --gpus 2,3,4,6
DyLAN/.conda_env/bin/python run_ready.py doctor
DyLAN/.conda_env/bin/python run_ready.py dry-run --run-id full-plan
```

启动器遇到匹配的现有 Qwen 服务会直接复用，不占用第二组卡；服务未启动时检查所选 GPU 的剩余显存再启动。默认四卡 TP=4、BF16、16K 上下文、每卡显存比例 0.50。可换同机其他空闲卡，例如 `--gpus 0,1,5,7`，但必须通过实时显存检查。不会停止已有任务。服务初始化后再次运行 doctor。

先小规模验证无需训练的两个方法：

```bash
DyLAN/.conda_env/bin/python run_ready.py run --methods agp moc --datasets gsm8k --limit 2
```

训练并评测其余方法（Qwen 只做推理）：

```bash
DyLAN/.conda_env/bin/python run_ready.py run --methods agentprune gdesigner dala --datasets gsm8k --limit 2
```

默认每个方法/数据集训练 10 iterations × batch_size 4。`run` 自动训练缺失的 controller，再评测；`train` 只训练，`eval` 只加载已存在的 controller。没有合法 checkpoint 时不退回固定图。正式训练默认目录为 `outputs/controllers/ready/`，维修 smoke 的 `outputs/controllers/smoke_20260915/` 不会被默认加载。

完整矩阵命令（会花费大量 Qwen 推理时间；不是 dry-run）：

```bash
DyLAN/.conda_env/bin/python run_ready.py run --limit 100 --run-id six-baselines-v1
```

在另一个 SSH 窗口中可以只读监视正在运行的任务，不会终止它：

```bash
DyLAN/.conda_env/bin/python monitor_ready.py \
  --run-id six-baselines-v1 \
  --interval 10
```

监视器显示总进度、各方法/数据集进度、当前 run 进程、Qwen 健康状态、每张 GPU 的显存和利用率、LLM 调用/错误数。它会扫描已完成 case 的错误状态、空回答、解析失败、Qwen 请求错误、CUDA/OOM/timeout 日志和高度重复回答；`Ctrl-C` 只退出监视器。

每次运行使用新 run-id，拒绝覆盖已有运行。训练成功的 checkpoint 可复用；若更改训练超参数，请用新 `--controller-dir outputs/controllers/<version>`。当前入口不自动续接未完成的评测；新运行会重新评测所选 IDs，避免混合旧结果。

输出在 `outputs/ready_runs/<run-id>/`：共同样本 ID 与输入哈希、冻结配置、repo commit/diff、共享代码哈希、每题 request/response、完整命令、LLM trace、tokens/calls、时延、controller/mask 和 SCOREBOARD.csv。完成的每组 accuracy 分母固定为计划题数；timeout、解析或执行失败计错。未完成组 accuracy 留空。

HumanEval+ 用 EvalPlus 0.3.1 + HumanEvalPlus v0.1.10，在无网络、隔离文件系统中执行，base 与 plus 都通过才算对。HotpotQA 保存 answer EM/F1。MATH 使用明确的保守 exact/numeric scorer，不宣称等同于符号等价评测器。

方法差异必须写进论文：MOC 使用七 Agent 池以触发 ISM 压缩，summarizer 按已批准方案替换成 Qwen，temperature=0.1，成本单独计入；主 reasoning 统一 temperature=0、top_p=1、max_tokens=512。DyLAN 的 MMLU 角色池为七人，MMLU-Pro/HotpotQA 是该角色池的扩展。AGP 使用作者 released checkpoint。DALA 的 α 使用修复后的采样 REINFORCE，需披露与 released surrogate 的差异。编码 controller 使用独立 MBPP train，MATH controller 使用 MATH algebra train 子集；均不使用测试标签训练。

不要再使用旧 `run_semantic.py --execute` 或旧实验输出证明新协议已运行。新入口保留所有方法仓库独立 Python 环境，通过 JSON/子进程调用原生算法。
