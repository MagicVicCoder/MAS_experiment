# Official OpenAI API Experiments

文档更新时间：2026-07-22

## 密钥和代理

只在远端实验根目录创建 `.env`：

```text
/data/users/zjj/tracer/experiments/.env
```

内容示例：

```dotenv
OPENAI_API_KEY=your_existing_key
HTTPS_PROXY=http://127.0.0.1:7890
HTTP_PROXY=http://127.0.0.1:7890
NO_PROXY=127.0.0.1,localhost
```

`.env` 已加入忽略规则。共享 LLM 配置只引用 `OPENAI_API_KEY`，不得写入真实密钥。
显式 shell/scheduler 环境变量优先于 `.env`；也可通过 `TRACER_ENV_FILE` 指向另一个 env 文件。

## 模型和成本

`shared_utils/llm_configs/official_openai.json` 当前明确请求 `gpt-4`。定价配置按 API
实际返回的 model id 匹配 `gpt-4` 或 `gpt-4-0613`：输入 30 USD/百万 token，输出
60 USD/百万 token。价格来源和生效日期保存在配置与每条 trace 中。

费用由 API 返回的 usage 计算，不通过本地 tokenizer 猜测。未知响应模型不会套用近似价格，
而是写入 `pricing_status=unmatched_response_model` 和 `pricing_missing_calls`，提醒先更新价格配置。
默认 preflight 会校验 input/output/total tokens 和定价覆盖；任一缺失都会阻止正式付费批次启动。

每条 `debug_logs/llm_calls/*.jsonl` 还记录：

- requested/response model、response id、request id、finish reason；
- prompt/completion/total tokens；
- cached input、cache write、reasoning、audio 和 prediction token 明细；
- 输入、缓存输入、cache write、输出分项成本及总成本；
- latency、HTTP status、HTTP attempts、service tier、system fingerprint；
- 选定的 rate-limit 响应头、生成参数、消息/输入/输出字符数；
- API 原始 usage 对象和结构化错误 code/type/param。

trace 不保存 prompt 文本、API key 或 Authorization header。JSONL 每条写入后执行 fsync。

网络层会对 `RemoteDisconnected`、连接重置、超时和 `URLError` 等尚未获得 HTTP
响应的临时故障执行指数退避重试；HTTP 429/5xx 同样重试，并在 trace 的
`http_attempts` 中记录真实尝试次数。证书校验失败不会被误当作临时网络故障。
`experiment_defaults.max_concurrency` 会在单个仓库进程内实际限制并发调用。

## 建议运行顺序

先验证配置；这会发送一个很小的真实请求并产生少量费用：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 shared_utils/test/api_smoke_test.py \
  shared_utils/llm_configs/official_openai.json
```

再运行一个真实实验 case 并保存完整日志：

```bash
PYTHONPATH=. python3 shared_utils/eval/scripts/run_single_case.py \
  --repo agentprune \
  --dataset gsm8k \
  --index 0 \
  --llm-config shared_utils/llm_configs/official_openai.json \
  --agent-nums 4 \
  --num-rounds 1 \
  --mode auto \
  --max-time 300 \
  --gpu-policy auto \
  --save-run \
  --run-type smoke
```

确认 `SCOREBOARD.csv` 和 `debug_logs/llm_calls/000000.jsonl` 后，再扩大到六仓库：

```bash
PYTHONPATH=. python3 shared_utils/eval/scripts/run_full_eval.py \
  --repos agentprune agp dala dylan gdesigner moc \
  --datasets gsm8k \
  --llm-config shared_utils/llm_configs/official_openai.json \
  --agent-nums 4 \
  --num-rounds 1 \
  --mode auto \
  --max-time 300 \
  --gpu-policy auto \
  --limit 1 \
  --run-type smoke \
  --progress plain
```

正式固定样例数运行使用：

```bash
PYTHONPATH=. python3 run_full_experiment.py \
  --samples-per-dataset 100 \
  --llm-config shared_utils/llm_configs/official_openai.json \
  --agent-nums 4 \
  --num-rounds 1 \
  --mode auto \
  --max-time 300 \
  --gpu-policy auto \
  --run-type eval \
  --progress plain
```

余额耗尽时退出码为 75，原 suite 状态为 `paused_quota`。充值后恢复：

```bash
PYTHONPATH=. python3 run_full_experiment.py \
  --resume /data/users/zjj/tracer/experiments/outputs/eval_runs/<suite_id>
```
