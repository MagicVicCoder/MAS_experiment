# 三个新增 baseline：最终填稿材料

所有数据均通过完整实验审计。

## Table 1

| Method | MMLU | MMLU-Pro | GSM8K | MATH-500 | HotpotQA | HumanEval+ | Avg. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PHP | 84.0 | 82.0 | 94.0 | 67.0 | 76.0 | 84.0 | 81.2 |
| LLM-Debate | 77.0 | 78.0 | 98.0 | 78.0 | 70.7 | 70.0 | 78.6 |
| MasRouter | 89.0 | 80.0 | 95.0 | 78.0 | 72.4 | 80.0 | 82.4 |

## Table 2（延迟单位：秒）

| Method | Avg. Score | InTok | OutTok | TotalTok | Calls | Avg. E2E | p50 Call Lat. | p95 Call Lat. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PHP | 81.2 | 2,243.9 | 449.0 | 2,692.8 | 2.18 | 38.8 | 13.94 | 43.80 |
| LLM-Debate | 78.6 | 9,823.3 | 1,446.5 | 11,269.8 | 13.00 | 173.2 | 10.66 | 28.44 |
| MasRouter | 82.4 | 3,362.0 | 1,018.0 | 4,380.0 | 5.00 | 77.8 | 9.80 | 36.95 |

## 填入位置与实验范围

Table 1（tab:main_results）：PHP、LLM-Debate、MasRouter 三行，列顺序为 MMLU、MMLU-Pro、GSM8K、MATH-500、HotpotQA、HumanEval+、Avg.。

Table 2（tab:efficiency_results）：同样三行，列顺序与下表一致。PHP 和 MasRouter 对应 XX 占位符；当前本地稿的 LLM-Debate 行已有旧数字，应与本轮新测结果区分。

正式测试为 600 道固定题，每个 benchmark 100 道，三个方法各评测一次，合计 1,800 条方法-题目记录。训练与预检另行记录。题目编号和输入校验值与原六种方法完全一致。

本材料提供数据和建议注记。原文的其他方法描述、整体实验结论、Figure 3、4.3 以及附录原有内容不因本轮数据自动改写。Table 3 的 GPT-4.1 分数与成本继续保留占位符。

## 统计量的含义

Table 1 的前四个 benchmark 使用共享答案提取与评分器；HotpotQA 为 answer F1，HumanEval+ 为固定 EvalPlus 的 base+plus pass@1。所有分数以百分数显示，Avg. 为六个 benchmark 得分的算术平均。

InTok、OutTok、TotalTok：每道题所有 Qwen 调用的输入 token、输出 token、两者之和，再对该方法的 600 道题取平均。数值来自服务返回的 usage，不是字符数估算。

Calls：每道题实际模型调用数的平均值，包含最终 judge、汇总和方法内部的额外生成。它不等于 agent 数。PHP 会提前停止；LLM-Debate 固定为 4×3+1=13 次；MasRouter 随模式、角色与内部流程变化。

Avg. E2E：整题 wrapper 耗时的平均值，包括进程启动、路由和生成、以及评分。p50/p95 Call Lat.：把该方法所有最终样本中的单次调用延迟合并后求分位数。三列延迟的单位均为秒。

每条最终记录均严格满足 TotalTok=InTok+OutTok，trace 调用数与模型生成 HTTP 请求数相等；健康检查 GET 不算模型调用。表内均值分别四舍五入，显示值可能有末位舍入差异。

完成但答错的样本照常计入统计。仅在基础设施或记录完整性失败时恢复同一固定题，保留所有旧尝试；正式统计每题只使用一条最终记录，失败恢复开销另留审计记录。

## 论文中需要明确的适配内容

三种方法均标记 adapted implementation。统一使用已有 Qwen2.5-32B-Instruct、temperature=0、top-p=1、max_tokens=512、seed=42，最多四个参与 agent 和三轮协作。

PHP 保留官方 progressive-hint 形式，逐次传入以前提取的答案；GSM8K 和 MATH 使用官方示例 prompt，其余四项为任务扩展。每题是一条顺序推理链，最多三次生成，连续两次提取结果相同后停止，不强行运行四条并行链。官方示例与本轮 600 道测试题已检查无重叠。

LLM-Debate 采用四个 Qwen 参与者，首轮独立回答，后两轮同步读取上一轮的其他答案并批评或反驳，最后由同一个 Qwen backbone 的中立 judge 输出答案。保留官方每段论证 100-word 的限制，judge 使用相同简短输出预算。这是面向六类任务的适配，不是原始双专家 QuALITY 设置的完全复现。

MasRouter 使用官方路由控制器和图执行模块，保留协作模式、参与数量及角色选择，模型候选池固定为一个 Qwen。按已知 benchmark 任务类别选择官方角色池，排除外部 Wiki/Search，Python 工具在隔离环境执行，最终答案格式适配共享评分器。

MasRouter 每个 benchmark 使用独立清单中的 40 个训练样本，10 次更新、batch size=4、学习率 0.001；使用原有策略梯度、任务分类与 VAE 损失结构，utility=correct-0.001×tokens/1024，梯度裁剪阈值为 10。训练后冻结权重再评测，训练开销不计入 Table 2。它代表 single-backbone adapted MasRouter，不能作为异构多模型路由的复现结论。

## 可用于方法说明的英文注记

PHP, LLM-Debate, and MasRouter are adapted implementations evaluated with the common Qwen2.5-32B-Instruct backbone on the same 100 fixed examples per benchmark. PHP follows the progressive-hint protocol. LLM-Debate uses four participants, three rounds, and a final same-backbone judge. MasRouter retains collaboration-mode and role selection while fixing model routing to Qwen; its router is trained on independent training manifests and frozen during evaluation. We refer to this setting as single-backbone adapted MasRouter.

说明位置建议：三种方法的实现细节或表格脚注。涉及整体实验表述的新增内容，应按此前约定先讨论后改入文章。

## 延迟解释与待团队确认的内容

正式运行使用独立保存的服务配置与运行日志。服务器存在其他并行任务，且服务硬件设置与旧运行记录有变化；延迟只作为观测值，不能推出严格硬件匹配的加速结论。

待团队确认：原文中其他方法的现有数字是否也来自同一 100-example 清单、相同随机种子和评分口径；其来源不由本轮三个方法的实测结果证明。比较整体性能前应核对这一点。

待团队确认：LLM-Debate 行中既有数字的来源与用途。本材料将本轮结果明确标为新实测行，避免把旧值与新值混用。

本轮使用本地 Qwen，不会据此生成 GPT-4.1 的分数或 API 成本。MasRouter 的异构多模型路由能力也未在本轮测量。

## 官方来源

- [PHP](https://github.com/chuanyang-Zheng/Progressive-Hint)
- [LLM-Debate](https://github.com/ucl-dark/llm_debate)
- [MasRouter](https://github.com/yanweiyue/masrouter)
