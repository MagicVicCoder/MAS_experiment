# GDesigner Requirements Scan

扫描时间：2026-07-09

本文基于 `GDesigner` 仓库源码 import 扫描和原始 `requirements.txt` 版本号整理。原始 `requirements.txt` 是 UTF-16 编码的完整环境导出，包含大量 notebook、构建、可视化、TensorFlow、Gradio、Poetry 等当前实验链路不直接需要的包。

## 交付文件

- `requirements-gdesigner-min.txt`

该文件面向后续 shared-eval 接入 GDesigner 的最小运行环境，不是完整工具环境。

## 最小依赖范围

纳入最小依赖的代码路径：

- `GDesigner/graph`
- `GDesigner/gnn`
- `GDesigner/agents`
- `GDesigner/prompt`
- `GDesigner/llm`
- `datasets/gsm8k_dataset.py`
- `datasets/mmlu_dataset.py`
- `experiments/run_gsm8k.py`
- `experiments/run_humaneval.py`
- `experiments/run_mmlu.py`
- `experiments/train_mmlu.py`
- `experiments/evaluate_mmlu.py`

注意：原生 `experiments/run_gsm8k.py` 和 `run_humaneval.py` 会顶层导入 `GDesigner.tools.reader.readers.JSONLReader`。这个 reader 文件又顶层导入大量文档、音频、网页 reader 依赖。后续接入 shared-eval 时应像 AGP/AgentPrune 一样绕开原生 reader，直接由统一 dataset loader 传入单条样本。

## 必要依赖

核心图和 GNN：

- `torch==2.3.0+cu121`
- `torch-geometric==2.6.1`
- `torch-scatter==2.1.2+pt23cu121`
- `torch-sparse==0.6.18+pt23cu121`
- `numpy==1.26.4`
- `scipy==1.14.1`

GDesigner 框架自身当前代码：

- `class-registry==2.1.2`
- `shortuuid==1.0.11`

本地 profile embedding：

- `sentence-transformers==2.2.2`
- `transformers==4.44.2`
- `huggingface-hub==0.25.0`
- `sentencepiece==0.2.0`

当前旧 LLM wrapper：

- `aiohttp==3.10.5`
- `tenacity==8.5.0`
- `python-dotenv==1.0.0`
- `tiktoken==0.7.0`

数据集和实验脚本：

- `pandas==1.5.3`
- `PyYAML==6.0.1`
- `requests==2.32.3`
- `tqdm==4.66.5`
- `astunparse==1.6.3`

## 可选依赖

这些包只来自工具模块或原生 reader 的顶层导入。后续如果不使用这些工具，或者把 reader 改成延迟导入，就不应放进最简依赖。

Reader / 文档解析：

- `openai==1.46.0`
- `beautifulsoup4==4.12.3`
- `charset-normalizer==3.3.2`
- `Markdown==3.7`
- `openpyxl==3.1.5`
- `PyPDF2==3.0.1`
- `python-docx==1.1.2`
- `pylatexenc==2.10`
- `python-pptx==0.6.23`

Search / web / image tools：

- `arxiv==2.1.3`
- `wikipedia==1.4.0`
- `google-api-python-client==2.146.0`
- `pytube==15.0.0`
- `fastapi==0.109.2`
- `pydantic==2.9.2`
- `httpx==0.25.2`

## 扫描到但当前不建议安装

原始 requirements 中存在但源码直接 import 未要求，或当前实验复现链路不需要：

- `gradio`
- `jupyter*`
- `ipython*`
- `poetry*`
- `build`
- `coverage`
- `coveralls`
- `twine`
- `tensorflow` / `keras` 相关包
- `matplotlib`
- `seaborn`
- `opencv-python`
- `APScheduler`
- `jsonlines`
- `loguru`
- `networkx`
- `pyvis`
- `torchaudio`
- `torchvision`

## 后续改造建议

1. 像 AGP/AgentPrune 一样，先只改 GDesigner 最底层 LLM wrapper。
2. 将 `class-registry`、`shortuuid` 替换成标准库/dict registry，可进一步减少依赖。
3. 将 `GDesigner.tools.reader.readers` 的重依赖改成方法内延迟导入，避免 JSONL 场景安装文档解析依赖。
4. 给 `profile_embedding.py` 增加 mock embedding 和本地模型路径环境变量。
5. GDesigner 真实运行需要 torch-geometric 和 sentence-transformers，资源 profile 应声明 embedding 模型显存需求。

