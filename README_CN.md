# 对仗 (DuiZhang)

[![PyPI version](https://img.shields.io/pypi/v/duizhang.svg)](https://pypi.org/project/duizhang/)
[![Python](https://img.shields.io/pypi/pyversions/duizhang.svg)](https://pypi.org/project/duizhang/)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL%203.0-blue.svg)](LICENSE)

**大语言模型对联生成能力评估框架** — 通过传统对联生成任务，横向评估和比较不同大语言模型的中文语言能力。

## 功能特性

- **规则评估**: 6项核心指标（词性对应、结构匹配、韵律和谐、平仄相对、内容相关、意象对应）+ 2项基础指标（长度相同、字不重复）
- **LLM自评**: 模型自身对6个维度的评分，用于元认知能力分析
- **PDF知识库**: 从学术PDF构建知识库，自动生成文献综述
- **多模型对比**: 同时评估多个Ollama模型，雷达图可视化对比
- **CLI与Python API**: 完整的命令行界面和程序化调用接口
- **离线设计**: 全部通过Ollama本地运行，无需外部API

## 环境要求

- Python 3.10+
- [Ollama](https://ollama.ai/) 本地运行
- 对话模型（如 `qwen2.5:7b`）
- 嵌入模型（如 `nomic-embed-text`）

## 安装

```bash
# 从 PyPI 安装
pip install duizhang

# 从源码安装
git clone https://github.com/cycleuser/DuiZhang.git
cd DuiZhang
pip install -e .
```

## 快速开始

```bash
# 启动 Ollama
ollama serve
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# 评估模型
duizhang eval --model qwen2.5:7b --samples 10

# 快速生成
duizhang run --model qwen2.5:7b --input "春风送暖入屠苏"

# 处理PDF文献
duizhang pdf --force-rebuild

# 列出可用模型
duizhang models

# 查看配置
duizhang config show
```

## Python API

```python
from duizhang import evaluate_couplet, index_documents

# 评估单个对联
result = evaluate_couplet(
    input_line="春风送暖",
    expected="冬雪飘香",
    generated="秋月寒江",
)
print(result.metrics)

# 索引PDF文档
result = index_documents(["paper1.pdf", "paper2.pdf"])
```

## 评估指标体系

### 规则指标

| 指标 | 范围 | 说明 |
|------|------|------|
| 词性对应 | 0-1 | 上下联对应位置词性匹配程度 |
| 结构匹配 | 0-1 | 标点符号位置对应关系 |
| 韵律和谐 | 0-1 | 分词长度模式匹配 |
| 平仄相对 | 0-1 | 平仄对立符合程度 |
| 内容相关 | 0-1 | TF-IDF语义相似度 |
| 意象对应 | 0-1 | 名词数量与反映度 |

### 基础指标

| 指标 | 范围 | 说明 |
|------|------|------|
| 长度相同 | 0-1 | 生成长度与期望长度匹配 |
| 字不重复 | 0-1 | 避免上下联字符重复 |

### LLM自评指标

模型对自身输出在6个规则维度上的评分，通过对比算法评分与自评分数，揭示模型的"元能力"。

## 项目结构

```
DuiZhang/
├── duizhang/              # 主程序包
│   ├── core/              # 核心模块（配置、Ollama客户端、PDF处理等）
│   ├── evaluator/         # 对联评估模块（指标、数据加载、评估引擎、可视化）
│   ├── pdf_rag/           # PDF知识库模块
│   ├── templates/         # Web界面模板
│   └── static/            # 前端资源
├── tests/                 # 测试套件
├── data/                  # 运行时数据（自动创建）
└── images/                # 截图
```

## 测试

```bash
pip install -e ".[dev]"
pytest -v
pytest -v --cov=duizhang
```

## 许可证

GPL-3.0-or-later。详见 [LICENSE](LICENSE)。
