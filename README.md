# LangChain Learn

LangChain 学习项目 — 通过实践掌握 LangChain 的核心概念与常用模式。

## 项目目标

本项目基于 [LangChain 官方教程](https://docs.langchain.com/) 构建，涵盖以下学习主题：

| 模块 | 主题 | 说明 |
|------|------|------|
| **语义搜索** | [Semantic Search](https://docs.langchain.com/oss/python/langchain/knowledge-base) | 文档加载、分割、向量化、相似度搜索 |
| **RAG** | [Retrieval-Augmented Generation](https://docs.langchain.com/oss/python/langchain/rag) | 基于检索的增强生成，Agent 与 Chain 两种实现 |

## 技术栈

- **LLM & Embedding**: Google Gemini (`gemini-2.0-flash` + `gemini-embedding-001`)
- **框架**: LangChain v1.2+
- **向量存储**: InMemoryVectorStore
- **包管理**: [uv](https://docs.astral.sh/uv/)
- **Python**: >= 3.11

## 项目结构

```text
langchain_learn/
├── langchian/                    # 代码模块
│   ├── __init__.py
│   ├── semantic_search.py        # 语义搜索实现
│   └── rag.py                    # RAG 实现
├── doc/                          # 学习文档
│   ├── semantic_search.md        # 语义搜索学习笔记
│   └── rag.md                    # RAG 学习笔记
├── main.py                       # 统一入口
├── pyproject.toml                # 项目配置 & 依赖
└── README.md                     # 本文件
```

## 学习路线

```mermaid
flowchart LR
    S1["1. 语义搜索\nDocument → Embedding\n→ Vector Store → Search"]
    S2["2. RAG\nSearch + LLM\n= 智能问答"]
    S1 --> S2
```

建议按顺序学习，每个模块对应一个代码文件和一份学习文档：

1. **语义搜索** — 代码 [`langchian/semantic_search.py`](langchian/semantic_search.py) | 文档 [`doc/semantic_search.md`](doc/semantic_search.md)
2. **RAG** — 代码 [`langchian/rag.py`](langchian/rag.py) | 文档 [`doc/rag.md`](doc/rag.md)

## 快速开始

### 1. 环境配置

```bash
# 安装依赖
uv sync
```

### 2. 设置 API Key

在项目根目录创建 `.env` 文件：

```text
GOOGLE_API_KEY=your-google-api-key-here
```

获取 Google API Key: [Google AI Studio](https://aistudio.google.com/apikey)

可选（用于追踪调试）：

```text
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
```

### 3. 运行示例

```bash
# 运行语义搜索演示
uv run python -m langchian.semantic_search

# 运行 RAG 演示
uv run python -m langchian.rag

# 通过统一入口运行
uv run python main.py
```

## 核心概念速览

### 语义搜索流程

```text
PDF/网页 → Document Loader → Text Splitter → Embedding Model → Vector Store → 相似度搜索
```

### RAG 流程

```text
用户问题 → 检索相关文档 → 拼接上下文 → LLM 生成回答
```

### 两种 RAG 实现方式

| 方式 | 特点 | LLM 调用次数 |
|------|------|-------------|
| **Agent** | LLM 自主决定是否检索，支持多步推理 | >= 2 |
| **Chain** | 固定检索 + 生成，低延迟 | 1 |

## 参考资料

- [LangChain 官方文档](https://docs.langchain.com/)
- [LangChain Python API 参考](https://reference.langchain.com/python/)
- [Google Gemini API 文档](https://ai.google.dev/docs)
- [LangSmith](https://smith.langchain.com) — 调试与追踪平台
