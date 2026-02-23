# RAG (Retrieval-Augmented Generation) 学习笔记

> 参考: [Build a RAG agent with LangChain](https://docs.langchain.com/oss/python/langchain/rag)

## 概述

RAG（检索增强生成）是 LLM 应用中最强大的模式之一。它通过从外部知识库中检索相关信息，将其作为上下文提供给 LLM，从而让模型能够基于**特定数据源**回答问题，而不仅仅依赖训练时学到的知识。

RAG 解决的核心问题：**LLM 不知道你的私有数据。**

## 架构总览

RAG 应用通常分为两个阶段：

```mermaid
flowchart TD
    subgraph indexing [阶段 1: Indexing - 离线索引]
        Source["数据源"] --> Load["Load\nDocument Loader"]
        Load --> Split["Split\nText Splitter"]
        Split --> Embed["Embed\nEmbedding Model"]
        Embed --> Store["Store\nVector Store"]
    end

    subgraph rag [阶段 2: Retrieval & Generation - 在线推理]
        UserQ["用户问题"] --> Retrieve["Retrieve\n从 Vector Store 检索"]
        Store -.-> Retrieve
        Retrieve --> Context["相关文档上下文"]
        Context --> Generate["Generate\nLLM 生成回答"]
        UserQ --> Generate
        Generate --> Answer["最终回答"]
    end
```

## 阶段 1: Indexing（索引）

索引是一个**离线预处理**步骤，将外部数据准备好以供后续检索。

### 1.1 Load - 加载数据

使用 `WebBaseLoader` 从网页加载内容，配合 `BeautifulSoup` 过滤 HTML：

```python
import bs4
from langchain_community.document_loaders import WebBaseLoader

bs4_strainer = bs4.SoupStrainer(
    class_=("post-title", "post-header", "post-content")
)
loader = WebBaseLoader(
    web_paths=("https://example.com/blog-post",),
    bs_kwargs={"parse_only": bs4_strainer},
)
docs = loader.load()
```

### 1.2 Split - 分割文本

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)
all_splits = text_splitter.split_documents(docs)
```

### 1.3 Embed & Store - 向量化并存储

```python
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = InMemoryVectorStore(embeddings)
document_ids = vector_store.add_documents(documents=all_splits)
```

> 索引阶段与[语义搜索](./semantic_search.md)完全相同。RAG 的核心差异在于**检索后如何使用**这些数据。

## 阶段 2: Retrieval & Generation（检索与生成）

LangChain 提供了两种实现 RAG 的方式：

### 方式 A: RAG Agent（推荐）

```mermaid
sequenceDiagram
    participant User as 用户
    participant Agent as RAG Agent
    participant Tool as 检索工具
    participant VS as Vector Store
    participant LLM as LLM

    User->>Agent: 提问
    Agent->>LLM: 分析问题，决定是否检索
    LLM-->>Agent: 生成 Tool Call
    Agent->>Tool: 调用检索工具
    Tool->>VS: similarity_search()
    VS-->>Tool: 返回相关文档
    Tool-->>Agent: 返回检索结果
    Agent->>LLM: 结合上下文生成回答
    LLM-->>Agent: 最终回答
    Agent-->>User: 输出回答
```

Agent 方式将检索封装为一个 **Tool**，让 LLM 自主决定是否需要检索：

```python
from langchain.tools import tool
from langchain.agents import create_agent

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information related to a query."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        f"Source: {doc.metadata}\nContent: {doc.page_content}"
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

agent = create_agent(
    llm,
    [retrieve_context],
    system_prompt="Use the tool to answer questions.",
)

for step in agent.stream(
    {"messages": [{"role": "user", "content": "What is task decomposition?"}]},
    stream_mode="values",
):
    step["messages"][-1].pretty_print()
```

**关键点:**

- `@tool` 装饰器将函数转换为 LangChain 工具
- `response_format="content_and_artifact"` 让工具同时返回文本内容和原始文档对象
- `create_agent` 创建一个循环运行的 Agent，自动处理工具调用
- Agent 可以**多次**调用工具，支持多步推理

### 方式 B: RAG Chain

Chain 方式总是执行检索，然后将结果注入 prompt 进行单次 LLM 调用：

```mermaid
sequenceDiagram
    participant User as 用户
    participant Chain as RAG Chain
    participant VS as Vector Store
    participant LLM as LLM

    User->>Chain: 提问
    Chain->>VS: 始终执行检索
    VS-->>Chain: 返回相关文档
    Chain->>LLM: 问题 + 检索上下文
    LLM-->>Chain: 生成回答
    Chain-->>User: 输出回答
```

```python
# Step 1: Retrieve
retrieved_docs = vector_store.similarity_search(query, k=3)
docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

# Step 2: Generate
system_message = (
    "Answer based on the following context:\n\n"
    f"{docs_content}"
)
messages = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": query},
]
response = llm.invoke(messages)
```

## Agent vs Chain 对比

| 维度 | RAG Agent | RAG Chain |
|------|-----------|-----------|
| **LLM 调用次数** | 至少 2 次（决策 + 生成） | 1 次 |
| **延迟** | 较高 | 较低 |
| **灵活性** | 高 - LLM 决定是否检索 | 低 - 总是检索 |
| **多步推理** | 支持 - 可多次检索 | 不支持 |
| **适用场景** | 通用问答、复杂查询 | 简单查询、低延迟要求 |
| **可控性** | 较低 - LLM 可能跳过检索 | 较高 - 行为确定 |

```mermaid
flowchart LR
    subgraph agentFlow [Agent 方式]
        Q1["查询"] --> LLM1["LLM 判断"]
        LLM1 -->|需要检索| T1["Tool Call"]
        T1 --> R1["检索结果"]
        R1 --> LLM2["LLM 生成"]
        LLM1 -->|不需要| LLM2
        LLM2 -->|需要更多信息| T1
        LLM2 --> A1["回答"]
    end

    subgraph chainFlow [Chain 方式]
        Q2["查询"] --> R2["直接检索"]
        R2 --> C2["拼接上下文"]
        C2 --> LLM3["LLM 生成"]
        LLM3 --> A2["回答"]
    end
```

## 工具 (Tool) 详解

在 RAG Agent 中，检索操作被封装为一个 Tool。Tool 是 LangChain 中让 LLM 与外部世界交互的核心机制。

### Tool 定义

```python
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information related to a query."""
    # docstring 会成为工具的描述，LLM 用它来决定何时调用
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        f"Source: {doc.metadata}\nContent: {doc.page_content}"
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs
```

**关键要素:**

| 要素 | 说明 |
|------|------|
| `@tool` | 装饰器，将函数转换为 Tool |
| `response_format` | `"content_and_artifact"` 返回文本 + 原始对象 |
| docstring | 工具描述，LLM 依据此判断何时调用 |
| 参数 | 工具的输入，LLM 会自动生成参数值 |
| 返回值 | `(content, artifact)` 元组 |

### 扩展 Tool 参数

可以添加更多参数来提高检索精度：

```python
from typing import Literal

@tool(response_format="content_and_artifact")
def retrieve_context(
    query: str,
    section: Literal["beginning", "middle", "end"],
):
    """Retrieve information from a specific section."""
    # LLM 会根据问题自动选择合适的 section
    ...
```

## 完整代码示例

参见 [`langchian/rag.py`](../langchian/rag.py)，该文件演示了完整的 RAG 流程，包含 Agent 和 Chain 两种方式。

运行方式：

```bash
uv run python -m langchian.rag
```

## 延伸阅读

- [LangChain Agents 文档](https://docs.langchain.com/oss/python/langchain/agents) - Agent 框架详解
- [LangChain Tools 文档](https://docs.langchain.com/oss/python/langchain/tools) - 工具定义与使用
- [LangChain Streaming](https://docs.langchain.com/oss/python/langchain/streaming) - 流式输出
- [LangChain Memory](https://docs.langchain.com/oss/python/langchain/short-term-memory) - 会话记忆
- [LangGraph Agentic RAG](https://docs.langchain.com/oss/python/langgraph/agentic-rag) - 进阶：基于 LangGraph 的 RAG
