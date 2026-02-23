# 语义搜索 (Semantic Search) 学习笔记

> 参考: [Build a semantic search engine with LangChain](https://docs.langchain.com/oss/python/langchain/knowledge-base)

## 概述

语义搜索是一种基于**语义理解**（而非关键词匹配）的搜索方式。它将文本转换为高维数值向量，通过计算向量之间的距离来找到语义相近的内容。

LangChain 提供了一套完整的抽象来实现语义搜索：

- **Document** - 文档抽象
- **Document Loader** - 文档加载器
- **Text Splitter** - 文本分割器
- **Embedding Model** - 向量化模型
- **Vector Store** - 向量存储
- **Retriever** - 检索器

## 数据流架构

```mermaid
flowchart LR
    subgraph load [1. 加载]
        Source["数据源\n(PDF/网页/数据库)"] --> Loader["Document Loader"]
        Loader --> Docs["Document 列表"]
    end

    subgraph split [2. 分割]
        Docs --> Splitter["Text Splitter"]
        Splitter --> Chunks["文本 Chunks"]
    end

    subgraph embed [3. 向量化 & 存储]
        Chunks --> EmbModel["Embedding Model"]
        EmbModel --> Vectors["数值向量"]
        Vectors --> VStore["Vector Store"]
    end

    subgraph search [4. 搜索]
        Query["用户查询"] --> QEmb["查询向量化"]
        QEmb --> Sim["相似度计算"]
        VStore --> Sim
        Sim --> Results["检索结果"]
    end
```

## 核心概念详解

### 1. Document - 文档抽象

`Document` 是 LangChain 中表示文本单元的核心对象：

| 属性 | 类型 | 说明 |
|------|------|------|
| `page_content` | `str` | 文本内容 |
| `metadata` | `dict` | 元数据（来源、页码、作者等） |
| `id` | `str` (可选) | 唯一标识符 |

```python
from langchain_core.documents import Document

doc = Document(
    page_content="Dogs are great companions.",
    metadata={"source": "pets-doc"},
)
```

**学习要点:**

- 一个 `Document` 通常代表更大文档的一个片段（chunk）
- `metadata` 可以记录任意信息，常用于追踪文档来源和上下文

### 2. Document Loader - 文档加载器

Document Loader 负责从各种数据源加载数据并转换为 `Document` 对象。

LangChain 提供了 **160+** 种集成加载器，包括：

| 加载器 | 数据源 |
|--------|--------|
| `PyPDFLoader` | PDF 文件 |
| `WebBaseLoader` | 网页 |
| `TextLoader` | 纯文本文件 |
| `CSVLoader` | CSV 文件 |
| `DirectoryLoader` | 整个目录 |

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("document.pdf")
docs = loader.load()  # 每页一个 Document
```

**学习要点:**

- `PyPDFLoader` 将 PDF 的每一页映射为一个 `Document`
- 元数据中自动包含 `source`（文件路径）和 `page`（页码）
- 不同的 Loader 产生不同结构的 metadata

### 3. Text Splitter - 文本分割器

文本分割的目的：

1. **语义聚焦** - 避免相关信息被无关内容"稀释"
2. **适配模型** - 大多数模型有上下文窗口限制
3. **提高检索精度** - 更小的 chunk 更容易精准匹配

```mermaid
flowchart TD
    OrigDoc["原始文档\n(数千字符)"] --> Split["RecursiveCharacterTextSplitter"]
    Split --> C1["Chunk 1\n(1000 字符)"]
    Split --> C2["Chunk 2\n(1000 字符)"]
    Split --> C3["Chunk 3\n(1000 字符)"]
    Split --> CN["Chunk N\n(≤1000 字符)"]

    C1 -.- Overlap["重叠区域\n(200 字符)"]
    Overlap -.- C2
```

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,       # 每个 chunk 最大 1000 字符
    chunk_overlap=200,     # chunk 之间重叠 200 字符
    add_start_index=True,  # 记录 chunk 在原文中的起始位置
)
all_splits = text_splitter.split_documents(docs)
```

**关键参数:**

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `chunk_size` | 每个 chunk 的最大字符数 | 500-2000 |
| `chunk_overlap` | 相邻 chunk 的重叠字符数 | chunk_size 的 10%-20% |
| `add_start_index` | 是否记录原文起始位置 | `True` |

**学习要点:**

- `RecursiveCharacterTextSplitter` 是通用文本分割的推荐选择
- 它会递归地尝试使用 `\n\n` → `\n` → ` ` → `` 等分隔符来分割
- `chunk_overlap` 确保上下文不会在分割边界处丢失

### 4. Embedding Model - 向量化模型

Embedding 模型将文本转换为固定维度的数值向量。语义相近的文本在向量空间中距离更近。

```mermaid
flowchart LR
    Text1["'Dogs are loyal'"] --> Model["Embedding Model\n(gemini-embedding-001)"]
    Text2["'Cats are independent'"] --> Model
    Model --> V1["[0.12, -0.34, ...]"]
    Model --> V2["[-0.08, 0.56, ...]"]
    V1 -.- Sim["余弦相似度: 0.72"]
    V2 -.- Sim
```

```python
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vector = embeddings.embed_query("What are dogs known for?")
# 返回一个 float 列表，如 [0.12, -0.34, 0.56, ...]
```

**学习要点:**

- 相同维度的向量才能进行相似度计算
- `embed_query()` 用于查询文本，`embed_documents()` 用于批量处理文档
- 不同的 Embedding 模型输出不同维度的向量

### 5. Vector Store - 向量存储

Vector Store 是存储和检索向量的数据库抽象。

```python
from langchain_core.vectorstores import InMemoryVectorStore

# 创建向量存储
vector_store = InMemoryVectorStore(embeddings)

# 索引文档（自动调用 embedding 模型进行向量化）
ids = vector_store.add_documents(documents=all_splits)
```

**搜索方式对比:**

| 方法 | 说明 | 返回 |
|------|------|------|
| `similarity_search(query)` | 字符串查询 | `list[Document]` |
| `similarity_search_with_score(query)` | 带相似度分数 | `list[tuple[Document, float]]` |
| `similarity_search_by_vector(vector)` | 向量查询 | `list[Document]` |

```python
# 基本搜索
results = vector_store.similarity_search("query text", k=2)

# 带分数搜索
results = vector_store.similarity_search_with_score("query text", k=2)
for doc, score in results:
    print(f"Score: {score}, Content: {doc.page_content}")

# 向量搜索
query_vector = embeddings.embed_query("query text")
results = vector_store.similarity_search_by_vector(query_vector, k=2)
```

**常用 Vector Store 选择:**

| 类型 | 特点 | 适用场景 |
|------|------|----------|
| `InMemoryVectorStore` | 内存存储，轻量 | 学习、原型开发 |
| `Chroma` | 本地持久化 | 中小规模应用 |
| `FAISS` | Facebook AI，高性能 | 大规模检索 |
| `Pinecone` | 云托管 | 生产环境 |
| `PGVector` | PostgreSQL 扩展 | 已有 PG 的项目 |

### 6. Retriever - 检索器

Retriever 是 LangChain 的 `Runnable` 接口，提供标准的 `invoke`/`batch` 操作。

```python
# 从 VectorStore 创建 Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",    # 搜索类型
    search_kwargs={"k": 2},      # 返回前 2 个结果
)

# 单条查询
docs = retriever.invoke("What are good pets?")

# 批量查询
results = retriever.batch(["query1", "query2"])
```

**搜索类型:**

| 类型 | 说明 |
|------|------|
| `"similarity"` | 默认，基于余弦相似度 |
| `"mmr"` | 最大边际相关性（兼顾相似性和多样性） |
| `"similarity_score_threshold"` | 基于分数阈值过滤 |

```mermaid
flowchart TD
    Query["用户查询"] --> Retriever["Retriever"]
    Retriever --> VS["Vector Store"]
    VS --> D1["Document 1 ✓"]
    VS --> D2["Document 2 ✓"]
    VS --> D3["Document 3 ✗"]
    VS --> D4["Document 4 ✗"]
    D1 --> Result["返回 Top-K 结果"]
    D2 --> Result
```

**学习要点:**

- Retriever 是连接 Vector Store 和下游应用（如 RAG）的桥梁
- 通过 `search_kwargs` 可以灵活控制检索行为
- MMR 搜索在需要多样性的场景中特别有用

## 完整代码示例

参见 [`langchian/semantic_search.py`](../langchian/semantic_search.py)，该文件按步骤演示了完整的语义搜索流程。

运行方式：

```bash
uv run python -m langchian.semantic_search
```

## 延伸阅读

- [LangChain Document Loaders 集成列表](https://docs.langchain.com/oss/python/integrations/document_loaders/)
- [LangChain Text Splitters 集成列表](https://docs.langchain.com/oss/python/integrations/splitters/)
- [LangChain Embedding Models 集成列表](https://docs.langchain.com/oss/python/integrations/text_embedding/)
- [LangChain Vector Stores 集成列表](https://docs.langchain.com/oss/python/integrations/vectorstores/)
- [Build a RAG agent](https://docs.langchain.com/oss/python/langchain/rag) - 下一步：将语义搜索应用于 RAG
