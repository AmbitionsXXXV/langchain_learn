"""
RAG (Retrieval-Augmented Generation) - LangChain 学习模块

本模块演示如何使用 LangChain 构建 RAG 应用，涵盖以下核心概念：
1. Indexing - 数据索引管道 (Load → Split → Embed → Store)
2. RAG Agent - 基于 Agent 的 RAG（LLM 自主决定是否检索）
3. RAG Chain - 基于 Chain 的 RAG（固定检索 + 生成两步）

使用 Google Gemini 作为 LLM 和 Embedding 模型。

参考: https://docs.langchain.com/oss/python/langchain/rag
"""

import getpass
import os

import bs4
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")

SEPARATOR = "=" * 60
BLOG_URL = "https://lilianweng.github.io/posts/2025-05-01-thinking/"


# ---------------------------------------------------------------------------
# Indexing Pipeline: Load → Split → Embed → Store
# ---------------------------------------------------------------------------
# RAG 的第一阶段：将外部数据索引到向量数据库中。
# 这通常是一个离线/预处理步骤：
#   1. Load: 使用 Document Loader 从数据源加载数据
#   2. Split: 使用 Text Splitter 将大文档切分为小 chunks
#   3. Embed & Store: 将 chunks 向量化并存入 Vector Store
# ---------------------------------------------------------------------------


def create_embeddings() -> GoogleGenerativeAIEmbeddings:
    """创建 Google Gemini Embedding 模型。"""
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


def create_llm() -> ChatGoogleGenerativeAI:
    """创建 Google Gemini Chat 模型。"""
    return ChatGoogleGenerativeAI(
        model="gemini-3.0-flash-preview",
        temperature=0,
    )


def load_and_index_blog(
    embeddings: GoogleGenerativeAIEmbeddings,
) -> InMemoryVectorStore:
    """
    加载博客文章并索引到向量存储。

    使用 WebBaseLoader 从网页加载内容，配合 BeautifulSoup 过滤 HTML 标签。
    """
    print(f"\n{SEPARATOR}")
    print("Indexing: 加载并索引博客文章")
    print(SEPARATOR)

    # Step 1: Load - 使用 WebBaseLoader 加载网页内容
    bs4_strainer = bs4.SoupStrainer(
        class_=("post-title", "post-header", "post-content")
    )
    loader = WebBaseLoader(
        web_paths=(BLOG_URL,),
        bs_kwargs={"parse_only": bs4_strainer},
    )
    docs = loader.load()

    print(f"  加载文档数: {len(docs)}")
    print(f"  总字符数: {len(docs[0].page_content)}")
    print(f"  内容预览: {docs[0].page_content[:200]}...")

    # Step 2: Split - 将文档分割为 chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    all_splits = text_splitter.split_documents(docs)
    print(f"  分割后 chunks 数: {len(all_splits)}")

    # Step 3: Embed & Store - 向量化并存入向量存储
    vector_store = InMemoryVectorStore(embeddings)
    document_ids = vector_store.add_documents(documents=all_splits)
    print(f"  索引文档数: {len(document_ids)}")

    return vector_store


def load_and_index_sample(
    embeddings: GoogleGenerativeAIEmbeddings,
) -> InMemoryVectorStore:
    """
    使用示例文档创建向量存储（离线/无网络环境的备选方案）。

    当无法访问外部博客时，使用预定义的示例文档。
    """
    print(f"\n{SEPARATOR}")
    print("Indexing: 使用示例文档（离线模式）")
    print(SEPARATOR)

    sample_docs = [
        Document(
            page_content=(
                "Task Decomposition is the process of breaking down a complex task "
                "into smaller, more manageable subtasks. This can be done through "
                "Chain of Thought (CoT) prompting, which instructs the model to "
                "'think step by step' to decompose hard tasks."
            ),
            metadata={"source": "blog-sample", "topic": "task-decomposition"},
        ),
        Document(
            page_content=(
                "Tree of Thoughts (ToT) extends CoT by exploring multiple reasoning "
                "possibilities at each step. It generates multiple thoughts per step, "
                "creating a tree structure. The search process can be BFS or DFS with "
                "each state evaluated by a classifier or majority vote."
            ),
            metadata={"source": "blog-sample", "topic": "tree-of-thoughts"},
        ),
        Document(
            page_content=(
                "LLM-powered autonomous agents use LLM as the core controller. Key "
                "components include: Planning (task decomposition, self-reflection), "
                "Memory (short-term via in-context learning, long-term via external "
                "vector store), and Tool Use (calling external APIs)."
            ),
            metadata={"source": "blog-sample", "topic": "agent-overview"},
        ),
        Document(
            page_content=(
                "Self-reflection allows agents to improve iteratively by refining "
                "past action decisions and correcting mistakes. ReAct integrates "
                "reasoning and acting by extending the action space to include "
                "task-specific actions and language generation."
            ),
            metadata={"source": "blog-sample", "topic": "self-reflection"},
        ),
        Document(
            page_content=(
                "MIPS (Maximum Inner Product Search) is commonly used for approximate "
                "nearest neighbor search in vector databases. Algorithms like LSH, "
                "ANNOY, HNSW, and FAISS optimize retrieval speed for high-dimensional "
                "embedding vectors."
            ),
            metadata={"source": "blog-sample", "topic": "vector-search"},
        ),
        Document(
            page_content=(
                "Challenges of LLM-powered agents include: finite context length "
                "limiting the inclusion of historical information, difficulties in "
                "long-term planning, and reliability of natural language interfaces "
                "for structured outputs."
            ),
            metadata={"source": "blog-sample", "topic": "challenges"},
        ),
    ]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    all_splits = text_splitter.split_documents(sample_docs)

    vector_store = InMemoryVectorStore(embeddings)
    document_ids = vector_store.add_documents(documents=all_splits)

    print(f"  示例文档数: {len(sample_docs)}")
    print(f"  分割后 chunks 数: {len(all_splits)}")
    print(f"  索引文档数: {len(document_ids)}")

    return vector_store


# ---------------------------------------------------------------------------
# RAG Agent - 基于 Agent 的 RAG
# ---------------------------------------------------------------------------
# Agent 方式的核心思路：
#   1. 将检索封装为一个 Tool（工具）
#   2. LLM 作为 Agent 的控制器，自主决定是否需要调用检索工具
#   3. Agent 可以多次调用工具，支持多轮检索
#
# 优势：灵活、支持多步推理、仅在需要时检索
# 劣势：至少两次 LLM 调用、LLM 可能跳过必要的检索
# ---------------------------------------------------------------------------
def run_rag_agent(
    vector_store: InMemoryVectorStore,
    llm: ChatGoogleGenerativeAI,
) -> None:
    """使用 RAG Agent 回答问题。"""
    print(f"\n{SEPARATOR}")
    print("RAG Agent - 基于 Agent 的检索增强生成")
    print(SEPARATOR)

    @tool(response_format="content_and_artifact")
    def retrieve_context(query: str):
        """Retrieve information related to a query from the knowledge base."""
        retrieved_docs = vector_store.similarity_search(query, k=2)
        serialized = "\n\n".join(
            f"Source: {doc.metadata}\nContent: {doc.page_content}"
            for doc in retrieved_docs
        )
        return serialized, retrieved_docs

    system_prompt = (
        "You are a helpful assistant that answers questions about LLM-powered "
        "autonomous agents. Use the retrieve_context tool to search for relevant "
        "information before answering. Always base your answers on the retrieved "
        "context. Respond in Chinese."
    )

    agent = create_agent(llm, [retrieve_context], system_prompt=system_prompt)

    query = "What is Task Decomposition? What are the common approaches?"
    print(f"\n  查询: {query}\n")

    for step in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        last_message = step["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            print(f"  [Agent] 调用工具: {last_message.tool_calls[0]['name']}")
            print(f"           参数: {last_message.tool_calls[0]['args']}")
        elif hasattr(last_message, "content") and last_message.content:
            role = getattr(last_message, "type", "unknown")
            if role == "tool":
                content_preview = last_message.content[:150]
                print(f"  [Tool] 返回: {content_preview}...")
            elif role == "ai":
                print(f"\n  [最终回答]\n  {last_message.content}")


# ---------------------------------------------------------------------------
# RAG Chain - 基于 Chain 的 RAG
# ---------------------------------------------------------------------------
# Chain 方式的核心思路：
#   1. 始终执行检索（不依赖 LLM 判断）
#   2. 将检索结果注入到 prompt 中
#   3. 单次 LLM 调用生成答案
#
# 优势：低延迟（只需一次 LLM 调用）、行为确定性更高
# 劣势：总是执行检索（即使不需要）、不支持多步推理
# ---------------------------------------------------------------------------
def run_rag_chain(
    vector_store: InMemoryVectorStore,
    llm: ChatGoogleGenerativeAI,
) -> None:
    """使用 RAG Chain（两步链）回答问题。"""
    print(f"\n{SEPARATOR}")
    print("RAG Chain - 基于 Chain 的检索增强生成")
    print(SEPARATOR)

    query = "What are the main components of an LLM-powered agent?"
    print(f"\n  查询: {query}")

    # Step 1: Retrieve - 检索相关文档
    retrieved_docs = vector_store.similarity_search(query, k=3)
    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    print(f"  检索到 {len(retrieved_docs)} 个相关文档")
    for i, doc in enumerate(retrieved_docs):
        print(f"    #{i + 1}: {doc.page_content[:80]}...")

    # Step 2: Generate - 基于检索结果生成回答
    system_message = (
        "You are a helpful assistant. Answer the user's question based on the "
        "following context. If the context doesn't contain relevant information, "
        "say so. Respond in Chinese.\n\n"
        f"Context:\n{docs_content}"
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": query},
    ]

    response = llm.invoke(messages)
    print(f"\n  [RAG Chain 回答]\n  {response.content}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """运行 RAG 全流程演示。"""
    print("\n" + "=" * 60)
    print("  LangChain RAG (检索增强生成) 学习演示")
    print("=" * 60)

    embeddings = create_embeddings()
    llm = create_llm()

    # 尝试从网页加载，失败则使用示例文档
    try:
        vector_store = load_and_index_blog(embeddings)
    except Exception as e:
        print(f"\n  [警告] 无法加载博客: {e}")
        print("  使用示例文档作为备选...")
        vector_store = load_and_index_sample(embeddings)

    # 运行 RAG Agent
    run_rag_agent(vector_store, llm)

    # 运行 RAG Chain
    run_rag_chain(vector_store, llm)

    print(f"\n{SEPARATOR}")
    print("  RAG 演示完成!")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
