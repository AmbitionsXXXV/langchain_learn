"""
语义搜索 (Semantic Search) - LangChain 学习模块

本模块演示如何使用 LangChain 构建一个语义搜索引擎，涵盖以下核心概念：
1. Document & Document Loader - 文档抽象与加载
2. Text Splitter - 文本分割
3. Embedding Model - 文本向量化
4. Vector Store - 向量存储与检索
5. Retriever - 检索器

使用 Google Gemini 作为 Embedding 模型，InMemoryVectorStore 作为向量存储。

参考: https://docs.langchain.com/oss/python/langchain/knowledge-base
"""

import getpass
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")

SEPARATOR = "=" * 60


# ---------------------------------------------------------------------------
# Step 1: Document - LangChain 的文档抽象
# ---------------------------------------------------------------------------
# Document 是 LangChain 中表示文本单元的核心对象，包含：
#   - page_content: 文本内容
#   - metadata: 元数据（来源、作者、日期等）
#   - id: 可选的唯一标识符
# ---------------------------------------------------------------------------
def step1_create_documents() -> list[Document]:
    """手动创建 Document 对象，理解 LangChain 文档抽象。"""
    documents = [
        Document(
            page_content="Dogs are great companions, known for their loyalty and friendliness.",
            metadata={"source": "mammal-pets-doc"},
        ),
        Document(
            page_content="Cats are independent pets that often enjoy their own space.",
            metadata={"source": "mammal-pets-doc"},
        ),
        Document(
            page_content="Goldfish are popular pets for beginners, requiring relatively simple care.",
            metadata={"source": "fish-pets-doc"},
        ),
        Document(
            page_content="Parrots are intelligent birds capable of mimicking human speech.",
            metadata={"source": "bird-pets-doc"},
        ),
        Document(
            page_content="Rabbits are social animals that need plenty of space to hop around.",
            metadata={"source": "mammal-pets-doc"},
        ),
    ]
    return documents


# ---------------------------------------------------------------------------
# Step 2: Document Loader - 从 PDF 加载文档
# ---------------------------------------------------------------------------
# PyPDFLoader 将 PDF 的每一页转换为一个 Document 对象。
# 每个 Document 的 metadata 中包含 source（文件路径）和 page（页码）。
# ---------------------------------------------------------------------------
def step2_load_pdf(file_path: str) -> list[Document]:
    """使用 PyPDFLoader 加载 PDF 文档。"""
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    print(f"\n{SEPARATOR}")
    print("Step 2: Document Loader - 加载 PDF")
    print(SEPARATOR)
    print(f"  PDF 总页数: {len(docs)}")
    print(f"  第 1 页内容预览: {docs[0].page_content[:200]}...")
    print(f"  第 1 页元数据: {docs[0].metadata}")

    return docs


# ---------------------------------------------------------------------------
# Step 3: Text Splitter - 文本分割
# ---------------------------------------------------------------------------
# RecursiveCharacterTextSplitter 递归地使用常见分隔符（换行符等）分割文本，
# 直到每个 chunk 达到合适大小。
#   - chunk_size: 每个 chunk 的最大字符数
#   - chunk_overlap: chunk 之间的重叠字符数（避免上下文丢失）
#   - add_start_index: 记录每个 chunk 在原始文档中的起始位置
# ---------------------------------------------------------------------------
def step3_split_documents(docs: list[Document]) -> list[Document]:
    """将文档分割为更小的 chunks，便于后续向量化和检索。"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    all_splits = text_splitter.split_documents(docs)

    print(f"\n{SEPARATOR}")
    print("Step 3: Text Splitter - 文本分割")
    print(SEPARATOR)
    print(f"  原始文档数: {len(docs)}")
    print(f"  分割后 chunks 数: {len(all_splits)}")
    if all_splits:
        print(f"  第 1 个 chunk 长度: {len(all_splits[0].page_content)} 字符")
        print(f"  第 1 个 chunk 元数据: {all_splits[0].metadata}")

    return all_splits


# ---------------------------------------------------------------------------
# Step 4: Embedding Model - 文本向量化
# ---------------------------------------------------------------------------
# Embedding 模型将文本转换为高维数值向量，语义相近的文本在向量空间中距离更近。
# 使用 Google Gemini 的 gemini-embedding-001 模型。
# ---------------------------------------------------------------------------
def step4_create_embeddings() -> GoogleGenerativeAIEmbeddings:
    """初始化 Google Gemini Embedding 模型。"""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vector_1 = embeddings.embed_query("What are dogs known for?")
    vector_2 = embeddings.embed_query("What are cats known for?")

    print(f"\n{SEPARATOR}")
    print("Step 4: Embedding Model - 文本向量化")
    print(SEPARATOR)
    print(f"  向量维度: {len(vector_1)}")
    print(f"  向量示例 (前 5 维): {vector_1[:5]}")
    assert len(vector_1) == len(vector_2), "两个向量维度应该相同"
    print(f"  两个查询向量维度一致: {len(vector_1)} == {len(vector_2)}")

    return embeddings


# ---------------------------------------------------------------------------
# Step 5: Vector Store - 向量存储
# ---------------------------------------------------------------------------
# VectorStore 是向量数据库的抽象，用于存储文档向量并支持相似度搜索。
# InMemoryVectorStore 是一个轻量级的内存向量存储，适合学习和原型开发。
# ---------------------------------------------------------------------------
def step5_create_vector_store(
    embeddings: GoogleGenerativeAIEmbeddings,
    documents: list[Document],
) -> InMemoryVectorStore:
    """创建向量存储并索引文档。"""
    vector_store = InMemoryVectorStore(embeddings)
    document_ids = vector_store.add_documents(documents=documents)

    print(f"\n{SEPARATOR}")
    print("Step 5: Vector Store - 向量存储")
    print(SEPARATOR)
    print(f"  索引文档数: {len(document_ids)}")
    print(f"  前 3 个文档 ID: {document_ids[:3]}")

    return vector_store


# ---------------------------------------------------------------------------
# Step 6: Similarity Search - 相似度搜索
# ---------------------------------------------------------------------------
# VectorStore 提供多种搜索方式：
#   - similarity_search: 基于查询字符串的相似度搜索
#   - similarity_search_with_score: 返回相似度分数
#   - similarity_search_by_vector: 基于向量的搜索
# ---------------------------------------------------------------------------
def step6_similarity_search(
    vector_store: InMemoryVectorStore,
    embeddings: GoogleGenerativeAIEmbeddings,
) -> None:
    """演示不同的相似度搜索方式。"""
    print(f"\n{SEPARATOR}")
    print("Step 6: Similarity Search - 相似度搜索")
    print(SEPARATOR)

    # 6.1 基本相似度搜索
    query = "What kind of pets are good for beginners?"
    results = vector_store.similarity_search(query, k=2)
    print(f"\n  [6.1] 查询: '{query}'")
    print(f"  返回 {len(results)} 个结果:")
    for i, doc in enumerate(results):
        print(f"    #{i + 1}: {doc.page_content[:80]}...")
        print(f"         metadata: {doc.metadata}")

    # 6.2 带分数的相似度搜索
    query = "Tell me about dogs"
    results_with_scores = vector_store.similarity_search_with_score(query, k=2)
    print(f"\n  [6.2] 带分数查询: '{query}'")
    for i, (doc, score) in enumerate(results_with_scores):
        print(f"    #{i + 1} (score={score:.4f}): {doc.page_content[:80]}...")

    # 6.3 基于向量的搜索
    query = "intelligent animals"
    query_vector = embeddings.embed_query(query)
    results = vector_store.similarity_search_by_vector(query_vector, k=2)
    print(f"\n  [6.3] 向量搜索: '{query}'")
    for i, doc in enumerate(results):
        print(f"    #{i + 1}: {doc.page_content[:80]}...")


# ---------------------------------------------------------------------------
# Step 7: Retriever - 检索器
# ---------------------------------------------------------------------------
# Retriever 是 LangChain 的 Runnable 接口，支持标准的 invoke/batch 操作。
# VectorStore.as_retriever() 可以方便地将向量存储转换为检索器。
# 支持的搜索类型：
#   - "similarity": 默认，基于余弦相似度
#   - "mmr": 最大边际相关性（平衡相似性与多样性）
#   - "similarity_score_threshold": 基于分数阈值过滤
# ---------------------------------------------------------------------------
def step7_retriever(vector_store: InMemoryVectorStore) -> None:
    """演示 Retriever 的使用。"""
    print(f"\n{SEPARATOR}")
    print("Step 7: Retriever - 检索器")
    print(SEPARATOR)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 2},
    )

    queries = [
        "What are good pets for families?",
        "Tell me about birds",
    ]

    results = retriever.batch(queries)

    for query, docs in zip(queries, results):
        print(f"\n  查询: '{query}'")
        for i, doc in enumerate(docs):
            print(f"    #{i + 1}: {doc.page_content[:80]}...")


# ---------------------------------------------------------------------------
# Step 8: PDF 端到端语义搜索
# ---------------------------------------------------------------------------
def step8_pdf_semantic_search(
    vector_store: InMemoryVectorStore,
    pdf_splits: list[Document],
) -> InMemoryVectorStore:
    """对 PDF 文档执行端到端的语义搜索。"""
    print(f"\n{SEPARATOR}")
    print("Step 8: PDF 端到端语义搜索")
    print(SEPARATOR)

    vector_store.add_documents(documents=pdf_splits)

    query = "What skills are important for AI engineers?"
    results = vector_store.similarity_search(query, k=3)

    print(f"\n  查询: '{query}'")
    print(f"  返回 {len(results)} 个结果:")
    for i, doc in enumerate(results):
        print(f"\n    --- 结果 #{i + 1} ---")
        print(f"    来源: {doc.metadata.get('source', 'N/A')}")
        print(f"    页码: {doc.metadata.get('page', 'N/A')}")
        print(f"    内容: {doc.page_content[:150]}...")

    return vector_store


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """运行语义搜索全流程演示。"""
    print("\n" + "=" * 60)
    print("  LangChain 语义搜索 (Semantic Search) 学习演示")
    print("=" * 60)

    # Step 1: 创建示例文档
    documents = step1_create_documents()

    # Step 2: 加载 PDF
    pdf_path = "./ai-engineer-roadmap_qeny18.pdf"
    pdf_exists = os.path.exists(pdf_path)
    pdf_docs = step2_load_pdf(pdf_path) if pdf_exists else []
    if not pdf_exists:
        print(f"\n  [跳过] PDF 文件不存在: {pdf_path}")

    # Step 3: 分割文档
    pdf_splits = step3_split_documents(pdf_docs) if pdf_docs else []

    # Step 4: 初始化 Embedding 模型
    embeddings = step4_create_embeddings()

    # Step 5: 创建向量存储并索引示例文档
    vector_store = step5_create_vector_store(embeddings, documents)

    # Step 6: 相似度搜索
    step6_similarity_search(vector_store, embeddings)

    # Step 7: Retriever
    step7_retriever(vector_store)

    # Step 8: PDF 端到端搜索（如果 PDF 存在）
    if pdf_splits:
        step8_pdf_semantic_search(vector_store, pdf_splits)

    print(f"\n{SEPARATOR}")
    print("  语义搜索演示完成!")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
