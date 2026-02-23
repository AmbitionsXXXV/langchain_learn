"""
LangChain 学习项目 - 统一入口

提供交互式菜单，选择运行不同的学习模块：
1. 语义搜索 (Semantic Search)
2. RAG (Retrieval-Augmented Generation)
"""

import sys

from dotenv import load_dotenv

load_dotenv()

MENU = """
============================================================
  LangChain 学习项目
============================================================

  请选择要运行的模块:

  1. 语义搜索 (Semantic Search)
  2. RAG (Retrieval-Augmented Generation)
  0. 退出

============================================================
"""


def main() -> None:
    while True:
        print(MENU)
        choice = input("  请输入选项 (0-2): ").strip()

        if choice == "1":
            from langchain.semantic_search import main as run_semantic_search

            run_semantic_search()
        elif choice == "2":
            from langchain.rag import main as run_rag

            run_rag()
        elif choice == "0":
            print("\n  再见!")
            sys.exit(0)
        else:
            print(f"\n  无效选项: {choice}")


if __name__ == "__main__":
    main()
