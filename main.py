import pprint

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

documents = [
    Document(
        page_content="Hello, world!",
        metadata={
            "source": "test.txt",
            "author": "John Doe",
            "date": "2021-01-01",
        },
    ),
    Document(
        page_content="Hello, world!",
        metadata={
            "source": "test.txt",
            "author": "John Doe",
            "date": "2021-01-01",
        },
    ),
]

file_path = "./ai-engineer-roadmap_qeny18.pdf"

loader = PyPDFLoader(file_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200,add_start_index=True)

def main():
    pprint.pprint(len(docs))
    pprint.pprint(documents)

    pprint.pprint(f"{docs[0].page_content[:200]}\n")
    pprint.pprint(docs[0].metadata)


if __name__ == "__main__":
    main()
