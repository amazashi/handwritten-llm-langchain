import re
import sys
from pathlib import Path

from langchain_core.documents import Document


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


SAMPLE_TEXT = """
手写 LLM 应用的第一阶段目标是跑通模型连接、提示词模板、简单记忆和工具调用。
文档处理负责把一整份原始资料切成更小的片段，方便后续做向量化和检索。
切块时要尽量保留语义完整性，也要记录来源、序号等元数据，方便回答时追溯。
"""


def split_text(text: str, chunk_size: int = 45, overlap: int = 8) -> list[Document]:
    clean_text = re.sub(r"\s+", " ", text.strip())
    chunks = []
    start = 0

    while start < len(clean_text):
        end = min(start + chunk_size, len(clean_text))
        chunk_text = clean_text[start:end].strip()
        if chunk_text:
            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata={"source": "day06_sample", "chunk_index": len(chunks)},
                )
            )
        if end == len(clean_text):
            break
        start = max(0, end - overlap)

    return chunks


def main() -> int:
    docs = split_text(SAMPLE_TEXT)

    print("=== Day06 settings ===")
    print("feature  : document processing")
    print("source   : built-in sample text")
    print("status   : text loaded and split")
    print()

    print("=== Day06 chunks ===")
    for doc in docs:
        print(f"[{doc.metadata['chunk_index']}] {doc.page_content}")

    print()
    print("=== Day06 feedback ===")
    print("status   : document processing succeeded")
    print(f"chunks   : {len(docs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
