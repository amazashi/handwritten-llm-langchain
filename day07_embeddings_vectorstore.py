import hashlib
import math
import sys
from dataclasses import dataclass


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


@dataclass
class VectorItem:
    text: str
    vector: list[float]


def embed_text(text: str, dimensions: int = 64) -> list[float]:
    vector = [0.0] * dimensions
    for token in text:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        index = int(digest[:8], 16) % dimensions
        vector[index] += 1.0
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def search(items: list[VectorItem], query: str, top_k: int = 2) -> list[tuple[float, VectorItem]]:
    query_vector = embed_text(query)
    scored = [(cosine(query_vector, item.vector), item) for item in items]
    return sorted(scored, key=lambda row: row[0], reverse=True)[:top_k]


def main() -> int:
    texts = [
        "Models 负责推理和生成，是 LLM 应用的大脑。",
        "Document Processing 把原始文档切成小块。",
        "Embeddings 把文字变成可以搜索的向量。",
        "Tools 让 AI 能调用外部系统。",
    ]
    store = [VectorItem(text=text, vector=embed_text(text)) for text in texts]
    query = "怎么把文本变成可搜索的数据？"

    print("=== Day07 settings ===")
    print("feature  : embeddings + vector store")
    print(f"items    : {len(store)}")
    print(f"query    : {query}")
    print()

    print("=== Day07 search results ===")
    for score, item in search(store, query):
        print(f"score={score:.3f} text={item.text}")

    print()
    print("=== Day07 feedback ===")
    print("status   : vector search succeeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
