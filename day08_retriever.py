import hashlib
import math
import sys
from dataclasses import dataclass


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


@dataclass
class Knowledge:
    title: str
    text: str
    vector: list[float]


def embed_text(text: str, dimensions: int = 64) -> list[float]:
    vector = [0.0] * dimensions
    for token in text:
        digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
        vector[int(digest[:8], 16) % dimensions] += 1.0
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SimpleRetriever:
    def __init__(self, docs: list[tuple[str, str]]):
        self.docs = [Knowledge(title, text, embed_text(f"{title} {text}")) for title, text in docs]

    def invoke(self, query: str, top_k: int = 2) -> list[Knowledge]:
        query_vector = embed_text(query)
        scored = [(cosine(query_vector, doc.vector), doc) for doc in self.docs]
        return [doc for _, doc in sorted(scored, key=lambda row: row[0], reverse=True)[:top_k]]


def main() -> int:
    retriever = SimpleRetriever(
        [
            ("Models", "负责推理和生成文本。"),
            ("Prompts", "负责把用户意图变成模型能稳定理解的指令。"),
            ("Retrievers", "负责搜索最相关的知识片段。"),
            ("Callbacks", "负责记录运行过程、调试和监控。"),
        ]
    )
    query = "我要找到最相关的知识片段，应该学哪个组件？"
    results = retriever.invoke(query)

    print("=== Day08 settings ===")
    print("feature  : retriever")
    print(f"query    : {query}")
    print()

    print("=== Day08 retrieved docs ===")
    for doc in results:
        print(f"- {doc.title}: {doc.text}")

    print()
    print("=== Day08 feedback ===")
    print("status   : retrieval succeeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
